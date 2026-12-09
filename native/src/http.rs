//! Native HTTP client handling in the SDK that supports connection pooling by base URL.
//!
//! A singleton [`ClientConnectionRegistry`] provides [`PooledHttpClient`] based on the
//! base URL of the request and the [`ClientConnectionPoolType`] of its client config.
//! The connect timeout of every pool is configured via
//! `TINKER_NATIVE_HTTP_CONNECT_TIMEOUT_SECS` (default 5 seconds).
//!
//! [`retry`] retries a request that fails with a retryable error.

pub mod retry;

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use reqwest::header::{HeaderMap, HeaderValue};
pub use reqwest::{Method, StatusCode, Url};

const CONNECT_TIMEOUT_VAR: &str = "TINKER_NATIVE_HTTP_CONNECT_TIMEOUT_SECS";

/// Matches `MAX_REQUESTS_PER_HTTPX_CLIENT` in the Python SDK.
const MAX_REQUESTS_PER_CLIENT: NonZeroUsize = NonZeroUsize::new(50).unwrap();
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Singleton registry of connection pools by base URL and pool type.
static REGISTRY: LazyLock<Result<ClientConnectionRegistry, InvalidPoolSettings>> =
    LazyLock::new(|| connect_timeout_from_env().map(ClientConnectionRegistry::new));

pub struct HttpClientConfig {
    /// The API origin plus any path prefix; a trailing slash is ignored.
    pub base_url: Url,
    /// Selects the connection pool. Clients with the same base URL and pool type
    /// share a pool.
    pub pool_type: ClientConnectionPoolType,
    /// Default headers sent with every request. Individual requests can override per entry.
    pub headers: HeaderMap,
    /// Default timeout for the whole request. Individual requests can override.
    pub timeout: Duration,
}

/// The kind of traffic a connection pool carries. Each (base URL, pool type) pair
/// has its own pool, so different kinds of requests never share a connection.
///
/// Mirrors `ClientConnectionPoolType` in the Python SDK, plus `Auth` for the
/// dedicated token-exchange pool. Per-client limits match Python's.
// Only the token exchange is sent natively, so the other types have no caller.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClientConnectionPoolType {
    /// Token-exchange requests.
    Auth,
    Session,
    Sample,
    Train,
    RestSupportRedirect,
    RetrievePromise,
    RetrieveFutures,
    Telemetry,
}

impl ClientConnectionPoolType {
    /// Max number of requests for a single client in a pool of this type.
    /// If all clients are at the limit, a new client is created.
    fn max_requests_per_client(self) -> NonZeroUsize {
        match self {
            Self::Auth | Self::Train => NonZeroUsize::MIN,
            Self::Session
            | Self::Sample
            | Self::RestSupportRedirect
            | Self::RetrievePromise
            | Self::RetrieveFutures
            | Self::Telemetry => MAX_REQUESTS_PER_CLIENT,
        }
    }
}

/// A request to a path under the client's base URL.
#[derive(Debug, Clone)]
pub struct Request {
    pub(crate) method: Method,
    /// The absolute path, starting with `/`, with any query string.
    path: String,
    pub(crate) headers: HeaderMap,
    body: Option<Bytes>,
    /// Overrides the client's default total request timeout.
    timeout: Option<Duration>,
}

impl Request {
    /// Creates a request for `path`, which must start with `/`.
    ///
    /// The client appends the path to its base URL verbatim. A path without the
    /// leading slash could change the host: `@other.example/x` would turn the base
    /// URL's host into the userinfo of `other.example` and send the client's headers
    /// there.
    pub fn new(method: Method, path: impl Into<String>) -> Result<Self, InvalidPath> {
        let path = path.into();
        if !path.starts_with('/') {
            return Err(InvalidPath { path });
        }
        Ok(Self {
            method,
            path,
            headers: HeaderMap::new(),
            body: None,
            timeout: None,
        })
    }

    pub fn header(mut self, name: reqwest::header::HeaderName, value: HeaderValue) -> Self {
        self.headers.insert(name, value);
        self
    }

    pub fn body(mut self, body: impl Into<Bytes>) -> Self {
        self.body = Some(body.into());
        self
    }

    // Has no caller outside tests.
    #[allow(dead_code)]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }
}

/// A request path that does not start with `/`.
#[derive(Debug, Clone)]
pub struct InvalidPath {
    path: String,
}

impl fmt::Display for InvalidPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the request path {:?} does not start with `/`",
            self.path
        )
    }
}

impl std::error::Error for InvalidPath {}

/// The method and URL of a request that was made.
/// Attached to every response and error to identify the originating request.
#[derive(Debug, Clone)]
pub struct RequestLine {
    pub method: Method,
    /// The base URL of the client that made the request.
    pub base_url: String,
    /// The request's path under the base URL, as in [`Request`].
    pub path: String,
}

impl RequestLine {
    /// The URL the request was made to: the base URL followed by the path.
    pub fn url(&self) -> String {
        format!("{}{}", self.base_url, self.path)
    }
}

/// A fully buffered response.
#[derive(Debug, Clone)]
pub struct Response {
    /// The original request, before any redirects.
    pub request: RequestLine,
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

/// A failed API request. The variants mirror the subclasses of the Python SDK's
/// `APIError`, and each converts to the exception of the same name: `APIStatusError`,
/// `APIConnectionError`, `APITimeoutError` and `APIResponseValidationError`.
///
/// Clone, so it stores reqwest's error as a rendered string (reqwest::Error is not Clone).
#[derive(Debug, Clone)]
pub enum ApiError {
    /// The server returned a non-2xx status (after following redirects).
    /// Boxed so that a `Result` with this error stays small.
    Status(Box<Response>),
    /// Any non-timeout failure to obtain a complete response: connect, TLS,
    /// connection reset, body read, or redirect limit. Also returned for a 400 with
    /// an empty body while the pool has empty-400 retries left (see
    /// [`MAX_EMPTY_400_RETRIES`]).
    Connection {
        request: RequestLine,
        /// reqwest's error message, including its source chain, or a description
        /// of the empty 400.
        message: String,
    },
    /// The connect timeout or the overall request deadline elapsed.
    Timeout {
        request: RequestLine,
        /// reqwest's error message, including its source chain.
        message: String,
    },
    /// A 2xx response whose body failed to deserialize as the expected type. Never
    /// constructed by the HTTP client; returned by callers that decode the body.
    ResponseValidation(Box<Response>),
}

impl ApiError {
    /// Classifies a reqwest error as Timeout or Connection, keeping the full source chain
    /// in the message.
    pub fn no_response(request: RequestLine, error: &reqwest::Error) -> Self {
        // reqwest's Display stops at the top of the error chain; the cause
        // ("connection refused", the TLS failure) is what a reader needs.
        let mut message = error.to_string();
        let mut source = std::error::Error::source(error);
        while let Some(cause) = source {
            message.push_str(&format!(": {cause}"));
            source = cause.source();
        }
        if error.is_timeout() {
            Self::Timeout { request, message }
        } else {
            Self::Connection { request, message }
        }
    }
}

/// Max bytes of a response body included in an error message.
const MAX_BODY_IN_ERROR: usize = 1024;

/// Formats a response body for an error message: the first [`MAX_BODY_IN_ERROR`]
/// bytes, as single-line text. The body is truncated because it can be arbitrarily
/// large, such as an HTML page from a proxy.
struct BodyPreview<'a> {
    body: &'a [u8],
}

impl fmt::Display for BodyPreview<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = &self.body[..self.body.len().min(MAX_BODY_IN_ERROR)];
        for character in String::from_utf8_lossy(shown).chars() {
            if character.is_control() {
                write!(f, "{}", character.escape_default())?;
            } else {
                write!(f, "{character}")?;
            }
        }
        if shown.len() < self.body.len() {
            write!(f, "... ({} bytes total)", self.body.len())?;
        }
        Ok(())
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Status(response) => {
                let body = BodyPreview {
                    body: &response.body,
                };
                write!(f, "server returned HTTP {}: {body}", response.status)
            }
            Self::Connection { message, .. } | Self::Timeout { message, .. } => {
                f.write_str(message)
            }
            // The body is left out because its contents are unknown.
            Self::ResponseValidation(response) => write!(
                f,
                "HTTP {} response body did not match the expected schema",
                response.status
            ),
        }
    }
}

impl std::error::Error for ApiError {}

/// Max consecutive 400s with an empty body that a pool reports as connection errors.
/// Matches `MAX_CONNECTION_ERROR_RETRIES` in the Python SDK.
const MAX_EMPTY_400_RETRIES: usize = 16;

/// Settings of a connection pool.
#[derive(Clone, Copy)]
struct PoolSettings {
    /// Max number of requests for a single client in the pool.
    /// If all clients are at the limit, a new client is created.
    max_requests_per_client: NonZeroUsize,
    connect_timeout: Duration,
}

/// Reads the connect timeout of every pool from
/// `TINKER_NATIVE_HTTP_CONNECT_TIMEOUT_SECS`, using the default when it is unset.
fn connect_timeout_from_env() -> Result<Duration, InvalidPoolSettings> {
    match std::env::var_os(CONNECT_TIMEOUT_VAR) {
        Some(setting) => parse_connect_timeout(&setting),
        None => Ok(DEFAULT_CONNECT_TIMEOUT),
    }
}

fn parse_connect_timeout(setting: &OsStr) -> Result<Duration, InvalidPoolSettings> {
    setting
        .to_str()
        .and_then(|value| value.trim().parse().ok())
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .filter(|timeout| !timeout.is_zero())
        .ok_or_else(|| InvalidPoolSettings {
            message: format!(
                "{CONNECT_TIMEOUT_VAR}={setting:?} is not a positive number of seconds; \
                 unset it for the default of {}",
                DEFAULT_CONNECT_TIMEOUT.as_secs()
            ),
        })
}

#[derive(Debug, Clone)]
pub struct InvalidPoolSettings {
    message: String,
}

impl fmt::Display for InvalidPoolSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for InvalidPoolSettings {}

/// Manage connection pools by base URL and pool type. Individual pools are created
/// on demand and never destroyed for the life of the process.
pub struct ClientConnectionRegistry {
    /// Connect timeout applied to every pool.
    connect_timeout: Duration,
    /// Pools are never removed.
    pools: Mutex<HashMap<PoolKey, Arc<ClientConnectionPool>>>,
}

#[derive(PartialEq, Eq, Hash)]
struct PoolKey {
    /// The base URL with any trailing slash removed.
    base_url: String,
    pool_type: ClientConnectionPoolType,
}

impl ClientConnectionRegistry {
    /// Returns the process-wide registry, creating it on first use. Fails when
    /// `TINKER_NATIVE_HTTP_CONNECT_TIMEOUT_SECS` is set to an invalid value.
    pub fn global() -> Result<&'static Self, InvalidPoolSettings> {
        REGISTRY.as_ref().map_err(Clone::clone)
    }

    fn new(connect_timeout: Duration) -> Self {
        Self {
            connect_timeout,
            pools: Mutex::default(),
        }
    }

    /// Returns a client that sends through the pool for `config`'s base URL and
    /// pool type, creating the pool if it does not exist yet.
    pub fn get(&self, config: HttpClientConfig) -> PooledHttpClient {
        let key = PoolKey {
            base_url: config.base_url.as_str().trim_end_matches('/').to_owned(),
            pool_type: config.pool_type,
        };
        let pool = self
            .pools
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert_with_key(|key| {
                let settings = PoolSettings {
                    max_requests_per_client: key.pool_type.max_requests_per_client(),
                    connect_timeout: self.connect_timeout,
                };
                Arc::new(ClientConnectionPool::new(&key.base_url, settings))
            })
            .clone();
        PooledHttpClient {
            pool,
            headers: config.headers,
            timeout: config.timeout,
        }
    }
}

/// A client that sends a request and returns a response.
///
/// The request is an associated type to support building wrapped clients that
/// accept higher level abstractions like retries or auth.
pub(crate) trait HttpClient: Send + Sync + 'static {
    type Request;
    type Error;

    /// Sends `request` and reads the whole response. Dropping the returned future
    /// cancels the request.
    fn send(
        &self,
        request: Self::Request,
    ) -> impl Future<Output = Result<Response, Self::Error>> + Send;
}

/// An externally usable client for sending requests but that under the hood sends requests
/// through a connection pool and applies the defaults from the client config.
pub struct PooledHttpClient {
    pool: Arc<ClientConnectionPool>,
    headers: HeaderMap,
    timeout: Duration,
}

impl HttpClient for PooledHttpClient {
    type Request = Request;
    type Error = ApiError;

    /// Sends `request` with this client's defaults. A non-2xx status is returned as
    /// [`ApiError::Status`].
    async fn send(&self, mut request: Request) -> Result<Response, ApiError> {
        for (name, value) in &self.headers {
            // A header the request sets itself takes precedence.
            request.headers.entry(name).or_insert_with(|| value.clone());
        }
        self.pool.send(request, self.timeout).await
    }
}

/// A pool of clients that share a single base URL. New clients are created
/// only if all existing clients are busy.
struct ClientConnectionPool {
    /// The base URL with any trailing slash removed, so that a request path can be
    /// appended directly.
    base_url: String,
    settings: PoolSettings,
    clients: Mutex<Vec<Arc<PooledClientEntry>>>,
    /// Remaining number of empty-body 400s that are reported as connection errors
    /// (which callers retry). Each such 400 consumes one, and each successful
    /// request restores one.
    empty_400_retries: AtomicUsize,
}

/// State tracker for a single client in the pool.
struct PooledClientEntry {
    client: reqwest::Client,
    in_flight: AtomicUsize,
}

impl ClientConnectionPool {
    /// Creates an empty pool. The first request opens its first client.
    fn new(base_url: &str, settings: PoolSettings) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            settings,
            clients: Mutex::default(),
            empty_400_retries: AtomicUsize::new(MAX_EMPTY_400_RETRIES),
        }
    }

    /// Sends `request` on a client with spare capacity, and releases its slot on
    /// that client when the request completes or its future is dropped.
    /// `default_timeout` is the total request timeout unless the request sets its
    /// own.
    ///
    /// A 400 with an empty body removes its client from the pool, and is returned
    /// as a connection error while the pool has empty-400 retries left (see
    /// [`MAX_EMPTY_400_RETRIES`]).
    async fn send(
        &self,
        request: Request,
        default_timeout: Duration,
    ) -> Result<Response, ApiError> {
        let line = RequestLine {
            method: request.method,
            base_url: self.base_url.clone(),
            path: request.path,
        };
        let no_response = |error: reqwest::Error| ApiError::no_response(line.clone(), &error);
        let in_flight = self.reserve().map_err(no_response)?;
        let mut builder = in_flight
            .entry
            .client
            .request(line.method.clone(), line.url())
            .headers(request.headers)
            .timeout(request.timeout.unwrap_or(default_timeout));
        if let Some(body) = request.body {
            builder = builder.body(body);
        }
        let response = builder.send().await.map_err(no_response)?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.bytes().await.map_err(no_response)?;
        let response = Response {
            request: line,
            status,
            headers,
            body,
        };
        if status == StatusCode::BAD_REQUEST && response.body.is_empty() {
            // The SDK's Python client treats a 400 with an empty body as Cloudflare
            // rejecting the request before it reached the API, and this pool does the
            // same. Unlike a 400 from the API, such a request can succeed when
            // retried. So the client is dropped, for the retry to use a new
            // connection, and the failure is returned as a connection error, which
            // callers retry. The retries are limited so that a server that returns
            // an empty 400 to every request is eventually reported as a 400 rather
            // than as unreachable. Python checks `Content-Length`; the buffered
            // body is checked here, so a 400 that has a body is always returned
            // with it.
            self.discard(&in_flight.entry);
            if self.take_empty_400_retry() {
                return Err(ApiError::Connection {
                    message: empty_400_message(&response.headers),
                    request: response.request,
                });
            }
        }
        if !status.is_success() {
            return Err(ApiError::Status(Box::new(response)));
        }
        self.give_back_empty_400_retry();
        Ok(response)
    }

    /// Reserves a slot on the first client with spare capacity, opening a new client
    /// when all are full.
    fn reserve(&self) -> Result<InFlight, reqwest::Error> {
        // Slots are only reserved under this lock, so a client never exceeds the
        // limit. A slot released concurrently, without the lock, only frees capacity.
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        let limit = self.settings.max_requests_per_client.get();
        let with_room = clients
            .iter()
            .find(|entry| entry.in_flight.load(Ordering::Relaxed) < limit)
            .cloned();
        let entry = match with_room {
            Some(entry) => entry,
            None => {
                let entry = Arc::new(PooledClientEntry {
                    client: self.open_client()?,
                    in_flight: AtomicUsize::new(0),
                });
                clients.push(entry.clone());
                entry
            }
        };
        entry.in_flight.fetch_add(1, Ordering::Relaxed);
        Ok(InFlight { entry })
    }

    /// Removes `entry` from the pool. Requests already in flight on its client still
    /// complete.
    fn discard(&self, entry: &Arc<PooledClientEntry>) {
        self.clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|pooled| !Arc::ptr_eq(pooled, entry));
    }

    /// Consumes one empty-400 retry. Returns false when none are left.
    fn take_empty_400_retry(&self) -> bool {
        self.empty_400_retries
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok()
    }

    /// Restores one empty-400 retry after a successful request, up to the maximum.
    fn give_back_empty_400_retry(&self) {
        let _ = self
            .empty_400_retries
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                (left < MAX_EMPTY_400_RETRIES).then_some(left + 1)
            });
    }

    fn open_client(&self) -> Result<reqwest::Client, reqwest::Error> {
        reqwest::Client::builder()
            // Follow redirects, matching the Python SDK's client. Note that the
            // request's headers are sent to the redirect target.
            .redirect(reqwest::redirect::Policy::default())
            .connect_timeout(self.settings.connect_timeout)
            .build()
    }
}

/// Error message for a 400 with an empty body that is reported as a connection
/// error. Includes the response's Cloudflare ray ID when present, which identifies
/// the rejected request.
fn empty_400_message(headers: &HeaderMap) -> String {
    let message = "server returned HTTP 400 with an empty body";
    match headers.get("cf-ray").and_then(|ray| ray.to_str().ok()) {
        Some(ray) => format!("{message} (cf-ray: {ray})"),
        None => message.to_owned(),
    }
}

/// A reserved request slot on a client, released on drop.
struct InFlight {
    entry: Arc<PooledClientEntry>,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.entry.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use axum::body::Bytes as AxumBytes;
    use axum::extract::State;
    use axum::http::{HeaderMap as AxumHeaders, Method as AxumMethod, Uri};
    use axum::response::IntoResponse;
    use axum::routing::any;
    use axum::Router;
    use reqwest::header::{HeaderName, CONTENT_TYPE};
    use std::sync::{Arc, Mutex};

    use super::*;

    /// The last request that the test server received.
    #[derive(Default)]
    struct Seen {
        method: String,
        uri: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    /// An echo server on a free port; the response status comes from the path.
    async fn serve() -> (String, Arc<Mutex<Seen>>) {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let app = Router::new()
            .route("/{*path}", any(handle))
            .with_state(seen.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base_url, seen)
    }

    async fn handle(
        State(seen): State<Arc<Mutex<Seen>>>,
        method: AxumMethod,
        uri: Uri,
        headers: AxumHeaders,
        body: AxumBytes,
    ) -> impl IntoResponse {
        if uri.path() == "/hang" {
            std::future::pending::<()>().await;
        }
        let status: u16 = uri
            .path()
            .strip_prefix("/status/")
            .and_then(|code| code.parse().ok())
            .unwrap_or(200);
        *seen.lock().unwrap() = Seen {
            method: method.to_string(),
            uri: uri.to_string(),
            headers: headers
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_owned()))
                .collect(),
            body: body.to_vec(),
        };
        let mut response =
            (axum::http::StatusCode::from_u16(status).unwrap(), body).into_response();
        if (300..400).contains(&status) {
            response
                .headers_mut()
                .insert("location", "/status/200".parse().unwrap());
        }
        response
    }

    /// A client that sends `x-default: from-client`, on a pool for the server at
    /// `base_url` that allows `per_client` concurrent requests per `reqwest` client.
    fn client(base_url: &str, per_client: usize, timeout: Duration) -> PooledHttpClient {
        let settings = PoolSettings {
            max_requests_per_client: NonZeroUsize::new(per_client).unwrap(),
            connect_timeout: Duration::from_secs(5),
        };
        let pool = ClientConnectionPool::new(base_url, settings);
        let mut headers = HeaderMap::new();
        headers.insert("x-default", HeaderValue::from_static("from-client"));
        PooledHttpClient {
            pool: Arc::new(pool),
            headers,
            timeout,
        }
    }

    /// Config for a client of the server at `base_url` that sends
    /// `x-default: {default}`.
    fn config(
        base_url: &str,
        pool_type: ClientConnectionPoolType,
        default: &'static str,
    ) -> HttpClientConfig {
        let mut headers = HeaderMap::new();
        headers.insert("x-default", HeaderValue::from_static(default));
        HttpClientConfig {
            base_url: Url::parse(base_url).unwrap(),
            pool_type,
            headers,
            timeout: Duration::from_secs(5),
        }
    }

    fn header<'a>(seen: &'a Seen, name: &str) -> Option<&'a str> {
        seen.headers
            .iter()
            .find(|(seen_name, _)| seen_name == name)
            .map(|(_, value)| value.as_str())
    }

    #[tokio::test]
    async fn sends_the_prepared_request_with_the_client_headers() {
        let (base_url, seen) = serve().await;
        let request = Request::new(Method::POST, "/v1/things?page=2")
            .unwrap()
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body("{\"a\":1}");
        // The base URL's trailing slash and the path's leading slash do not double up.
        let client = client(&format!("{base_url}/"), 8, Duration::from_secs(5));
        let response = client.send(request).await.unwrap();
        assert_eq!(&response.body[..], b"{\"a\":1}");
        {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.method, "POST");
            assert_eq!(seen.uri, "/v1/things?page=2");
            assert_eq!(seen.body, b"{\"a\":1}");
            assert_eq!(header(&seen, "content-type"), Some("application/json"));
            assert_eq!(header(&seen, "x-default"), Some("from-client"));
        }

        // A header the request sets itself replaces the client's.
        let request = Request::new(Method::GET, "/status/200").unwrap().header(
            HeaderName::from_static("x-default"),
            HeaderValue::from_static("from-request"),
        );
        client.send(request).await.unwrap();
        assert_eq!(
            header(&seen.lock().unwrap(), "x-default"),
            Some("from-request")
        );
    }

    #[tokio::test]
    async fn clients_share_a_pool_by_base_url_and_pool_type() {
        use ClientConnectionPoolType::{Sample, Session};
        let (base_url, seen) = serve().await;
        let (other_url, _) = serve().await;
        let registry = ClientConnectionRegistry::new(Duration::from_secs(5));
        let first = registry.get(config(&base_url, Session, "first"));
        let second = registry.get(config(&format!("{base_url}/"), Session, "second"));
        assert!(Arc::ptr_eq(&first.pool, &second.pool));

        // Another base URL or another type is another pool.
        for (base_url, pool_type) in [(&other_url, Session), (&base_url, Sample)] {
            let other = registry.get(config(base_url, pool_type, "first"));
            assert!(!Arc::ptr_eq(&first.pool, &other.pool));
        }

        // Clients that share a pool keep their own defaults.
        let ok = || Request::new(Method::GET, "/status/200").unwrap();
        first.send(ok()).await.unwrap();
        assert_eq!(header(&seen.lock().unwrap(), "x-default"), Some("first"));
        second.send(ok()).await.unwrap();
        assert_eq!(header(&seen.lock().unwrap(), "x-default"), Some("second"));
    }

    #[tokio::test]
    async fn a_status_other_than_success_is_an_error() {
        let (base_url, _) = serve().await;
        let client = client(&base_url, 8, Duration::from_secs(5));
        let error = client
            .send(
                Request::new(Method::GET, "/status/503")
                    .unwrap()
                    .body("down"),
            )
            .await
            .unwrap_err();
        let ApiError::Status(response) = error else {
            panic!("not a status error: {error}");
        };
        assert_eq!(response.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(&response.body[..], b"down");
        // The error identifies the request.
        assert_eq!(response.request.method, Method::GET);
        assert_eq!(response.request.url(), format!("{base_url}/status/503"));
    }

    #[tokio::test]
    async fn a_redirect_is_followed() {
        let (base_url, seen) = serve().await;
        let client = client(&base_url, 8, Duration::from_secs(5));

        let response = client
            .send(
                Request::new(Method::POST, "/status/307")
                    .unwrap()
                    .body("moved"),
            )
            .await
            .unwrap();

        assert_eq!(response.status, StatusCode::OK);
        let seen = seen.lock().unwrap();
        assert_eq!(
            (seen.method.as_str(), seen.uri.as_str()),
            ("POST", "/status/200")
        );
        assert_eq!(seen.body, b"moved");
    }

    #[tokio::test]
    async fn no_response_is_an_error() {
        let (base_url, _) = serve().await;
        let timeout = client(&base_url, 8, Duration::from_millis(100))
            .send(Request::new(Method::GET, "/hang").unwrap())
            .await
            .unwrap_err();
        assert!(matches!(timeout, ApiError::Timeout { .. }), "{timeout}");

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let closed = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let refused = client(&closed, 8, Duration::from_secs(5))
            .send(Request::new(Method::GET, "/").unwrap())
            .await
            .unwrap_err();
        let ApiError::Connection { request, message } = refused else {
            panic!("not a connection error: {refused}");
        };
        assert!(message.contains("refused"), "{message}");
        // The error says which request got no response.
        assert_eq!(request.method, Method::GET);
        assert_eq!(request.url(), format!("{closed}/"));
    }

    /// Runs on a paused clock, so the test distinguishes the two timeouts without
    /// waiting for either.
    #[tokio::test(start_paused = true)]
    async fn a_request_can_carry_its_own_timeout() {
        let (base_url, _) = serve().await;
        let minute = Duration::from_secs(60);
        let started = tokio::time::Instant::now();
        let error = client(&base_url, 8, minute)
            .send(
                Request::new(Method::GET, "/hang")
                    .unwrap()
                    .timeout(Duration::from_secs(1)),
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("timed out"), "{error}");
        assert!(started.elapsed() < minute, "the client's timeout applied");
    }

    #[tokio::test]
    async fn a_full_client_gets_company_and_a_freed_place_is_reused() {
        let (base_url, _) = serve().await;
        let client = client(&base_url, 1, Duration::from_secs(5));
        let ok = || Request::new(Method::GET, "/status/200").unwrap();
        let hang = || Request::new(Method::GET, "/hang").unwrap();
        let clients = || client.pool.clients.lock().unwrap().len();

        // One at a time, requests share a client.
        client.send(ok()).await.unwrap();
        client.send(ok()).await.unwrap();
        assert_eq!(clients(), 1);

        // A request in flight fills its client, so the next one opens a second.
        let mut hung = Box::pin(client.send(hang()));
        tokio::select! {
            biased;
            _ = &mut hung => panic!("the hanging request returned"),
            response = client.send(ok()) => assert_eq!(response.unwrap().status, StatusCode::OK),
        }
        assert_eq!(clients(), 2);

        // Dropping it releases its slot: the next pair reuses the same two clients.
        drop(hung);
        let mut hung = Box::pin(client.send(hang()));
        tokio::select! {
            biased;
            _ = &mut hung => panic!("the hanging request returned"),
            response = client.send(ok()) => assert_eq!(response.unwrap().status, StatusCode::OK),
        }
        assert_eq!(clients(), 2);
    }

    #[tokio::test]
    async fn an_empty_400_resets_its_client_and_fails_as_a_connection_error() {
        let (base_url, _) = serve().await;
        let client = client(&base_url, 8, Duration::from_secs(5));
        let ok = || Request::new(Method::GET, "/status/200").unwrap();
        let bad = || Request::new(Method::GET, "/status/400").unwrap();
        let clients = || client.pool.clients.lock().unwrap().len();

        // A 400 with a body comes from the API, and its client stays.
        let error = client.send(bad().body("no")).await.unwrap_err();
        assert!(matches!(error, ApiError::Status(_)), "{error}");
        assert_eq!(clients(), 1);

        // A 400 without a body is treated as never having reached the API. It is
        // reported as a connection error, which callers retry, and the next request
        // opens a new connection.
        for _ in 0..MAX_EMPTY_400_RETRIES {
            let error = client.send(bad()).await.unwrap_err();
            assert!(matches!(error, ApiError::Connection { .. }), "{error}");
            assert_eq!(clients(), 0);
        }

        // Once the retries are used up, the pool reports the 400 itself.
        let error = client.send(bad()).await.unwrap_err();
        assert!(matches!(error, ApiError::Status(_)), "{error}");

        // A successful request restores one retry.
        client.send(ok()).await.unwrap();
        let error = client.send(bad()).await.unwrap_err();
        assert!(matches!(error, ApiError::Connection { .. }), "{error}");
        let error = client.send(bad()).await.unwrap_err();
        assert!(matches!(error, ApiError::Status(_)), "{error}");
    }

    #[test]
    fn a_path_that_would_change_the_host_is_not_a_request() {
        assert!(Request::new(Method::GET, "/status/200").is_ok());
        // Appended to a base URL, this path would name another server as the host.
        assert!(Request::new(Method::GET, "@other.example/status/200").is_err());
    }

    #[test]
    fn an_errors_message_shows_a_long_body_cut_short_on_one_line() {
        let body = [b"line one\n".as_slice(), &[b'x'; 2000]].concat();
        let shown = BodyPreview { body: &body }.to_string();
        let rest = "x".repeat(MAX_BODY_IN_ERROR - "line one\n".len());
        assert_eq!(shown, format!("line one\\n{rest}... (2009 bytes total)"));
    }
}
