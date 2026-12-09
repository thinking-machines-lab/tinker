//! Generic retry logic for http requests. Maintains both the request backoff
//! logic and distinguishes between retryable and non-retryable errors.

use std::time::{Duration, SystemTime};

use reqwest::header::{HeaderName, HeaderValue, RETRY_AFTER};
use uuid::Uuid;

use super::{ApiError, HttpClient, Method, Request, Response, StatusCode};
use crate::time::Clock;

/// Default max retries after the first attempt, as in the SDK's Python client.
pub const DEFAULT_MAX_RETRIES: u32 = 10;
/// The delay before the first retry. It doubles with each retry after.
const INITIAL_DELAY: Duration = Duration::from_millis(500);
/// Upper bound of the backoff delay.
const MAX_DELAY: Duration = Duration::from_secs(10);
/// Max delay accepted from the server; a longer one is ignored and the backoff used.
const MAX_SERVER_DELAY: Duration = Duration::from_secs(60);

const RETRY_AFTER_MS: HeaderName = HeaderName::from_static("retry-after-ms");
const SHOULD_RETRY: HeaderName = HeaderName::from_static("x-should-retry");
const IDEMPOTENCY_KEY: HeaderName = HeaderName::from_static("x-idempotency-key");
const RETRY_COUNT: HeaderName = HeaderName::from_static("x-stainless-retry-count");

/// A request to a [`RetryingHttpClient`]: a request and, optionally, its own max
/// retries.
#[derive(Debug, Clone)]
pub struct ApiRequest {
    request: Request,
    /// Overrides the client's max retries for this request.
    max_retries: Option<u32>,
}

impl ApiRequest {
    /// Sets the max retries of this request. Zero turns retries off.
    #[allow(dead_code)]
    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = Some(max_retries);
        self
    }
}

impl From<Request> for ApiRequest {
    /// Returns `request` with the client's max retries.
    fn from(request: Request) -> Self {
        Self {
            request,
            max_retries: None,
        }
    }
}

/// Gives the retry logic access to the failed request inside the error of the client
/// that a [`RetryingHttpClient`] wraps.
pub trait AsApiError {
    /// Returns the request failure. Returns `None` if the error is not a failed
    /// request, which is never retried.
    fn as_api_error(&self) -> Option<&ApiError>;
}

impl AsApiError for ApiError {
    fn as_api_error(&self) -> Option<&ApiError> {
        Some(self)
    }
}

/// Wraps an HTTP client and retries a request up to its max retries if it fails with
/// a retryable error. Retries follow an exponential backoff unless the server
/// returns a Retry-After header.
///
/// Adds an idempotency key and the retry count to each attempt. All attempts of one
/// request share the key. As in the SDK's Python client, a GET carries no key, and a
/// header that the request sets itself takes precedence.
pub struct RetryingHttpClient<C> {
    http: C,
    /// Max retries of a request that does not set its own.
    max_retries: u32,
    /// For converting a `Retry-After` date into a delay.
    clock: Box<dyn Clock>,
}

impl<C> RetryingHttpClient<C> {
    pub fn new(http: C, max_retries: u32, clock: impl Clock) -> Self {
        Self {
            http,
            max_retries,
            clock: Box::new(clock),
        }
    }
}

impl<C> HttpClient for RetryingHttpClient<C>
where
    C: HttpClient<Request = Request>,
    C::Error: AsApiError + Send,
{
    type Request = ApiRequest;
    type Error = C::Error;

    /// Returns the first response, or the error of the last attempt.
    async fn send(&self, request: ApiRequest) -> Result<Response, C::Error> {
        let max_retries = request.max_retries.unwrap_or(self.max_retries);
        let idempotency_key = idempotency_key();
        let mut retries_taken = 0;
        loop {
            let attempt = attempt(&request.request, &idempotency_key, retries_taken);
            let error = match self.http.send(attempt).await {
                Ok(response) => return Ok(response),
                Err(error) => error,
            };
            if retries_taken >= max_retries {
                return Err(error);
            }
            let delay = error
                .as_api_error()
                .and_then(|failure| retry_delay(retries_taken, failure, self.clock.now()));
            let Some(delay) = delay else {
                return Err(error);
            };
            tokio::time::sleep(delay).await;
            retries_taken += 1;
        }
    }
}

/// Builds the request of one attempt: `request` with the retry headers.
fn attempt(request: &Request, idempotency_key: &HeaderValue, retries_taken: u32) -> Request {
    let mut attempt = request.clone();
    let headers = &mut attempt.headers;
    if attempt.method != Method::GET {
        headers
            .entry(IDEMPOTENCY_KEY)
            .or_insert_with(|| idempotency_key.clone());
    }
    headers
        .entry(RETRY_COUNT)
        .or_insert_with(|| HeaderValue::from(retries_taken));
    attempt
}

/// Generates a key that lets the server identify the attempts of one request.
fn idempotency_key() -> HeaderValue {
    let key = format!("tinker-rust-retry-{}", Uuid::new_v4());
    HeaderValue::try_from(key).expect("a UUID is a valid header value")
}

/// Compute the delay for the retry.
///
/// If the error is not retryable, returns None.
/// If the server returns a Retry-After header, returns the delay specified by the header.
/// Otherwise, follow an exponential backoff with a 25% jitter to avoid thundering herd.
fn retry_delay(retries_taken: u32, error: &ApiError, now: SystemTime) -> Option<Duration> {
    let server_delay = match error {
        ApiError::Connection { .. } | ApiError::Timeout { .. } => None,
        ApiError::Status(response) if is_retryable(response) => server_delay(response, now),
        ApiError::Status(_) | ApiError::ResponseValidation(_) => return None,
    };
    let backoff = INITIAL_DELAY
        .saturating_mul(2u32.saturating_pow(retries_taken))
        .min(MAX_DELAY)
        .mul_f64(1.0 - 0.25 * fastrand::f64());
    Some(server_delay.unwrap_or(backoff))
}

/// Whether a request that got `response` is retryable: the server's
/// `x-should-retry` if present, otherwise whether the status is transient.
fn is_retryable(response: &Response) -> bool {
    match response
        .headers
        .get(SHOULD_RETRY)
        .map(HeaderValue::as_bytes)
    {
        Some(b"true") => true,
        Some(b"false") => false,
        _ => is_transient(response.status),
    }
}

/// Whether `status` is one that the Python client retries by default.
fn is_transient(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::REQUEST_TIMEOUT | StatusCode::CONFLICT | StatusCode::TOO_MANY_REQUESTS
    ) || status.is_server_error()
}

/// The delay requested by `response`: `retry-after-ms`, or `Retry-After` as either
/// a number of seconds or an HTTP date, measured from `now`.
fn server_delay(response: &Response, now: SystemTime) -> Option<Duration> {
    let header = |name: HeaderName| Some(response.headers.get(name)?.to_str().ok()?.trim());
    let seconds = |value: &str, scale: f64| {
        Duration::try_from_secs_f64(value.parse::<f64>().ok()? * scale).ok()
    };
    let until = |date: &str| {
        let date = httpdate::parse_http_date(date).ok()?;
        date.duration_since(now).ok()
    };
    header(RETRY_AFTER_MS)
        .and_then(|milliseconds| seconds(milliseconds, 0.001))
        .or_else(|| {
            let retry_after = header(RETRY_AFTER)?;
            seconds(retry_after, 1.0).or_else(|| until(retry_after))
        })
        .filter(|delay| !delay.is_zero() && *delay <= MAX_SERVER_DELAY)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use bytes::Bytes;
    use reqwest::header::HeaderMap;
    use tokio::time::Instant;

    use super::super::RequestLine;
    use super::*;
    use crate::time::tests::PausedClock;

    /// A fake client that answers each request with a scripted result and records
    /// the time and headers of each request.
    struct Scripted<F> {
        answer: F,
        attempts: Mutex<Vec<Attempt>>,
    }

    struct Attempt {
        at: Instant,
        headers: HeaderMap,
    }

    impl<F> HttpClient for Scripted<F>
    where
        F: Fn(usize) -> Result<(), ApiError> + Send + Sync + 'static,
    {
        type Request = Request;
        type Error = ApiError;

        async fn send(&self, request: Request) -> Result<Response, ApiError> {
            let attempt = {
                let mut attempts = self.attempts.lock().unwrap();
                attempts.push(Attempt {
                    at: Instant::now(),
                    headers: request.headers,
                });
                attempts.len() - 1
            };
            (self.answer)(attempt)?;
            Ok(response(StatusCode::OK, HeaderMap::new()))
        }
    }

    /// A retrying client, on a clock that follows tokio's, over a fake client that
    /// answers its `n`th request, from 0, with `answer(n)`.
    fn scripted<F>(answer: F) -> RetryingHttpClient<Scripted<F>>
    where
        F: Fn(usize) -> Result<(), ApiError> + Send + Sync + 'static,
    {
        let http = Scripted {
            answer,
            attempts: Mutex::new(Vec::new()),
        };
        RetryingHttpClient::new(http, DEFAULT_MAX_RETRIES, PausedClock::default())
    }

    /// How long the client waited before each attempt after the first, in seconds.
    fn waits<F>(client: &RetryingHttpClient<Scripted<F>>) -> Vec<f64> {
        let attempts = client.http.attempts.lock().unwrap();
        attempts
            .windows(2)
            .map(|pair| (pair[1].at - pair[0].at).as_secs_f64())
            .collect()
    }

    /// The value of the header `name` in each attempt. An attempt without the header
    /// gives an empty string.
    fn sent<F>(client: &RetryingHttpClient<Scripted<F>>, name: &HeaderName) -> Vec<String> {
        let attempts = client.http.attempts.lock().unwrap();
        attempts
            .iter()
            .map(|attempt| match attempt.headers.get(name) {
                Some(value) => value.to_str().unwrap().to_owned(),
                None => String::new(),
            })
            .collect()
    }

    fn post() -> ApiRequest {
        Request::new(Method::POST, "/api/v1/auth/token")
            .unwrap()
            .into()
    }

    fn response(status: StatusCode, headers: HeaderMap) -> Response {
        Response {
            request: RequestLine {
                method: Method::POST,
                base_url: "https://tinker.example".to_owned(),
                path: "/api/v1/auth/token".to_owned(),
            },
            status,
            headers,
            body: Bytes::new(),
        }
    }

    /// The failure of a request that the server answered with `status`.
    fn answered(status: StatusCode) -> Result<(), ApiError> {
        Err(ApiError::Status(Box::new(response(
            status,
            HeaderMap::new(),
        ))))
    }

    /// The failure of a request that the server answered with `status` and the
    /// header `name: value`.
    fn answered_saying(status: StatusCode, name: HeaderName, value: &str) -> Result<(), ApiError> {
        let value = HeaderValue::from_str(value).unwrap();
        let headers = HeaderMap::from_iter([(name, value)]);
        Err(ApiError::Status(Box::new(response(status, headers))))
    }

    /// The failure of a request that got no response.
    fn no_response() -> Result<(), ApiError> {
        Err(ApiError::Connection {
            request: response(StatusCode::OK, HeaderMap::new()).request,
            message: "connection refused".to_owned(),
        })
    }

    fn status_of(error: &ApiError) -> StatusCode {
        match error {
            ApiError::Status(response) => response.status,
            _ => panic!("not a status error: {error}"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_retryable_failure_is_retried_until_the_request_succeeds() {
        let client = scripted(|attempt| match attempt {
            0 => no_response(),
            1 => answered(StatusCode::SERVICE_UNAVAILABLE),
            2 => answered(StatusCode::TOO_MANY_REQUESTS),
            _ => Ok(()),
        });

        client.send(post()).await.unwrap();

        assert_eq!(waits(&client).len(), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn a_non_retryable_failure_is_returned_at_once() {
        let client = scripted(|_| answered(StatusCode::UNAUTHORIZED));

        let error = client.send(post()).await.unwrap_err();

        assert_eq!(status_of(&error), StatusCode::UNAUTHORIZED);
        assert!(waits(&client).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn the_last_failure_is_returned_when_the_retries_run_out() {
        let client = scripted(|_| answered(StatusCode::SERVICE_UNAVAILABLE));

        let error = client.send(post()).await.unwrap_err();

        assert_eq!(status_of(&error), StatusCode::SERVICE_UNAVAILABLE);
        // The delay doubles from half a second up to ten, each less up to a quarter.
        let waits = waits(&client);
        let longest = [0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0, 10.0, 10.0];
        assert_eq!(waits.len(), longest.len(), "{waits:?}");
        for (wait, longest) in waits.iter().zip(longest) {
            assert!((0.75 * longest..=longest).contains(wait), "{waits:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_can_set_its_own_max_retries() {
        let client = scripted(|_| answered(StatusCode::SERVICE_UNAVAILABLE));

        let error = client.send(post().max_retries(0)).await.unwrap_err();

        assert_eq!(status_of(&error), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(sent(&client, &RETRY_COUNT), ["0"]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_attempts_of_one_request_share_a_key_and_count_their_retries() {
        let client = scripted(|attempt| match attempt {
            0 | 1 => answered(StatusCode::SERVICE_UNAVAILABLE),
            _ => Ok(()),
        });

        client.send(post()).await.unwrap();
        client.send(post()).await.unwrap();

        assert_eq!(sent(&client, &RETRY_COUNT), ["0", "1", "2", "0"]);
        let keys = sent(&client, &IDEMPOTENCY_KEY);
        assert!(keys[0].starts_with("tinker-rust-retry-"), "{keys:?}");
        assert!(keys[0] == keys[1] && keys[1] == keys[2], "{keys:?}");
        assert_ne!(keys[2], keys[3]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_get_carries_no_idempotency_key() {
        let client = scripted(|_| Ok(()));
        let get = Request::new(Method::GET, "/api/v1/sessions").unwrap();

        client.send(get.into()).await.unwrap();

        assert_eq!(sent(&client, &IDEMPOTENCY_KEY), [""]);
        assert_eq!(sent(&client, &RETRY_COUNT), ["0"]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_server_decides_whether_a_request_is_retried() {
        let refused =
            scripted(|_| answered_saying(StatusCode::SERVICE_UNAVAILABLE, SHOULD_RETRY, "false"));
        let invited = scripted(|attempt| match attempt {
            0 => answered_saying(StatusCode::BAD_REQUEST, SHOULD_RETRY, "true"),
            _ => Ok(()),
        });

        let refusal = refused.send(post()).await.unwrap_err();
        invited.send(post()).await.unwrap();

        assert_eq!(status_of(&refusal), StatusCode::SERVICE_UNAVAILABLE);
        assert!(waits(&refused).is_empty());
        assert_eq!(waits(&invited).len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn the_server_decides_the_delay_when_it_names_one() {
        let clock = PausedClock::default();
        let client = scripted(move |attempt| match attempt {
            0 => answered_saying(StatusCode::TOO_MANY_REQUESTS, RETRY_AFTER, "7"),
            1 => {
                let date = httpdate::fmt_http_date(clock.now() + Duration::from_secs(12));
                answered_saying(StatusCode::TOO_MANY_REQUESTS, RETRY_AFTER, &date)
            }
            _ => Ok(()),
        });

        client.send(post()).await.unwrap();

        assert_eq!(waits(&client), [7.0, 12.0]);
    }
}
