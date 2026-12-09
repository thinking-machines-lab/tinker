//! An HTTP client that authenticates the requests it sends.

#![allow(dead_code)]

use std::error::Error;
use std::fmt;

use reqwest::header::{HeaderName, HeaderValue, WWW_AUTHENTICATE};

use super::credential::Credential;
use super::{AuthError, Authenticator};
use crate::http::retry::AsApiError;
use crate::http::{ApiError, HttpClient, Request, Response, StatusCode};

const API_KEY_HEADER: HeaderName = HeaderName::from_static("x-api-key");

/// Wraps an HTTP client and authenticates every request with a token from an
/// [`Authenticator`], sent as `X-API-Key`.
///
/// If the server rejects the token itself (a 401 marked `invalid_token`), the
/// client asks the authenticator for a replacement and sends the request once
/// more, as the Python SDK's auth flow does.
pub(super) struct AuthedHttpClient<C, A> {
    http: C,
    auth: A,
}

impl<C, A> AuthedHttpClient<C, A> {
    pub(super) fn new(http: C, auth: A) -> Self {
        Self { http, auth }
    }
}

impl<C, A> HttpClient for AuthedHttpClient<C, A>
where
    C: HttpClient<Request = Request, Error = ApiError>,
    A: Authenticator,
{
    type Request = Request;
    type Error = AuthedRequestError;

    /// Sends `request` with the authenticator's token. Any `X-API-Key` header that
    /// the request sets is replaced.
    async fn send(&self, request: Request) -> Result<Response, AuthedRequestError> {
        let token = self.auth.token().await?;
        let attempt = with_token(request.clone(), &token)?;
        let rejection = match self.http.send(attempt).await {
            Err(ApiError::Status(response)) if is_invalid_token(&response) => response,
            outcome => return Ok(outcome?),
        };
        match self.auth.replace(&token).await? {
            Some(token) => Ok(self.http.send(with_token(request, &token)?).await?),
            None => Err(ApiError::Status(rejection).into()),
        }
    }
}

fn with_token(request: Request, token: &Credential) -> Result<Request, AuthError> {
    let token = HeaderValue::try_from(token).map_err(|_| AuthError::UnsendableCredential)?;
    Ok(request.header(API_KEY_HEADER, token))
}

/// Whether the server rejected the request's token itself (RFC 6750), as opposed to
/// refusing the request for another reason.
fn is_invalid_token(response: &Response) -> bool {
    response.status == StatusCode::UNAUTHORIZED
        && response
            .headers
            .get_all(WWW_AUTHENTICATE)
            .iter()
            .filter_map(|challenge| challenge.to_str().ok())
            .any(|challenge| challenge.contains(r#"error="invalid_token""#))
}

/// A failed request of an [`AuthedHttpClient`].
#[derive(Debug, Clone)]
pub(super) enum AuthedRequestError {
    /// No token could be obtained for the request, or no replacement for a token
    /// that the server rejected.
    Auth(AuthError),
    /// The request itself failed.
    Request(ApiError),
}

impl fmt::Display for AuthedRequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auth(error) => write!(f, "{error}"),
            Self::Request(error) => write!(f, "{error}"),
        }
    }
}

impl Error for AuthedRequestError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Auth(error) => Some(error),
            Self::Request(error) => Some(error),
        }
    }
}

/// Only a failed request is retried. A request that could not be authenticated is
/// not.
impl AsApiError for AuthedRequestError {
    fn as_api_error(&self) -> Option<&ApiError> {
        match self {
            Self::Auth(_) => None,
            Self::Request(error) => Some(error),
        }
    }
}

/// A failed request of the token exchange is an [`AuthError::Api`].
impl From<AuthedRequestError> for AuthError {
    fn from(error: AuthedRequestError) -> Self {
        match error {
            AuthedRequestError::Auth(error) => error,
            AuthedRequestError::Request(error) => Self::Api(error),
        }
    }
}

impl From<AuthError> for AuthedRequestError {
    fn from(error: AuthError) -> Self {
        Self::Auth(error)
    }
}

impl From<ApiError> for AuthedRequestError {
    fn from(error: ApiError) -> Self {
        Self::Request(error)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use bytes::Bytes;
    use reqwest::header::HeaderMap;

    use super::super::credential::CredentialError;
    use super::*;
    use crate::http::retry::{RetryingHttpClient, DEFAULT_MAX_RETRIES};
    use crate::http::{Method, RequestLine};
    use crate::time::tests::PausedClock;

    /// A fake server. It answers 200, except that a request with one of the
    /// `rejected` tokens gets a 401 marked `invalid_token`. It records the token of
    /// each request.
    struct FakeHttp {
        rejected: Vec<String>,
        tokens: Mutex<Vec<String>>,
    }

    impl HttpClient for FakeHttp {
        type Request = Request;
        type Error = ApiError;

        async fn send(&self, request: Request) -> Result<Response, ApiError> {
            let token = request.headers[API_KEY_HEADER].to_str().unwrap().to_owned();
            let rejected = self.rejected.contains(&token);
            self.tokens.lock().unwrap().push(token);
            let response = |status, headers| Response {
                request: RequestLine {
                    method: Method::GET,
                    base_url: "https://tinker.example".to_owned(),
                    path: "/api/v1/sessions".to_owned(),
                },
                status,
                headers,
                body: Bytes::new(),
            };
            if rejected {
                let challenge = HeaderValue::from_static(r#"Bearer error="invalid_token""#);
                let headers = HeaderMap::from_iter([(WWW_AUTHENTICATE, challenge)]);
                let rejection = response(StatusCode::UNAUTHORIZED, headers);
                return Err(ApiError::Status(Box::new(rejection)));
            }
            Ok(response(StatusCode::OK, HeaderMap::new()))
        }
    }

    /// A fake authenticator with a fixed token and a fixed replacement for it.
    /// Without a token, it fails.
    struct FakeAuth {
        token: Option<&'static str>,
        replacement: Option<&'static str>,
    }

    impl Authenticator for FakeAuth {
        async fn token(&self) -> Result<Credential, AuthError> {
            match self.token {
                Some(token) => Ok(Credential::from(token.to_owned())),
                None => Err(AuthError::from(CredentialError::Empty)),
            }
        }

        async fn replace(&self, _rejected: &Credential) -> Result<Option<Credential>, AuthError> {
            Ok(self
                .replacement
                .map(|token| Credential::from(token.to_owned())))
        }
    }

    /// A client of a server that rejects the `rejected` tokens.
    fn client(rejected: &[&str], auth: FakeAuth) -> AuthedHttpClient<FakeHttp, FakeAuth> {
        let http = FakeHttp {
            rejected: rejected.iter().map(|token| (*token).to_owned()).collect(),
            tokens: Mutex::new(Vec::new()),
        };
        AuthedHttpClient::new(http, auth)
    }

    fn request() -> Request {
        Request::new(Method::GET, "/api/v1/sessions").unwrap()
    }

    /// The tokens of the requests that the client's server received, in order.
    fn sent<A>(client: &AuthedHttpClient<FakeHttp, A>) -> Vec<String> {
        client.http.tokens.lock().unwrap().clone()
    }

    fn is_unauthorized(error: &AuthedRequestError) -> bool {
        matches!(error, AuthedRequestError::Request(ApiError::Status(response))
            if response.status == StatusCode::UNAUTHORIZED)
    }

    #[tokio::test]
    async fn a_request_is_sent_with_the_authenticators_token() {
        let auth = FakeAuth {
            token: Some("first"),
            replacement: None,
        };
        let client = client(&[], auth);

        client.send(request()).await.unwrap();

        assert_eq!(sent(&client), ["first"]);
    }

    #[tokio::test]
    async fn a_rejected_token_is_replaced_and_the_request_sent_once_more() {
        let auth = FakeAuth {
            token: Some("first"),
            replacement: Some("second"),
        };
        let client = client(&["first"], auth);

        client.send(request()).await.unwrap();

        assert_eq!(sent(&client), ["first", "second"]);
    }

    #[tokio::test]
    async fn a_request_whose_replacement_token_is_rejected_too_fails_with_the_401() {
        let auth = FakeAuth {
            token: Some("first"),
            replacement: Some("second"),
        };
        let client = client(&["first", "second"], auth);

        let error = client.send(request()).await.unwrap_err();

        assert!(is_unauthorized(&error), "{error}");
        assert_eq!(sent(&client), ["first", "second"]);
    }

    #[tokio::test]
    async fn a_rejected_token_without_a_replacement_fails_with_the_401() {
        let auth = FakeAuth {
            token: Some("first"),
            replacement: None,
        };
        let client = client(&["first"], auth);

        let error = client.send(request()).await.unwrap_err();

        assert!(is_unauthorized(&error), "{error}");
        assert_eq!(sent(&client), ["first"]);
    }

    #[tokio::test]
    async fn a_request_that_cannot_be_authenticated_is_not_sent() {
        let auth = FakeAuth {
            token: None,
            replacement: None,
        };
        let client = client(&[], auth);

        let error = client.send(request()).await.unwrap_err();

        assert!(matches!(error, AuthedRequestError::Auth(_)), "{error}");
        assert!(sent(&client).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_that_cannot_be_authenticated_is_not_retried() {
        let auth = FakeAuth {
            token: None,
            replacement: None,
        };
        let client = RetryingHttpClient::new(
            client(&[], auth),
            DEFAULT_MAX_RETRIES,
            PausedClock::default(),
        );
        let started = tokio::time::Instant::now();

        let error = client.send(request().into()).await.unwrap_err();

        assert!(matches!(error, AuthedRequestError::Auth(_)), "{error}");
        // A retry would have waited for its backoff first.
        assert_eq!(started.elapsed(), std::time::Duration::ZERO);
    }
}
