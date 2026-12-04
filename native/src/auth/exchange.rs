//! Exchanges a credential for a JWT at the server's token endpoint.

use bytes::Bytes;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, ACCEPT, CONTENT_TYPE};
use serde::Deserialize;

use super::credential::{Credential, CredentialSource};
use super::{AuthError, Jwt, TokenExchange};
use crate::http::{ApiError, Method, PooledHttpClient, Request, Response};
use crate::time::Clock;

const TOKEN_PATH: &str = "/api/v1/auth/token";
const API_KEY_HEADER: HeaderName = HeaderName::from_static("x-api-key");

/// Response body of the token endpoint on success.
#[derive(Deserialize)]
struct AuthTokenResponse {
    jwt: String,
}

/// A [`TokenExchange`] over HTTP: `POST /api/v1/auth/token` with the credential in
/// `X-API-Key`, which returns `{"jwt": ...}`.
pub struct HttpTokenExchange {
    http: PooledHttpClient,
    source: CredentialSource,
    /// Used to check whether a credential that is itself a JWT has expired.
    clock: Box<dyn Clock>,
}

impl HttpTokenExchange {
    pub fn new(http: PooledHttpClient, source: CredentialSource, clock: impl Clock) -> Self {
        Self {
            http,
            source,
            clock: Box::new(clock),
        }
    }
}

impl TokenExchange for HttpTokenExchange {
    async fn exchange(&self, extra_headers: &HeaderMap) -> Result<Jwt, AuthError> {
        let credential = self.source.credential(self.clock.now()).await?;
        let credential =
            HeaderValue::try_from(&credential).map_err(|_| AuthError::UnsendableCredential)?;
        let request =
            Request::new(Method::POST, TOKEN_PATH).expect("the token path starts with `/`");
        // The extra headers are set first, so that they cannot override the
        // exchange's own headers.
        let request = extra_headers
            .iter()
            .fold(request, |request, (name, value)| {
                request.header(name.clone(), value.clone())
            })
            .header(ACCEPT, HeaderValue::from_static("application/json"))
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(API_KEY_HEADER, credential)
            .body("{}");
        let response = self.http.send(request).await?;
        match serde_json::from_slice::<AuthTokenResponse>(&response.body) {
            Ok(token) => Ok(Jwt::from(Credential::from(token.jwt))),
            // The body is dropped from the error because it may contain a JWT in an
            // unexpected shape.
            Err(_) => Err(ApiError::ResponseValidation(Box::new(Response {
                body: Bytes::new(),
                ..response
            }))
            .into()),
        }
    }
}
