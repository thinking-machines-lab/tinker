//! Exchanges a credential for a JWT at the server's token endpoint.

use bytes::Bytes;
use reqwest::header::{HeaderValue, ACCEPT, CONTENT_TYPE};
use serde::Deserialize;

use super::credential::Credential;
use super::{AuthError, Jwt, TokenExchange};
use crate::http::{ApiError, HttpClient, Method, Request, Response};

const TOKEN_PATH: &str = "/api/v1/auth/token";

/// Response body of the token endpoint on success.
#[derive(Deserialize)]
struct AuthTokenResponse {
    jwt: String,
}

/// A [`TokenExchange`] over HTTP: `POST /api/v1/auth/token`, which returns
/// `{"jwt": ...}`.
///
/// The exchange leaves auth and retries to its client, which sends the caller's
/// credential with the request and retries it.
pub struct HttpTokenExchange<C> {
    http: C,
}

impl<C> HttpTokenExchange<C> {
    pub fn new(http: C) -> Self {
        Self { http }
    }
}

impl<C> TokenExchange for HttpTokenExchange<C>
where
    C: HttpClient,
    C::Request: From<Request>,
    AuthError: From<C::Error>,
{
    async fn exchange(&self) -> Result<Jwt, AuthError> {
        let request = Request::new(Method::POST, TOKEN_PATH)
            .expect("the token path starts with `/`")
            .header(ACCEPT, HeaderValue::from_static("application/json"))
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body("{}");
        let response = self.http.send(request.into()).await?;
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

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, SystemTime};

    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    use axum::routing::post;
    use axum::Router;

    use super::super::client::AuthedHttpClient;
    use super::super::credential::{CredentialAuthenticator, CredentialSource};
    use super::super::jwt::tests::jwt;
    use super::*;
    use crate::http::retry::{RetryingHttpClient, DEFAULT_MAX_RETRIES};
    use crate::http::{ClientConnectionPoolType, ClientConnectionRegistry, HttpClientConfig, Url};
    use crate::time::SystemClock;

    #[tokio::test]
    async fn the_exchange_sends_the_credential_and_retries_a_failed_request() {
        // The token endpoint: unavailable for the first request, then it mints `minted`.
        let issued = SystemTime::now();
        let minted = jwt(issued, issued + Duration::from_secs(3600));
        let requests = Arc::new(Mutex::new(Vec::<HeaderMap>::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let handle = {
            let requests = requests.clone();
            let body = format!(r#"{{"jwt": "{}"}}"#, minted.expose());
            move |headers: HeaderMap| async move {
                let mut requests = requests.lock().unwrap();
                requests.push(headers);
                if requests.len() == 1 {
                    let retry_now = [("retry-after-ms", "1")];
                    return (StatusCode::SERVICE_UNAVAILABLE, retry_now).into_response();
                }
                body.into_response()
            }
        };
        let app = Router::new().route(TOKEN_PATH, post(handle));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let config = HttpClientConfig {
            base_url: Url::parse(&base_url).unwrap(),
            pool_type: ClientConnectionPoolType::Auth,
            headers: reqwest::header::HeaderMap::new(),
            timeout: Duration::from_secs(5),
        };
        let http = ClientConnectionRegistry::global().unwrap().get(config);
        let source = CredentialSource::ApiKey(Credential::from("tml-key".to_owned()));
        let auth = CredentialAuthenticator::new(source, SystemClock);
        let http = AuthedHttpClient::new(http, auth);
        let http = RetryingHttpClient::new(http, DEFAULT_MAX_RETRIES, SystemClock);
        let exchange = HttpTokenExchange::new(http);

        let token = exchange.exchange().await.unwrap();

        assert_eq!(token.credential(), &minted);
        let requests = requests.lock().unwrap();
        let received = |name: &str| -> Vec<&str> {
            requests
                .iter()
                .map(|headers| headers[name].to_str().unwrap())
                .collect()
        };
        assert_eq!(received("x-api-key"), ["tml-key", "tml-key"]);
        assert_eq!(received("x-stainless-retry-count"), ["0", "1"]);
        let keys = received("x-idempotency-key");
        assert_eq!(keys[0], keys[1]);
    }
}
