//! JWT authentication for the crate's native requests.
//!
//! When the server enables JWT authentication, the SDK exchanges the caller's
//! credential for a short-lived JWT minted by the server.

pub mod credential;
pub mod exchange;
mod jwt;

use std::error::Error;
use std::fmt;
use std::future::Future;

use reqwest::header::HeaderMap;

use crate::http::ApiError;
use credential::CredentialError;
pub use jwt::Jwt;

/// Obtains a fresh JWT from the server.
pub trait TokenExchange: Send + Sync + 'static {
    /// Exchanges the caller's credential for a JWT, sending `extra_headers` with the
    /// request. No retries: the caller decides whether and when to try again.
    fn exchange(
        &self,
        extra_headers: &HeaderMap,
    ) -> impl Future<Output = Result<Jwt, AuthError>> + Send;
}

/// Failure to obtain a JWT.
#[derive(Debug, Clone)]
pub enum AuthError {
    /// The credential could not be read from its source.
    Credential(CredentialError),
    /// The credential cannot be sent as a header value.
    UnsendableCredential,
    /// The exchange's request failed: no response, a non-2xx status, or a 2xx
    /// response without a JWT.
    Api(ApiError),
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Credential(error) => write!(f, "{error}"),
            Self::UnsendableCredential => {
                write!(f, "the credential cannot be sent as a header value")
            }
            Self::Api(error) => write!(f, "the token exchange failed: {error}"),
        }
    }
}

impl Error for AuthError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Credential(error) => Some(error),
            Self::Api(error) => Some(error),
            Self::UnsendableCredential => None,
        }
    }
}

impl From<CredentialError> for AuthError {
    fn from(error: CredentialError) -> Self {
        Self::Credential(error)
    }
}

impl From<ApiError> for AuthError {
    fn from(error: ApiError) -> Self {
        Self::Api(error)
    }
}
