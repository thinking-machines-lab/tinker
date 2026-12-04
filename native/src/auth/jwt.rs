//! Server-minted JWTs and the claims the SDK reads from them.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::credential::Credential;

/// Represents a JWT with the raw value and the relevant claims used by the SDK.
#[derive(Debug)]
pub struct Jwt {
    credential: Credential,
    /// The `iat` claim: when the JWT was issued.
    issued_at: Option<SystemTime>,
    /// The `exp` claim: when the JWT expires.
    expires_at: Option<SystemTime>,
    /// The `sub` claim: the URN of the principal that the JWT was issued to.
    subject: Option<String>,
    /// The `org_id` claim: the ID of the principal's organization.
    org_id: Option<String>,
    /// The `email` claim: the principal's email address. Empty for a principal that
    /// is not a user.
    email: Option<String>,
}

impl From<Credential> for Jwt {
    fn from(credential: Credential) -> Self {
        let claims = claims(credential.expose());
        let timestamp = |name: &str| {
            let seconds = claims.as_ref()?.get(name)?.as_f64()?;
            UNIX_EPOCH.checked_add(Duration::try_from_secs_f64(seconds).ok()?)
        };
        let text = |name: &str| Some(claims.as_ref()?.get(name)?.as_str()?.to_owned());
        Self {
            issued_at: timestamp("iat"),
            expires_at: timestamp("exp"),
            subject: text("sub"),
            org_id: text("org_id"),
            email: text("email"),
            credential,
        }
    }
}

impl Jwt {
    /// The raw JWT value for sending.
    pub fn credential(&self) -> &Credential {
        &self.credential
    }

    /// The JWT's total lifetime: `exp - iat`. `None` when either claim could not be
    /// read, or when `exp` is not after `iat`.
    pub fn lifetime(&self) -> Option<Duration> {
        let lifetime = self.expires_at?.duration_since(self.issued_at?).ok()?;
        (!lifetime.is_zero()).then_some(lifetime)
    }

    /// Time left at `now` before the JWT expires, zero once it has; `None` when its
    /// expiry could not be read.
    pub fn runway(&self, now: SystemTime) -> Option<Duration> {
        let runway = self.expires_at?.duration_since(now);
        Some(runway.unwrap_or_default())
    }

    /// Whether the JWT has more than `margin` of runway left at `now`. A JWT whose
    /// expiry could not be read never does, so it is refreshed on every use.
    pub fn outlasts(&self, margin: Duration, now: SystemTime) -> bool {
        self.runway(now).unwrap_or_default() > margin
    }

    /// Whether the JWT has expired at `now`. A JWT whose expiry could not be read is
    /// treated as not expired.
    pub fn expired(&self, now: SystemTime) -> bool {
        self.runway(now).is_some_and(|runway| runway.is_zero())
    }
}

// The identity claims have no caller outside tests.
#[allow(dead_code)]
impl Jwt {
    /// The URN of the principal that the JWT was issued to: its `sub` claim.
    pub fn user_urn(&self) -> Option<&str> {
        self.subject.as_deref()
    }

    /// The URN of the principal's organization, built from the `org_id` claim.
    pub fn org_urn(&self) -> Option<String> {
        let org_id = self.org_id.as_ref()?;
        Some(format!("tml:organization:{org_id}"))
    }

    /// The principal's email address: the `email` claim. `None` when the claim is
    /// absent or empty, as it is for a principal that is not a user.
    pub fn email(&self) -> Option<&str> {
        self.email.as_deref().filter(|email| !email.is_empty())
    }
}

/// Decodes the payload claims of `jwt`, or returns `None` if it is not a JWT.
/// Nothing is verified, neither the signature nor any claim: the SDK reads the
/// claims only to schedule its refreshes and to report who the JWT was issued to,
/// and the server verifies the JWT.
fn claims(jwt: &str) -> Option<serde_json::Value> {
    jsonwebtoken::dangerous::insecure_decode(jwt)
        .ok()
        .map(|token| token.claims)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use base64::Engine as _;

    use super::*;

    const HOUR: Duration = Duration::from_secs(3600);

    /// A JWT issued at `issued_at` that expires at `expires_at`, both in whole
    /// seconds as issuers write them, with a dummy signature. Each has its own `jti`,
    /// so two issued at the same moment still differ.
    pub(crate) fn jwt(issued_at: SystemTime, expires_at: SystemTime) -> Credential {
        static ISSUED: AtomicU64 = AtomicU64::new(0);
        let claim = |at: SystemTime| at.duration_since(UNIX_EPOCH).unwrap().as_secs();
        with_claims(&format!(
            r#"{{"iat":{},"exp":{},"jti":"{}"}}"#,
            claim(issued_at),
            claim(expires_at),
            ISSUED.fetch_add(1, Ordering::Relaxed)
        ))
    }

    /// A JWT with the JSON object `claims` as its payload and a dummy signature.
    fn with_claims(claims: &str) -> Credential {
        let encode = |json: &str| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(json);
        Credential::from(format!(
            "{}.{}.signature",
            encode(r#"{"alg":"HS256","typ":"JWT"}"#),
            encode(claims)
        ))
    }

    /// A fixed timestamp at which the tests issue their JWTs.
    pub(crate) fn a_date() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1_700_000_000)
    }

    #[test]
    fn validity_comes_from_the_claims() {
        let issued = a_date();
        let jwt = Jwt::from(jwt(issued, issued + HOUR));
        assert_eq!(jwt.lifetime(), Some(HOUR));

        let now = issued + Duration::from_secs(600);
        assert_eq!(jwt.runway(now), Some(Duration::from_secs(3000)));
        assert!(jwt.outlasts(Duration::from_secs(600), now));
        assert!(!jwt.outlasts(HOUR, now));
        assert!(!jwt.expired(now));

        assert_eq!(jwt.runway(issued + 2 * HOUR), Some(Duration::ZERO));
        assert!(!jwt.outlasts(Duration::ZERO, issued + 2 * HOUR));
        assert!(jwt.expired(issued + HOUR));
    }

    #[test]
    fn identity_comes_from_the_claims() {
        let claims = r#"{"sub":"tml:user:u-1","org_id":"o-1","email":"user@example.com"}"#;
        let user = Jwt::from(with_claims(claims));
        assert_eq!(user.user_urn(), Some("tml:user:u-1"));
        assert_eq!(user.org_urn().as_deref(), Some("tml:organization:o-1"));
        assert_eq!(user.email(), Some("user@example.com"));

        // A principal that is not a user has an empty email claim.
        let claims = r#"{"sub":"tml:service:s-1","org_id":"o-1","email":""}"#;
        assert_eq!(Jwt::from(with_claims(claims)).email(), None);
    }

    #[test]
    fn a_credential_that_is_not_a_jwt_has_unknown_validity() {
        let opaque = Jwt::from(Credential::from("tml-api-key".to_owned()));
        assert_eq!(opaque.runway(a_date()), None);
        assert_eq!(opaque.lifetime(), None);
        assert!(!opaque.outlasts(Duration::ZERO, a_date()));
        assert!(!opaque.expired(a_date()));
    }

    #[test]
    fn debug_never_shows_the_jwt() {
        let secret = jwt(a_date(), a_date() + HOUR);
        let debug = format!("{:?}", Jwt::from(secret.clone()));
        assert!(!debug.contains(secret.expose()), "{debug}");
    }
}
