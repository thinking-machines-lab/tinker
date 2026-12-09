//! Credential type for representing secrets that should never be logged or exposed,
//! the source the caller's credential comes from, and the authenticator that sends
//! that credential.

use std::fmt;
use std::process::ExitStatus;
use std::time::{Duration, SystemTime};

use reqwest::header::{HeaderValue, InvalidHeaderValue};

use super::{AuthError, Authenticator, Jwt};
use crate::time::Clock;

/// A secret string value that should never be logged. Implements
/// `Debug` and `Display` to show a redacted value instead of the secret string.
#[derive(Clone, PartialEq, Eq)]
pub struct Credential {
    secret: String,
}

impl Credential {
    /// The secret itself for sending or decoding.
    /// Should never be logged.
    pub fn expose(&self) -> &str {
        &self.secret
    }
}

impl From<String> for Credential {
    fn from(secret: String) -> Self {
        Self { secret }
    }
}

/// Converts the credential to a header value marked sensitive, so that the value's
/// `Debug` output is redacted and HTTP/2 keeps it out of the header compression
/// table.
impl TryFrom<&Credential> for HeaderValue {
    type Error = InvalidHeaderValue;

    fn try_from(credential: &Credential) -> Result<Self, Self::Error> {
        let mut value = HeaderValue::from_str(&credential.secret)?;
        value.set_sensitive(true);
        Ok(value)
    }
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<REDACTED>")
    }
}

impl fmt::Display for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<REDACTED>")
    }
}

/// Max run time of a credential command. The command runs as part of an exchange
/// that callers wait for, and the HTTP timeout does not cover it.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(60);

/// Where the caller's credential comes from. Python chooses the source from the
/// environment and the client's arguments; that selection logic stays in Python.
#[derive(Clone)]
pub enum CredentialSource {
    /// A fixed API key, or a JWT the caller obtained elsewhere.
    ApiKey(Credential),
    /// A shell command that prints a fresh credential on every run.
    Command(String),
}

impl CredentialSource {
    /// Returns the credential to exchange: the API key, or the command's output.
    /// Fails if the credential is empty, or is a JWT that has expired at `now`.
    pub async fn credential(&self, now: SystemTime) -> Result<Credential, CredentialError> {
        let credential = match self {
            Self::ApiKey(key) => key.clone(),
            Self::Command(command) => run_credential_command(command).await?,
        };
        if credential.expose().is_empty() {
            return Err(CredentialError::Empty);
        }
        // A credential that is itself a JWT past its expiry cannot be exchanged.
        if Jwt::from(credential.clone()).expired(now) {
            return Err(CredentialError::Expired);
        }
        Ok(credential)
    }
}

/// Authenticates a request with the caller's own credential, as the token exchange's
/// request is authenticated.
pub struct CredentialAuthenticator {
    source: CredentialSource,
    /// Used to check whether a credential that is itself a JWT has expired.
    clock: Box<dyn Clock>,
}

impl CredentialAuthenticator {
    pub fn new(source: CredentialSource, clock: impl Clock) -> Self {
        Self {
            source,
            clock: Box::new(clock),
        }
    }
}

impl Authenticator for CredentialAuthenticator {
    async fn token(&self) -> Result<Credential, AuthError> {
        Ok(self.source.credential(self.clock.now()).await?)
    }

    /// Reads the credential again, which runs a credential command again. Returns
    /// `None` if the source gives the rejected credential once more, as a fixed API
    /// key does.
    async fn replace(&self, rejected: &Credential) -> Result<Option<Credential>, AuthError> {
        let credential = self.token().await?;
        Ok((&credential != rejected).then_some(credential))
    }
}

/// Runs `command` through the platform shell and returns what it printed, trimmed.
/// The command is killed at the deadline, and when the task running it is dropped.
async fn run_credential_command(command: &str) -> Result<Credential, CredentialError> {
    let run = shell_command(command)
        // This kills the shell process. For a single command, `sh -c` replaces the
        // shell with the command, so the command itself is killed. The other
        // processes of a pipeline are left to finish on their own.
        .kill_on_drop(true)
        .output();
    let output = tokio::time::timeout(COMMAND_TIMEOUT, run)
        .await
        .map_err(|_| CredentialError::CommandTimedOut(COMMAND_TIMEOUT))?
        .map_err(|error| CredentialError::CommandNotRun {
            reason: error.to_string(),
        })?;
    if !output.status.success() {
        return Err(CredentialError::CommandFailed {
            status: output.status,
        });
    }
    Ok(Credential::from(
        String::from_utf8_lossy(&output.stdout).trim().to_owned(),
    ))
}

/// Builds `command` to run on the platform shell that Python's `subprocess` uses
/// with `shell=True`, so that a credential command behaves the same as in the
/// Python client.
fn shell_command(command: &str) -> tokio::process::Command {
    #[cfg(windows)]
    {
        // `cmd.exe` does not parse its command line by the rules that `arg` quotes
        // for, so the command is passed verbatim, wrapped in quotes as Python does.
        let comspec = std::env::var_os("COMSPEC").unwrap_or_else(|| "cmd.exe".into());
        let mut shell = tokio::process::Command::new(comspec);
        shell.raw_arg("/c").raw_arg(format!("\"{command}\""));
        shell
    }
    #[cfg(not(windows))]
    {
        let mut shell = tokio::process::Command::new("/bin/sh");
        shell.arg("-c").arg(command);
        shell
    }
}

/// Failure to obtain a credential.
#[derive(Debug, Clone)]
pub enum CredentialError {
    /// The key is empty, or the command printed nothing.
    Empty,
    /// The credential is a JWT that has already expired.
    Expired,
    /// The shell could not run the command.
    CommandNotRun { reason: String },
    /// The command ran and exited with a failure status. Its output is not kept
    /// because it may contain secrets.
    CommandFailed { status: ExitStatus },
    /// The command did not finish in time and was killed.
    CommandTimedOut(Duration),
}

impl fmt::Display for CredentialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "the credential is empty"),
            Self::Expired => write!(f, "the credential is a JWT that has already expired"),
            Self::CommandNotRun { reason } => {
                write!(f, "the credential command could not run: {reason}")
            }
            Self::CommandFailed { status } => {
                write!(f, "the credential command failed ({status})")
            }
            Self::CommandTimedOut(timeout) => write!(
                f,
                "the credential command did not finish within {}s and was killed",
                timeout.as_secs()
            ),
        }
    }
}

impl std::error::Error for CredentialError {}

#[cfg(test)]
mod tests {
    use super::super::jwt::tests::{a_date, jwt};
    use super::*;
    use crate::time::tests::PausedClock;

    #[test]
    fn formatting_never_shows_the_secret() {
        let credential = Credential::from("tml-secret".to_owned());
        assert_eq!(format!("{credential}"), "<REDACTED>");
        assert_eq!(format!("{credential:?}"), "<REDACTED>");
        let header = HeaderValue::try_from(&credential).unwrap();
        assert_eq!(format!("{header:?}"), "Sensitive");
    }

    #[tokio::test]
    async fn a_jwt_credential_is_refused_once_it_has_expired() {
        let now = a_date();
        let hour = Duration::from_secs(3600);
        let jwt = jwt(now - hour, now + hour);
        let source = CredentialSource::ApiKey(jwt.clone());
        assert_eq!(source.credential(now).await.unwrap(), jwt);
        let error = source.credential(now + hour).await.unwrap_err();
        assert!(matches!(error, CredentialError::Expired), "{error}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_commands_trimmed_output_is_the_credential() {
        let source = CredentialSource::Command("printf ' tml-from-command\\n'".to_owned());
        assert_eq!(
            source.credential(a_date()).await.unwrap().expose(),
            "tml-from-command"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_failing_command_is_an_error_that_shows_none_of_its_output() {
        let command = "echo tml-secret; echo tml-secret >&2; exit 3";
        let failing = CredentialSource::Command(command.to_owned());
        let error = failing.credential(a_date()).await.unwrap_err();
        assert!(
            matches!(error, CredentialError::CommandFailed { .. }),
            "{error}"
        );
        assert!(!format!("{error} {error:?}").contains("tml-secret"));
    }

    /// With tokio's clock paused, time advances to the deadline as soon as the
    /// runtime is idle.
    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_command_that_hangs_fails_at_the_deadline() {
        let hanging = CredentialSource::Command("sleep 600".to_owned());
        let error = hanging.credential(a_date()).await.unwrap_err();
        assert!(
            matches!(error, CredentialError::CommandTimedOut(COMMAND_TIMEOUT)),
            "{error}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_authenticator_refuses_a_jwt_credential_that_expired_on_its_clock() {
        let clock = PausedClock::default();
        let hour = Duration::from_secs(3600);
        let jwt = jwt(clock.now(), clock.now() + hour);
        let auth = CredentialAuthenticator::new(CredentialSource::ApiKey(jwt.clone()), clock);
        assert_eq!(auth.token().await.unwrap(), jwt);

        tokio::time::advance(hour).await;

        let error = auth.token().await.unwrap_err();
        assert!(
            matches!(error, AuthError::Credential(CredentialError::Expired)),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_rejected_credential_is_replaced_only_by_a_different_one() {
        let source = CredentialSource::Command("printf tml-from-command".to_owned());
        let auth = CredentialAuthenticator::new(source, PausedClock::default());
        let current = auth.token().await.unwrap();
        let earlier = Credential::from("tml-earlier".to_owned());

        assert_eq!(auth.replace(&earlier).await.unwrap(), Some(current.clone()));
        assert_eq!(auth.replace(&current).await.unwrap(), None);
    }
}
