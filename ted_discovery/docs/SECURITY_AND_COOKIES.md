# Authentication: what is secure, what is not

## Implemented (verified by `tests/test_auth.py` and `scripts/e2e_curio.py auth`)
- Salted scrypt password hashes (PBKDF2-SHA256 fallback); no plain-text passwords stored.
- Session tokens: 256-bit random, only the SHA-256 hash is stored; 14-day expiry; revoked on logout, password change and account deletion.
- Lockout: 5 failed logins for one email in 10 minutes blocks further attempts, even with the right password.
- Per-user saved talks; deleting an account removes its sessions and saved talks.

## The cookie limitation (why this is NOT production-secure)
Streamlit has no supported Python API to set response cookies. The `curio_session` cookie is therefore written by a small
script in the page. Consequences: the cookie is **not HttpOnly**, so any script running on the page can read it, and a
cross-site scripting bug anywhere in the app would expose sessions. `Secure` is not set either (it would break plain-HTTP
local use). `SameSite=Lax` is set.

## Alternatives evaluated
| Option | Verdict |
|---|---|
| `st.login()` with an OIDC provider (Streamlit's own identity support) | The supported route. Cookies are managed by Streamlit and are not readable by page JS. It needs an external identity provider (for example Google) and secrets configuration, so it was not used for a self-contained offline demo. Recommended for any real deployment. |
| Reverse proxy (nginx, Caddy, oauth2-proxy) setting HttpOnly, Secure cookies in front of Streamlit | Works, outside the scope of this project. |
| `st.context.cookies` | Read-only. It reads the cookie; it cannot set one. Used here only for reading. |
| Third-party cookie component | Same JS-readable limitation or an extra dependency. Rejected. |

## Password reset (added)
- Token: 256-bit random, only its SHA-256 hash stored; expires in 30 minutes; single use (atomic UPDATE, so a race cannot use it twice); a new request invalidates earlier links; max 3 requests per hour per account.
- A successful reset revokes every session and clears the lockout.
- Identical response for registered and unknown emails (no account enumeration through the UI). Timing differences were not measured.
- Logging: `curio.auth` events (login ok/fail, lockout, reset requested/used) never contain passwords, tokens or emails in full.
- Delivery: SMTP via environment variables, tested only against an in-process sink, never a real provider. Without SMTP the UI does not claim an email was sent.
- Verified by `tests/test_auth_reset.py` and e2e `auth3`/`auth3b`.

## Not provided
Email verification, multi-factor authentication, rate limiting by IP, CSRF tokens beyond SameSite.
The UI says so and never claims otherwise.

## Remaining limitations (honest list)
1. JS-set, non-HttpOnly, non-Secure session cookie.
2. No IP rate limiting; lockout is per email (so an attacker can lock a known email out).
3. No email verification; anyone can register any address.
4. Reset email unverified with a real provider.
5. SQLite on local disk; no encryption at rest.
6. No independent security review.

**Do not deploy this publicly.** Use it locally or on a trusted network, or replace login with `st.login()`.

## Polish pass changes
Added indexes, 24-hour pruning of login attempts and deletion of expired sessions. Nothing changes the main limitation: the session cookie is set by JavaScript and readable by page scripts, so CURIO is not production-secure. Before public deployment: HTTPS, HttpOnly/Secure/SameSite cookies or st.login() with an OIDC provider, email verification and password reset, rate limiting per IP, CSRF review, a server database instead of local SQLite, and an independent security review.
