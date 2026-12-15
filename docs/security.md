# Security and access control

This page explains who can do what on an Enif server and how to lock it down: accounts and roles, the first-run setup, API keys, protecting the `/v1` API, single sign-on with OpenID Connect, reverse-proxy authentication, HTTPS, and what to check before you expose a server to a network. Read it before you make Enif reachable from other machines.

## Two doors: management and inference

Enif answers two kinds of requests on the same port:

| Area | Paths | Who gets in |
|---|---|---|
| Management | the web UI, `/api/*`, `/enif/*` | Signed-in accounts, management API keys, the local admin token, and (only before the first account exists) the machine itself |
| Inference | `/v1/*` (OpenAI- and Anthropic-compatible API) | Everyone, until you protect it; then API keys and signed-in operators or admins |
| Health | `/health` | Everyone, always |

Management access always needs credentials once the first account exists. The inference API is **open by default** so that local tools work without setup; see [Protecting /v1](#protecting-v1).

## First-run setup

A fresh server has no accounts. Until you create the first one:

- clients on the server itself have full admin access to the web UI and the management API. "On the server itself" means a direct loopback connection (`127.0.0.1` or `::1`), with no forwarding headers, that addresses the server by a loopback name such as `localhost` or `127.0.0.1`. This rule stops web pages that use DNS rebinding and local reverse proxies from borrowing the trust;
- nobody can sign in remotely; remote setup needs a one-time setup token.

Create the admin account in one of three ways:

1. **On the server:** open `http://127.0.0.1:1234/` and use the setup banner.
2. **From another machine:** open `http://<enif-host>:1234/` and enter the setup token. Enif prints it at startup and writes it to the log at warning level:

   ```bash
   journalctl -u enif | grep -i "setup token"           # system service
   docker logs enif 2>&1 | grep -i "setup token"        # Docker
   grep -i "setup token" ~/Library/Logs/Enif/enif.log   # macOS launchd agent
   ```

   A new token is generated every time the server starts while no account exists. Wrong tokens count against the sign-in rate limit.
3. **With the CLI on the server:** run it as the user the server runs as, with the same data folder:

   ```bash
   sudo -u enif ENIF_HOME=/var/lib/enif enif user add admin --role admin    # system install
   enif user add admin --role admin                                          # user install
   docker exec enif enif user add admin --role admin                         # Docker
   ```

   Without `--password-stdin` the command prints a generated 20-character password once.

As soon as the first account exists, loopback trust ends and the setup token stops working. If reverse-proxy authentication is turned on, loopback trust is off from the start.

## Accounts and roles

Every account has one of three roles. Roles are ordered: an operator can do everything a viewer can, and an admin everything an operator can.

| Role | Intended for | May do |
|---|---|---|
| **Viewer** | People who watch the server | See models, loaded slots, hardware telemetry, the request queue and log, downloads, statistics, cluster nodes, providers and routing presets, and settings without secrets. Cannot run inference. |
| **Operator** | People who use and tune models | Viewer rights, plus run inference (`/v1` and the Playground), load and unload models, save load presets (without changing extra llama-server arguments), run and apply auto-tune, rescan model folders, search Hugging Face and manage downloads, clear the request log. Named Operator keys can also upload models on workers that allow imports. |
| **Admin** | People who run the server | Everything: settings, gateway restart, runtime install and rollback, importing model files by server path, extra llama-server arguments, users, API keys, cluster nodes, providers, routing presets, model variants, clearing statistics, enabling imports and selecting models to copy |

Manage accounts on the **Users & API keys** page (admins only) or with the CLI:

```bash
enif user list
enif user add alice --role operator            # prints a generated password
echo 'a-long-password' | enif user add bob --role viewer --password-stdin
enif user passwd alice                         # new generated password; signs alice out everywhere
enif user role alice admin
enif user disable alice                        # signs alice out everywhere
enif user disable alice --undo
enif user remove alice                         # also deletes the API keys alice created
```

The CLI edits the account store (`auth.json` in the data folder) directly, so it works whether or not the server runs; a running server picks up the change within a few seconds. Run it with the server's `ENIF_HOME` (see [Operations](operations.md#files-and-directories)), preferably as the server's user. Running it as root is also safe: when Enif rewrites `auth.json` (or `config.toml`), the new file keeps the owner of the file it replaces, or of its folder when the file is new, so the service can still read it.

Rules that always hold:

- Usernames are 1 to 64 characters of letters, digits, `.`, `_`, `-` and `@`, and are unique regardless of case.
- At least one enabled admin must remain: you cannot demote, disable or delete the last one.
- You cannot delete your own account in the web UI.
- Accounts created through single sign-on or a proxy have no password; an admin can set one later if local sign-in should work too.

## Passwords and sign-in

Local passwords must be at least 8 characters and are stored as Argon2id hashes. Turn local password sign-in off under **Settings → Sign-in methods → Local accounts** (`auth.local_login = false`) when everyone signs in through single sign-on or a proxy. Enif refuses to save settings that turn off every sign-in method.

Failed sign-ins are rate-limited per client address: after 10 attempts within 15 minutes, further attempts from that address are refused until the 15 minutes have passed. A successful sign-in resets the counter. Behind a reverse proxy, turn on **Trust X-Forwarded-For** (see [HTTPS reverse proxy](#running-behind-an-https-reverse-proxy)) so the limit applies to real client addresses instead of the proxy.

Users change their own password from the web UI; this signs out their other sessions. An admin can set a new password for anyone on the Users page or with `enif user passwd`. If you lose the only admin password, reset it on the server:

```bash
sudo -u enif ENIF_HOME=/var/lib/enif enif user passwd admin
```

## Sessions and CSRF

Signing in to the web UI creates a session:

- The session cookie `enif_session` is `HttpOnly`, `SameSite=Lax` and valid for **Settings → Web access & security → Session lifetime** (`web.session_ttl_hours`, default 168 hours = 7 days).
- The cookie gets the `Secure` flag when the request arrived over HTTPS: when **Public URL** starts with `https://`, or when a trusted proxy sends `X-Forwarded-Proto: https`.
- Enif stores only a SHA-256 hash of the session token. Sessions survive server restarts.
- Changing a password, disabling an account or deleting it ends all of that account's sessions.

Every state-changing request made with a session cookie (anything other than `GET`, `HEAD` and `OPTIONS`) must carry the session's CSRF token in the `X-CSRF-Token` header; the web UI does this for you. Requests authenticated by loopback trust or proxy headers have no CSRF token, so Enif instead refuses state-changing requests whose `Origin` header names another site. API keys are not affected by either rule.

The live event stream (`/api/events`) re-checks its credentials every 30 seconds and closes when they are no longer valid.

## API keys

API keys authenticate scripts, apps and other servers. A key looks like `enif_` followed by 43 random characters and is sent in either header:

```http
Authorization: Bearer enif_...
x-api-key: enif_...
```

### Scopes

| Scope | `/v1` inference | Management API |
|---|---|---|
| `inference` | Yes | No |
| `viewer` | No (only while `/v1` is open, like any caller) | As a viewer |
| `operator` | Yes | As an operator |
| `admin` | Yes | As an admin |

Use `inference` for chat front ends such as Open WebUI and for coding agents, `operator` for the `enif` CLI against a remote server and for cluster workers (see [Cluster](cluster.md)), and `admin` only for automation that must change settings.

### Model imports on workers

By default a worker refuses model uploads. An Admin can turn on **Cluster → Accept model copies** (`cluster.accept_replicas`). While enabled, **any named Operator or Admin API key on that worker** can send files to `POST /api/cluster/replicas`. Enif does not limit uploads to a particular master. Browser sessions, Viewer keys, inference keys and the shared API key cannot upload bundles.

Use a dedicated Operator key per worker, restrict network access to trusted hosts and use HTTPS between machines. Review the worker's other management keys before enabling imports. A checksum verifies that the received bytes match the bundle. Only allow senders you trust to supply model files.

On the master, select only models you have permission to distribute. The bundle includes recognized companion files, but no provider credentials or runtime arguments. Clearing the selection stops future copies and leaves existing files on the worker. See [Automatic model copies](cluster.md#automatic-model-copies).

### Creating keys

In the web UI: **Users & API keys → Create key**, with a name, a scope and optionally **Expires after (days)** (0 = never). The key is shown once; copy it then.

With the CLI on the server:

```bash
enif apikey create open-webui --scope inference
enif apikey create remote-cli --scope operator --expires-days 90
enif apikey list
enif apikey revoke open-webui        # by name or id
```

Key names need not be unique. If several keys share the name you give to `enif apikey revoke`, the command refuses and revokes nothing; revoke the one you mean by its id from `enif apikey list`.

With the management API, using an admin key:

```bash
curl -s -X POST http://<enif-host>:1234/api/keys \
  -H "Authorization: Bearer $ENIF_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "open-webui", "scope": "inference", "expires_in_days": 90}'
```

The response contains the secret in `secret`. Listings only ever show the first characters (`enif_1a2b3c4…`).

### How keys behave

- Enif stores only a SHA-256 hash of each key. A lost key cannot be recovered; revoke it and create a new one.
- Expiry is between 1 and 3,650 days; without one the key never expires. Expired keys are rejected.
- A key created in the web UI never grants more than its creator currently has. If an admin who created an `admin` key is demoted to viewer, the key acts as a viewer key. Keys of disabled or deleted users stop working, and deleting a user deletes their keys.
- Keys created with the CLI have no creator and keep their scope.
- A key that is presented but unknown, revoked or expired is rejected with `401` on the management API and on a protected `/v1`. An open `/v1` serves such a request like one without a key.

The CLI uses a key for remote commands:

```bash
export ENIF_SERVER_URL=http://gpu-server-1:1234
export ENIF_API_KEY=enif_...
enif ps
enif load qwen3-30b-a3b
```

## Protecting /v1

`/v1` requires credentials as soon as **any** of these is true:

- **Settings → API access → Require an API key for /v1** is on (`auth.require_api_key = true`);
- at least one key with the `inference` scope exists;
- a shared key is set (below).

Management keys (`viewer`, `operator`, `admin`) do not lock `/v1` on their own. While `/v1` is open, every request is served: requests without a key, requests with a key Enif does not know (many clients insist on sending some placeholder value), and requests from viewer keys or viewer sessions.

Once `/v1` is protected, these callers may run inference: `inference`, `operator` and `admin` keys; signed-in operators and admins (the Playground); and the shared key. An unknown, revoked or expired key gets `401`; viewer accounts and viewer keys get `403`. Loopback trust before the first account never covers `/v1`.

**Shared key.** `server.api_key` in `config.toml` (shown as **Shared API key** in Settings; `enif serve --api-key <key>` sets one for that run only, without saving it) is a single key from older versions. It works for `/v1` and also grants **operator** access to the management API. Prefer named keys, which you can scope, expire and revoke one by one.

**CORS.** **Settings → Gateway → Allow browser apps on other origins (CORS)** (`server.cors_enabled`, on by default) lets web pages from any origin call `/v1` from a browser. The management API never sends CORS headers. Turn CORS off unless you use a browser-based client served from another address; with an open `/v1`, any web page a user on your network opens could otherwise send requests to your server.

## Single sign-on with OpenID Connect

Enif can sign people in through any OpenID Connect provider: GitLab, Keycloak, Authentik, Microsoft Entra ID, Google and others. It uses the authorization code flow with PKCE and maps the provider's groups to Enif roles.

### Example: GitLab

1. In GitLab, open **Admin → Applications** (instance-wide) or **Group → Settings → Applications** and create an application:
   - **Redirect URI:** `https://enif.example.com/api/auth/oidc/callback`. Enif shows the exact value under **Settings → Sign-in methods → Redirect URI**.
   - **Confidential:** yes.
   - **Scopes:** `openid`, `profile`, `email`.
2. In Enif, set **Settings → Web access & security → Public URL** to the address people open, e.g. `https://enif.example.com`. Enif builds the redirect URI from it; without it, Enif uses the scheme and `Host` of the request, which is often wrong behind a proxy.
3. Under **Settings → Sign-in methods → Single sign-on (OpenID Connect)**:
   - turn on **Enable single sign-on**, and set **Button label** to `GitLab`;
   - **Issuer URL:** your GitLab base URL, e.g. `https://gitlab.example.com`;
   - **Client ID** and **Client secret** from the GitLab application;
   - **Groups claim:** `groups` (GitLab sends group paths such as `ml-team` or `ml-team/inference`);
   - optionally **Allowed groups**, **Admin groups**, **Operator groups** and **Role for other users**.
4. Save. The sign-in page now shows a **GitLab** button.

The same settings in `config.toml`:

```toml
[web]
public_url = "https://enif.example.com"

[auth.oidc]
enabled = true
display_name = "GitLab"
issuer_url = "https://gitlab.example.com"
client_id = "4f1c..."
# client_secret: set ENIF_OIDC_CLIENT_SECRET in the service environment instead
groups_claim = "groups"
allowed_groups = ["ml-team"]
admin_groups = ["ml-team/admins"]
operator_groups = ["ml-team"]
default_role = "viewer"
auto_create_users = true
```

Keep the client secret out of the config file by setting `ENIF_OIDC_CLIENT_SECRET` in the server's environment. It overrides `client_secret`. For a systemd service:

```bash
sudo systemctl edit enif
```

```ini
[Service]
Environment=ENIF_OIDC_CLIENT_SECRET=<secret>
```

For Docker, set it in the compose file's `environment` block.

### Group and role mapping

On every sign-in Enif reads the groups claim and applies these rules:

1. If **Allowed groups** is not empty, a user in none of them is refused ("Your account is not in a group that may use this server").
2. If **Admin groups** or **Operator groups** is set, the provider decides the role: a member of an admin group becomes admin, else a member of an operator group becomes operator, else the user gets **Role for other users**. This is re-applied on every sign-in, so removing someone from a group in GitLab demotes them in Enif at their next sign-in.
3. If neither mapping is set, new users start with **Role for other users** and admins manage roles in Enif from then on.

Group names must match exactly. The groups claim may be a list of strings or one comma-separated string.

### Accounts created by single sign-on

With **Create accounts on first sign-in** on (the default), the first sign-in creates an Enif account named after the `preferred_username` claim (falling back to `nickname`, `email`, then the subject). If the name is taken, Enif adds `-2`, `-3` and so on. The account is linked to the provider's identity (issuer and subject), so renaming the user at the provider does not create a second account. Display name and email are updated at each sign-in.

**Pre-created accounts.** An admin can create an account ahead of time for someone who will sign in through single sign-on: **Users & API keys → Add user** with the same user name the identity provider sends (compared without regard to case) and **no password**. At that person's first single sign-on, Enif links the account to their identity instead of creating a new one, and keeps the role the admin chose unless group mapping decides the role. Accounts that have a password are never linked this way, so nobody can take over a local account by choosing a matching name at the provider.

With **Create accounts on first sign-in** off, only identities that already have a linked Enif account, or a pre-created account as above, can sign in; everyone else gets "No Enif account exists for this identity". This lets you approve people one by one: turn `auto_create_users` off and add an account without a password for each person who may use the server. **Allowed groups** is the alternative when your provider's groups already describe who may sign in.

### Reference

| Setting (`[auth.oidc]`) | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Show the sign-in button and accept sign-ins |
| `display_name` | `"Single sign-on"` | Button label |
| `issuer_url` | | Issuer; `<issuer>/.well-known/openid-configuration` must exist and report the same issuer |
| `client_id` | | Client ID from the provider |
| `client_secret` | unset | Client secret; `ENIF_OIDC_CLIENT_SECRET` overrides it |
| `scopes` | `["openid", "profile", "email"]` | Requested scopes (`openid` is always added) |
| `username_claim` | `"preferred_username"` | Claim used as the Enif username |
| `groups_claim` | `"groups"` | Claim that holds the user's groups |
| `allowed_groups` | `[]` | Groups that may sign in; empty allows everyone at the provider |
| `admin_groups` | `[]` | Groups that make a user admin |
| `operator_groups` | `[]` | Groups that make a user operator |
| `auto_create_users` | `true` | Create accounts on first sign-in |
| `default_role` | `"viewer"` | Role for users in no mapped group |

How Enif talks to the provider: it fetches the discovery document (cached for an hour), sends the client secret with HTTP Basic authentication unless the provider only lists other methods, checks the ID token's issuer, audience, expiry (allowing two minutes of clock difference) and nonce, and then reads profile and group claims from the provider's UserInfo endpoint. A sign-in must finish within 10 minutes of starting it, in the same browser.

## Reverse-proxy authentication

If an authenticating proxy (oauth2-proxy, Authelia, an Authentik outpost and similar) already signs people in, Enif can trust the identity it passes on. Turn on **Settings → Sign-in methods → Reverse proxy authentication** and set the header names your proxy uses:

| Setting (`[auth.proxy]`) | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Trust identity headers from trusted proxies |
| `user_header` | `X-Forwarded-User` | Username |
| `email_header` | `X-Forwarded-Email` | Email address |
| `groups_header` | `X-Forwarded-Groups` | Comma-separated groups |
| `admin_groups`, `operator_groups` | `[]` | Group mapping, same rules as for single sign-on |
| `auto_create_users` | `true` | Create unknown users on first request |
| `default_role` | `"viewer"` | Role for users in no mapped group |

Enif only reads these headers on connections whose TCP peer is listed in **Trusted proxy addresses** (`web.trusted_proxies`, default `127.0.0.1` and `::1`). This is independent of the **Trust X-Forwarded-For** switch. Two rules keep this safe:

- **Never expose Enif's port directly while this is on.** Anyone who can reach the port from a trusted address can claim any identity. Bind Enif to `127.0.0.1` (or a private interface only the proxy uses).
- Make sure the proxy **overwrites or removes** these headers on incoming requests, so clients cannot send their own.

Users are matched by username. When group mappings are set, the role is updated on every request whose groups changed.

## The local admin token

Each time `enif serve` (or the desktop app) starts, it writes a new random token to `local-admin.token` in its data folder, readable only by the server's user on Linux and macOS. The token grants admin access, but Enif accepts it only from loopback addresses. The `enif` CLI uses it automatically when it talks to a server on the same machine and you gave no `--api-key`, which is why `enif ps` or `docker exec enif enif unload --all` work without creating a key.

The CLI finds the token through its own data folder, so run it as the server's user with the same `ENIF_HOME`:

```bash
sudo -u enif ENIF_HOME=/var/lib/enif enif ps
```

Requests made with the token appear in logs as `local-admin`.

## Running behind an HTTPS reverse proxy

Enif speaks plain HTTP. For access over a network, put a reverse proxy in front for TLS. Two things matter for the proxy configuration:

- **Turn off response buffering.** Token streams (`/v1` with `"stream": true`) and the web UI's live updates (`/api/events`) are server-sent events. A buffering proxy holds them back and the UI looks frozen.
- **Allow long requests.** A request can wait in the model-swap queue (up to the queue timeout, 300 seconds by default) and a long non-streaming generation can take minutes. Raise the proxy's read timeout accordingly.

### Caddy

```caddy
enif.example.com {
    reverse_proxy 127.0.0.1:1234 {
        flush_interval -1
    }
}
```

Caddy obtains the certificate and sets `X-Forwarded-For` and `X-Forwarded-Proto` on its own.

### nginx

```nginx
server {
    listen 443 ssl;
    server_name enif.example.com;

    ssl_certificate     /etc/ssl/certs/enif.example.com.pem;
    ssl_certificate_key /etc/ssl/private/enif.example.com.key;

    # Requests with images or long prompts can be large; Enif accepts up to 64 MiB on /v1.
    client_max_body_size 64m;

    location / {
        proxy_pass http://127.0.0.1:1234;
        proxy_http_version 1.1;
        proxy_set_header Host $http_host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Server-sent events: stream tokens and UI updates immediately.
        proxy_buffering off;
        proxy_cache off;

        proxy_read_timeout 900s;
        proxy_send_timeout 900s;
    }
}
```

### Enif settings behind a proxy

Under **Settings → Web access & security**:

- **Public URL** = `https://enif.example.com`. Needed for single sign-on redirects, used for the same-origin check, and turns on `Secure` cookies.
- **Trust X-Forwarded-For / -Proto from trusted proxies** = on, so Enif sees real client addresses (for rate limiting, statistics and logs) and detects HTTPS.
- **Trusted proxy addresses** = the address the proxy connects from. The default `127.0.0.1, ::1` fits a proxy on the same machine; for a proxy container or another host, enter its IP address.

```toml
[web]
public_url = "https://enif.example.com"
trust_proxy_headers = true
trusted_proxies = ["127.0.0.1", "::1"]
```

Enif reads `X-Forwarded-For` from the right and takes the first address that is not a trusted proxy, so clients cannot fake their address by sending their own header. Finally, bind Enif to `127.0.0.1` (`enif service install --host 127.0.0.1`, or **Settings → Gateway → Listen on → This machine**) so the proxy is the only way in.

## Restrictions on extra llama-server arguments

A load preset can pass extra arguments verbatim to `llama-server` (see [Load presets](presets.md)). Such arguments can make llama-server write files on the server or listen on another address without any authentication, so only admins may change them:

- An operator can load models and save presets, but only with the extra arguments an admin already saved for that model (or for the default preset). A request that changes them is refused with `403` ("Only admins may change extra llama-server arguments" on `/enif`, "Your role does not allow this action" on `/api`).
- The same check applies to applying an auto-tune result.

For the same reason, other settings that point Enif at files on the server are admin-only: the custom `llama-server` path, the models and runtime folders, and importing a model file by its server path.

## Network exposure checklist

Each llama-server process listens on `127.0.0.1` on a random port without authentication; only Enif's own port should be reachable from outside. Before you expose that port:

1. **Know your listen address.** `enif serve` defaults to `127.0.0.1:1234`. The system service from `install.sh --system`, `enif service install` and the Docker image listen on `0.0.0.0` (every interface).
2. **Create the admin account right away.** Until then nobody can manage the server remotely without the setup token, but `/v1` is open.
3. **Protect `/v1`.** Create an `inference` key for each client, or turn on **Require an API key for /v1**. An open `/v1` lets anyone who can reach the port run any model in your library, and load it on demand.
4. **Turn off CORS** unless a browser-based client needs it.
5. **Use HTTPS** through a reverse proxy for anything beyond a trusted LAN, and bind Enif to `127.0.0.1` behind it.
6. **Give people the lowest role they need.** Viewers cannot run inference once `/v1` is protected; operators cannot change settings or extra arguments.
7. **Use private networks or HTTPS between cluster nodes.** Worker keys travel with every forwarded request.
8. **Restrict file access** to the data folder. It contains `config.toml` (provider keys, worker keys, the Hugging Face token, possibly the OIDC client secret), `auth.json` and `local-admin.token`.

## Where secrets are stored

| Secret | Where | Protection |
|---|---|---|
| Password hashes, API key hashes, session hashes | `auth.json` in the data folder | Argon2id (passwords) or SHA-256 (keys, sessions); file mode `0600` on Linux and macOS |
| Hugging Face token, shared API key, OIDC client secret, provider API keys, cluster worker keys | `config.toml` | Plain text; file mode `0600` on Linux and macOS. The management API never returns them. |
| Local admin token | `local-admin.token` in the data folder | Replaced at every start; mode `0600`; accepted from loopback only |

On Windows these files live in your user profile and inherit its permissions. See [Operations](operations.md#files-and-directories) for the exact paths and [Configuration](configuration.md) for every setting.
