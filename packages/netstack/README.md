# netstack for Spid3r

**One package, one API, one Result contract.** `netstack` gives Spid3r
programs a consistent toolkit for network work: an HTTP/HTTPS client with
cookies, redirects, retries, multipart and proxy routing, REST and GraphQL
helpers, auth schemes (Basic / Bearer / API key / JWT HS256), URL utilities,
leveled logging, TCP/UDP/WebSocket transport and FTP/FTPS/SFTP transfers.

```
spkg install netstack        # version 0.1.0 is prepared but not published yet
```

There is deliberately **no shell interpreter** anywhere in the package. Native
traffic runs on Spid3r builtins; `curl` (proxied HTTP and FTP/FTPS/SFTP) is
driven through `exec_capture` with an argv list — never a shell.

---

## Quickstart (library)

```spid3r
import "netstack/lib" as ns;

fn main() {
    // HTTP with JSON
    let r = ns.get_json("https://api.example.com/users?page=1");
    if r.is_ok() {
        let resp = r.unwrap();
        println("status: " + string(resp["status"]));
        println(string(resp["data"]));
    }

    // auth header + request
    let auth = ns.request("GET", "https://api.example.com/me",
        ns.bearer("my-token"), null, null);

    // TCP
    let conn = ns.tp_connect("example.com", 80, map("timeout_ms", 5000));
    if conn.is_ok() {
        ns.tp_write(conn.unwrap(), "GET / HTTP/1.0\r\n\r\n", map());
        ns.tp_close(conn.unwrap());
    }

    // file transfer
    ns.ft_download("sftp://user@host.example.com/dir/report.pdf", "report.pdf",
                   map("private_key", "C:/keys/id_rsa"));
    return 0;
}
```

### The Result contract

Every network call returns `ok(map(...))` or `err("reason")`. Successful
payloads have stable keys per operation (documented on each function), and an
error always names what failed and, where relevant, the exact environment
override or install step to fix it. Pure helpers (URL encoding, header
builders, hashing) return plain values.

An HTTP response map always carries: `method`, `url`, `status`, `headers`
(lower-cased keys), `body`, `body_bytes`, `duration_ms`, `engine`.

---

## API (facade: `import "netstack/lib" as ns;`)

### Core helpers

| Functions | Notes |
| --- | --- |
| `is_fail`, `reason`, `field`, `ifield`, `bfield`, `clamp_int`, `env_text`, `ms_since`, `non_empty` | Result checks, defensive map access, small conversions |
| `parse_json`, `json_text`, `to_text`, `to_hex`, `from_hex` | JSON and hex/bytes utilities |
| `merge`, `list_contains`, `join_errors`, `preview` | map/list/error utilities |

### URL utilities

| Functions | Notes |
| --- | --- |
| `url_parse`, `url_build`, `url_join`, `url_normalize` | parse into components, rebuild, resolve relative, normalize (lowercase host, drop default ports) |
| `is_http_url`, `is_https_url`, `url_scheme`, `url_host`, `url_port`, `url_effective_port`, `url_path`, `url_origin` | accessors; invalid URLs yield `""` / `-1` instead of throwing |
| `url_encode_component`, `url_decode_component`, `url_encode_path`, `url_encode_query`, `url_parse_query`, `form_encode` | percent-encoding and query maps |
| `url_get_param`, `url_set_param`, `url_remove_param` | per-parameter edits |

Only absolute `http`/`https` URLs parse; anything else is an `err()`.

### HTTP client

| Functions | Notes |
| --- | --- |
| `request`, `get`, `head`, `post`, `put`, `patch`, `delete` | normalized entry point plus verbs; methods validated, GET/HEAD/POST/PUT/DELETE/PATCH/OPTIONS |
| `post_json`, `post_form`, `get_json` | REST conveniences with correct Content-Type |
| `response_header`, `ok_status`, `status_family` | response helpers |
| `build_multipart`, `parse_multipart`, `upload_file` | multipart forms (fields + file parts from disk or inline data) |
| `download`, `download_text` | save binary or text responses to disk |
| `new_cookie_jar`, `store_cookies`, `cookie_header`, `request_cookies` | in-memory cookie jar keyed by host |

Request options (pass as an opts map; defaults shown):

| Option | Default | Notes |
| --- | --- | --- |
| `follow_redirects` | `true` | |
| `max_redirects` | `8` | |
| `timeout_ms` | `0` (none) | best-effort: the connection is abandoned, not cancelled |
| `retries` | `0` (max 10) | attempt count, exponential backoff |
| `retry_delay_ms` | `400` | doubles per retry up to 8 s |
| `retry_statuses` | `429, 500, 502, 503, 504` | statuses that trigger a retry |
| `proxy` | `""` (direct) | non-empty routes the request through curl |
| `curl_path` | `""` (PATH / `SPID3R_NETSTACK_CURL`) | explicit curl binary |

### Auth

| Functions | Notes |
| --- | --- |
| `basic`, `basic_header`, `bearer`, `api_key` | ready-to-merge Authorization headers |
| `sha256_hex`, `hmac_sha256_hex`, `secure_equals` | hashing (key comes first in HMAC) and timing-safe comparison |
| `jwt_encode_hs256`, `jwt_decode`, `jwt_verify_hs256`, `jwt_claims` | JWT HS256 with exp/nbf/iat leeway (default 60 s, clamped 0..3600); non-HS256 algorithms are refused |
| `oauth2_client_credentials` | POSTs the client-credentials grant to a token endpoint |

### GraphQL

| Functions | Notes |
| --- | --- |
| `graphql_request`, `graphql_query`, `graphql_mutation` | JSON POST with `variables` / `operationName`; opts accept `headers`, `bearer` and every request option; payload: `status`, `data`, `errors`, `headers`, `duration_ms` |

### Logging

| Functions | Notes |
| --- | --- |
| `log_set_level`, `log_level`, `log_level_name` | levels `trace`, `debug`, `info`, `warn`, `error`, `silent` |
| `log_set_scope`, `log_scope`, `log_set_colors` | scoped, optional ANSI colors |
| `log`, `log_trace`, `log_debug`, `log_info`, `log_warn`, `log_error`, `log_result` | emit one line; `log_result` prints JSON or the error text |

### TCP / UDP transport (`tp_` prefix)

| Functions | Notes |
| --- | --- |
| `tp_connect` / `tp_connect_addr`, `tp_listen` / `tp_listen_addr` | open connections and listeners; opts: `timeout_ms` |
| `tp_accept`, `tp_accept_timeout` | accept from a listener |
| `tp_read`, `tp_read_exact`, `tp_read_line`, `tp_read_until` | reads; buffered line reads per handle |
| `tp_write`, `tp_write_bytes`, `tp_set_timeout` | writes and per-handle timeout |
| `tp_local`, `tp_peer`, `tp_info`, `tp_is_open` | generic metadata (TCP conns, listeners, UDP sockets) |
| `tp_poll`, `tp_close` | readiness polling, idempotent close |
| `tp_bind` / `tp_bind_addr`, `tp_send`, `tp_send_parts`, `tp_recv`, `tp_broadcast` | UDP |
| `format_addr`, `split_addr`, `is_valid_port`, `is_valid_bind_port`, `resolve_timeout`, `resolve_max`, `bytes_to_string` | shared utils (unprefixed) |

Handles are plain maps (`kind: "tcp" | "udp"`) — callers never juggle raw
socket ints. Operations on closed handles never throw; they return `err()`.

### WebSocket (`ws_` prefix)

| Functions | Notes |
| --- | --- |
| `ws_open` | open `ws://` or `wss://` |
| `ws_write`, `ws_write_bytes` | send text/binary frames |
| `ws_read` | next message: `{type: "text"|"binary"|"closed", data}` |
| `ws_recv_raw`, `ws_text`, `ws_binary` | raw passthrough and typed receive |
| `ws_disconnect`, `ws_is_open`, `ws_info` | lifecycle |

`ws_send`, `ws_send_bytes`, `ws_recv` and `ws_close` are native builtin
names, so the facade respells them (`ws_write`, `ws_read`, `ws_disconnect`).

### FTP / FTPS / SFTP (`ft_` prefix)

| Functions | Notes |
| --- | --- |
| `ft_default_opts` | normalized opts map (see below) |
| `ft_validate_host`, `ft_validate_port`, `ft_validate_user`, `ft_validate_password`, `ft_validate_remote_path`, `ft_validate_local_path` | input validation |
| `ft_parse_target` | parse `ftp://` / `ftps://` / `sftp://` targets (scheme, host, port, user, password, path) |
| `ft_resolve_curl`, `ft_resolve_sftp` | engine binary resolution |
| `ft_capabilities`, `ft_probe` | usable engines plus resolved tool paths/versions |
| `ft_upload`, `ft_download` | transfers |
| `ft_list_remote`, `ft_delete`, `ft_mkdir` | remote operations |

Engines: curl is preferred (handles ftp, ftps and sftp); the OpenSSH `sftp`
client is an optional fallback for SFTP (password auth there needs `sshpass`;
key auth works out of the box). Default ports: 21 (ftp), 990 (ftps), 22
(sftp); `port: 0` means "scheme default". Transfer targets embed userinfo
(`sftp://user@host/path`) which opts can override.

Transfer opts: `port`, `user`, `password`, `private_key`, `known_hosts`,
`insecure` (skip host key verification — dev only), `ssl` (explicit FTPS via
`--ssl-reqd`), `active_mode`, `timeout_ms`, `engine` (`auto` | `curl` |
`sftp`), `curl_path`, `sftp_path`.

### Capability matrix (v0.1.0)

| Capability | Engine | Notes |
| --- | --- | --- |
| HTTP/HTTPS requests | `http_fetch` | method validation, normalized response map |
| Redirects | `http_fetch` opts | on by default, up to 8 hops |
| Timeouts | `spawn` + poll | best-effort; timed-out connections are abandoned |
| Retries | package logic | backoff, retriable statuses configurable |
| Cookies | package logic | in-memory jar keyed by host |
| Multipart upload/download | `multipart_*`, `write_bytes` | file parts from disk or inline data |
| Proxy | `exec_capture("curl", …)` | only when the `proxy` opt is set; argv list, no shell |
| Auth | `base64_*`, `sha256`, `hmac_sha256` | Basic / Bearer / API key / JWT HS256 / OAuth2 CC |
| GraphQL | `http_fetch` + `json_*` | error surfacing per GraphQL convention |
| Logging | package state | leveled, scoped, optional colors |
| TCP / UDP | native `tcp_*` / `udp_*` builtins | uniform handle-based layer |
| WebSocket | native `ws_*` builtins | text/binary frames, clean-close detection |
| FTP / FTPS / SFTP | curl, optional OpenSSH sftp | argv list, never a shell |

---

## CLI

netstack has **no CLI yet**. A `nshttp` CLI (scripted requests, request-file
format, export as cURL arguments) is planned for v0.3.0 — see `PLAN.md`.
Until then the package is used as a library, and one-off requests can be run
with `spid3r run your_script.mt`.

---

## Environment overrides

| Variable | Effect |
| --- | --- |
| `SPID3R_NETSTACK_CURL` | full path to curl (proxy path and all FTP/FTPS/SFTP transfers) |
| `SPID3R_NETSTACK_SFTP` | full path to the OpenSSH sftp client (fallback engine) |
| `SPID3R_NET_TIMEOUT_MS` | process-start TCP connect timeout read by the runtime |

Missing tools are never fatal: the call returns an actionable error naming
the variable to set or the tool to install.

---

## Development

```bash
spid3r check src/*.mt tests/*.mt
spid3r run tests/test_core.mt
spid3r run tests/test_url.mt
spid3r run tests/test_auth.mt
spid3r run tests/test_http_shapes.mt
spid3r run tests/test_transport_shapes.mt
spid3r run tests/test_file_transfer_shapes.mt
spid3r test
```

The tests are hardware-independent and perform **no live network writes**:
they exercise parsing, option normalization, auth header construction, result
shapes and safe invalid-input handling. Every network-touching call in the
suite is driven only with inputs that fail validation before any I/O, or with
closed/fake handles. Live smoke tests (real endpoints, real servers) are a
separate pre-publish step tracked in `PLAN.md`.

Version 0.1.0 is prepared but not published. Publishing should wait until the
live smoke tests pass on each target OS.
