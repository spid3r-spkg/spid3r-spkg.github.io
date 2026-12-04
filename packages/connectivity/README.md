# Connectivity for Spid3r

**One package, one API, three desktop backends.** `connectivity` gives Spid3r
programs a consistent way to inspect Wi-Fi, Bluetooth, network interfaces,
board identity and temperature sensors on **Windows, Linux and macOS**.

```
spkg install connectivity
spkg tool install connectivity     # also installs the `sconn` CLI
```

This is a read-first toolkit. Radio changes are attempted only where the host
OS permits a package to do so; otherwise the call returns an actionable error
instead of failing silently.

---

## Quickstart (library)

```spid3r
import "connectivity/lib" as conn;

fn main() {
    println("host: " + conn.os_name());
    println("backend: " + conn.backend_name());

    let caps = conn.capabilities().unwrap();
    println("wifi tool: " + string(caps["wifi_tool"]));

    let wifi = conn.wifi_status();
    if wifi.is_ok() {
        let w = wifi.unwrap();
        println("ssid: " + string(w["ssid"]));
    } else {
        println("wifi unavailable: " + string(wifi.unwrap_err()));
    }

    let rows = conn.interfaces().unwrap();
    println(string(rows["interfaces"]));
    return 0;
}
```

Every hardware call returns `ok(map)` or `err(string)`. A successful map always
contains `os`, `tool`, `code`, `stdout` and `stderr`, plus parsed fields.

---

## API

| Group | Functions | Notes |
| --- | --- | --- |
| Discovery | `os_name`, `backend_name`, `capabilities`, `probe`, `resolve_binary`, `binary_exists`, `run_raw` | Tool discovery and direct binary execution |
| Wi-Fi | `wifi_status`, `wifi_list`, `wifi_connect`, `wifi_disconnect` | Stored profiles on Windows; nmcli on Linux; networksetup on macOS |
| Bluetooth | `bt_status`, `bt_list`, `bt_set_power` | Power toggle needs BlueZ or blueutil; Windows returns an actionable error |
| Board | `board_info` | systeminfo / lscpu+dmidecode / system_profiler |
| Sensors | `sensors_read` | lm-sensors / CIM temperature probes / powermetrics |
| Network | `interfaces` | netsh / nmcli / networksetup |

Helper predicates `is_windows()`, `is_linux()` and `is_macos()` are also
exported. `VERSION` is exported as a constant string.

### Wi-Fi writes

```spid3r
conn.wifi_connect("MyNetwork", "");       // stored secret / saved profile
conn.wifi_connect("MyNetwork", "secret"); // Linux/macOS; Windows requires a saved profile
conn.wifi_disconnect("MyNetwork");
```

Windows does not allow a one-off password to be passed through `netsh wlan
connect`. Create the WLAN profile first, then call `wifi_connect(ssid, "")`.

### Bluetooth power

```spid3r
let r = conn.bt_set_power(true);
if r.is_err() {
    println(string(r.unwrap_err()));
}
```

Linux needs BlueZ permissions (often root). macOS needs `blueutil` installed by
the user. Windows returns a clear unsupported error and points to Settings.

---

## CLI (`sconn`)

```bash
sconn os
sconn caps
sconn probe --json
sconn interfaces
sconn wifi status
sconn wifi list --json
sconn wifi connect MyNetwork secret
sconn wifi disconnect MyNetwork
sconn bt status
sconn bt list
sconn bt power on
sconn board
sconn sensors
```

Add `--json` to any command for machine-readable output. Errors are emitted as
`{"ok":false,"error":"..."}`; success maps add `"ok":true`.

---

## Tool discovery and overrides

The package never starts a shell. It resolves binaries with an environment
override first, then PATH:

```text
SPID3R_CONN_<TOOL>    e.g. SPID3R_CONN_NMCLI=/usr/bin/nmcli
<TOOL>_PATH           e.g. FFPROBE-style generic override, NMCLI_PATH
```

On macOS the Wi-Fi device defaults to `en0`; set
`SPID3R_CONN_WIFI_DEVICE=en1` if your Mac uses a different interface.

`capabilities()` reports which tools are present. Missing tools are never
fatal: each feature returns an error that names the tool to install or the
environment variable to set.

---

## Platform notes

| OS | Backend tools | Privilege notes |
| --- | --- | --- |
| Windows | netsh, powershell, systeminfo | Bluetooth radio toggle is intentionally unsupported |
| Linux | nmcli, bluetoothctl, lscpu, sensors, optional dmidecode | dmidecode and Bluetooth power usually need root |
| macOS | networksetup, airport, system_profiler, optional blueutil, powermetrics | powermetrics needs root; airport is not present on every macOS release |

### Why iOS and Android are not targets

A registry package is Spid3r source. On desktop it can call `exec_capture()` to
run a helper binary directly. On mobile, Spid3r runs as WebAssembly inside an
AppStudio WebView and only sees host effects; it cannot start OS processes. iOS
also forbids third-party Wi-Fi/Bluetooth radio toggles, and Android removed
third-party `setWifiEnabled()` (API 29) and `BluetoothAdapter.enable()` (API 33).
A mobile solution requires a separate companion app and is tracked in
`PLAN.md` as Phase 3.

---

## Development

```bash
spid3r check src/*.mt tests/*.mt
spid3r test
spid3r run src/cli.mt os
spid3r run src/cli.mt caps
spid3r run src/cli.mt probe
```

Version 0.1.0 is prepared but not published. Publishing should wait until the
desktop smoke tests pass on each target OS.
