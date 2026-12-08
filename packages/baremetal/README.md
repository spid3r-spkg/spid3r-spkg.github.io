<p align="center"><img src="icon.png" width="96" alt="baremetal logo" /></p>

# `baremetal` — Spid3r Unikernel Package for ReturnInfinity BareMetal OS

Build sub-100 KiB standalone **x86-64 bare-metal unikernels** in **Spid3r** (`>= 1.7.0`) targeting [ReturnInfinity BareMetal OS](https://github.com/ReturnInfinity/BareMetal-OS) — without modifying the core Spid3r compiler or standard library.

---

## Architecture

```text
Spid3r source (.matrix)
  │  spid3r build <app.matrix> --freestanding --entry spid3r_main
  │    --emit-obj --release --target x86_64-unknown-none --target-cpu x86-64
  ▼
app.o (ELF x86_64-unknown-none, zero host OS symbols)
  │  linked with csrc/{crt0.c, baremetal_rt_shim.c, libBareMetal.c}
  │  via ld --no-relax -T csrc/app.ld + llvm-objcopy -O binary
  ▼
init.app (~23–61 KiB flat x86-64 payload linked at 0xFFFF800000000000)
  │  written into BMFS image + fat32.img -> baremetal_os.img
  ▼
Pure64 -> BareMetal Kernel -> Monitor auto-loads init.app -> Spid3r main()
```

### Design Principles
- **Zero dynamic heap / zero GC in bare-metal payloads:** `csrc/baremetal_rt_shim.c` implements Spid3r's exact 16-byte `ValueV2` ABI (`TAG_NULL`, `TAG_BOOL`, `TAG_INT`, `TAG_FLOAT`, `TAG_HEAP`, `TAG_SSO_BASE`) backed exclusively by small static pools for string literals, globals, and compiled function descriptors.
- **Zero-copy / bounds-checked static scratch buffer:** `src/mem.matrix` exposes a 64 KiB 64-byte-aligned scratch buffer with strict offset/width bounds checks (`bm_peek_*`, `bm_poke_*`, `bm_mem_zero`). Unsupported heap-allocating calls trap cleanly over COM1 serial (`[spid3r-bm TRAP]`).
- **Plain unaliased `import` in freestanding builds:** Importing `"src/lib"`, `"src/mem"`, `"src/proto"`, `"src/net"`, `"src/smp"`, `"src/storage"` directly flattens functions with zero runtime namespace hash maps (`spid3r_construct` / `spid3r_method`).
- **Baseline x86-64 ISA:** Always pass `--target-cpu x86-64` so generated code never relies on host AVX2/AVX-512 instructions unavailable inside baseline QEMU CPUs.

---

## Package Layout

- `csrc/`
  - `libBareMetal.h`, `libBareMetal.c` — ReturnInfinity BareMetal kernel call table (`0x00100010`–`0x00100040`)
  - `crt0.c`, `app.ld` — `_start` entry at `0xFFFF800000000000`, `.got` preservation before `.bss`, BSS zeroing, calls `spid3r_main()`
  - `baremetal_rt_shim.h`, `baremetal_rt_shim.c` — Zero-heap `ValueV2` runtime shim, COM1 serial + `b_output` tee, bounds-checked scratch memory, Virtio-Net packet copy wrapper, SMP AP trampoline & atomics/spinlocks, QEMU `isa-debug-exit` + ACPI `SHUTDOWN`
- `src/`
  - `ffi.matrix` — Canonical `public extern fn` declarations
  - `lib.matrix` — Serial console, uptime ticks, TSC, delay, CPU/memory queries, clean halt
  - `mem.matrix` — Bounds-checked static scratch buffer read/write helpers
  - `proto.matrix` — Pure-scalar Ethernet/IPv4/UDP parser constants, checksums, and filter policy (host & bare-metal compatible)
  - `net.matrix` — Virtio-Net NIC status, `net_rx_copy`, `net_tx_buf`, frame builders/inspectors
  - `smp.matrix` — Multi-core AP+BSP dispatch (`smp_dispatch`), atomics, spinlocks
  - `storage.matrix` — BareMetal NVS (`b_nvs_read` / `b_nvs_write`) 4K sector wrappers
  - `cli.matrix` — `spid3r-bm` host developer CLI (`doctor`, `build`, `run`, `version`, `help`)
- `examples/`
  - `hello_serial.matrix` — Serial console telemetry, `fib(30)` check, scratch buffer check
  - `packet_filter.matrix` — Ethernet+IPv4+UDP checksum verification & port filter + Virtio-Net NIC inspection
  - `smp_compute.matrix` — 4-core SMP deterministic parallel checksum computation
- `scripts/`
  - `build_unikernel.sh`, `run_qemu.sh`, `docker_build_and_run.ps1`, `Dockerfile.dev`
- `tests/`
  - `host_checks.matrix`, `smoke_qemu.sh`, `run_all.ps1`

---

## Prerequisites & Quickstart

### Prerequisites
- **Spid3r CLI `>= 1.7.0`** (`spid3r build --freestanding --emit-obj`)
- **Docker** (on Windows/macOS, using `Dockerfile.dev`) **or** native Linux toolchain (`gcc`, `binutils`/`ld`, `llvm-nm`/`llvm-objcopy`, `nasm`, `git`, `qemu-system-x86_64`)

### Build the Linux Toolchain Container (Windows / Cross-Dev)
```powershell
docker build -t spid3r-baremetal-dev -f Dockerfile.dev .
```

### Run All Host & Headless QEMU Smoke Tests
```powershell
powershell -ExecutionPolicy Bypass -File tests/run_all.ps1
```

Or build & boot individual examples:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/docker_build_and_run.ps1 -File examples/hello_serial.matrix -Smp 4 -Expect "SPID3R-BM: DONE"
powershell -ExecutionPolicy Bypass -File scripts/docker_build_and_run.ps1 -File examples/packet_filter.matrix -Smp 2 -Net -Expect "SPID3R-BM: PACKET_FILTER DONE"
powershell -ExecutionPolicy Bypass -File scripts/docker_build_and_run.ps1 -File examples/smp_compute.matrix -Smp 4 -Expect "SPID3R-BM: SMP_COMPUTE PASS"
```

### Host CLI
```console
$ spid3r run src/cli.matrix -- doctor
$ spid3r run tests/host_checks.matrix
```

---

## Security & Trust Model

- **Native Trust Level (T5):** `extern fn` calls linked into a BareMetal payload execute directly in ring-0 single-address-space x86-64 mode with no MMU process isolation and no `--sandbox` interpreter policy filter.
- **No Unchecked Heap/List Allocation:** Freestanding payloads stay strictly scalar + static bounds-checked scratch memory (`src/mem.matrix`). Any heap-allocating language construct triggers a deterministic serial trap (`[spid3r-bm TRAP]`) rather than silent memory corruption.
- **Target Limitations:** Requires x86-64 hardware supported by ReturnInfinity BareMetal (QEMU `q35`, Virtio-Net, Virtio-Blk/AHCI). Host stdlib networking/filesystem/GC modules (`std/http`, closures capturing mutable heap state, `spawn`) are out of scope in freestanding unikernel mode.

---

## Measured Payload Sizes (`init.app`)

| Example | `init.app` Size | Features Exercised |
| :--- | :--- | :--- |
| `examples/hello_serial.matrix` | ~23 KiB (`23,584` B) | COM1 serial, `cpu_count`, `free_memory_mib`, `fib(30)`, `src/mem` |
| `examples/packet_filter.matrix` | ~59 KiB (`60,792` B) | Ethernet/IPv4/UDP parser + checksum + policy + Virtio-Net `net_status`/`net_rx_copy` |
| `examples/smp_compute.matrix` | ~33 KiB (`33,560` B) | 4-vCPU SMP AP+BSP dispatch, atomic slots, spinlocks |
