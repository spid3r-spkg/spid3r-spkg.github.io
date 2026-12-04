# Spid3r Package Registry (`spid3r-spkg.github.io`)

Official static, Ed25519-signed **thin-index** package registry and developer portal for the [Spid3r](https://github.com/needyamin/spid3r) programming language — seamlessly integrated with `spkm`, `spkm-gui` (SPKG Package Manager GUI), and `spkg`.

- **Registry Portal:** <https://spid3r-spkg.github.io/html/index.html>
- **All Packages:** <https://spid3r-spkg.github.io/html/packages.html>
- **Publish a Package:** <https://spid3r-spkg.github.io/html/publish.html>
- **Developer Docs:** <https://spid3r-spkg.github.io/html/docs.html>
- **Security & Trust Center:** <https://spid3r-spkg.github.io/html/security.html>

---

## Install Packages

### Using SPKM (`spkm` CLI & `spkm-gui` Desktop Package Manager)

```bash
spkm search nettools
spkm show nettools
spkm add nettools
spkm add nettools@0.1.0
spkm install --frozen
spkm update
spkm verify
spkm doctor
```

Or launch the visual **Spid3r Package Manager GUI** (`spkm-gui` or **Packages** inside `spid3r-control`), which reads this registry directly via `packages/catalog.txt` and `packages/<pkg>/index.txt`.

### Using `spkg` CLI

```bash
spkg search
spkg install nettools
spkg install nettools==0.1.0
spkg tool install <package>   # for packages declaring [bin] CLI executables
spkg tree
spkg verify
spkg audit
spkg outdated
spkg freeze --sbom
spkg uninstall nettools
```

Or declare dependencies directly in `spider.toml`:

```toml
[dependencies]
nettools = { version = "^0.1.0" }
```

---

## Enforce Ed25519 Signature Verification

Pin the registry public key in `spid3r.ini` so every catalog, release descriptor, and archive digest is verified before installation:

```ini
# spid3r.ini
[packages]
registry = https://spid3r-spkg.github.io
trust_pk = b3e682e6e8620909a3afd86548e32e453ea07436e61b088de70931b915ed65a5
```

---

## Publishing & Yanking Packages (No Cloning Required)

Authors host their package source in **their own public GitHub repository** — you never need to fork or clone `spid3r-spkg.github.io`.

1. Make sure your repository contains:
   - `spider.toml` with valid `[package]` (`name`, semver `version`, `entry` inside `src/`)
   - `src/` with your `.matrix` or `.mt` source files (mark exported APIs with `public`)
   - Optional `README.md` (rendered safely on your package page) and optional safe static `assets/`
2. Tag and push your release in your own repo:
   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```
3. Run the interactive **[Preflight Validator](https://spid3r-spkg.github.io/html/publish.html)** or open a **[Publish Package](https://github.com/spid3r-spkg/spid3r-spkg.github.io/issues/new?template=publish.yml)** issue with your `owner/repo` and tag.
4. GitHub Actions (`.github/workflows/publish.yml`) automatically:
   - Verifies package ownership via `<package>/owners.toml` (auto-created for brand-new packages)
   - Enforces reserved names, typosquat protection (`-` vs `_`), archive size/file caps, `[package].entry` & `[bin]` validation, and release immutability
   - Builds a deterministic `package.tar` and mirrors it to an immutable GitHub Release on this repo
   - Signs `release.toml`, `sha256.txt`, `manifest.sha256`, `index.txt`, and `catalog.txt` with the registry's Ed25519 key
   - Verifies the entire signed registry with `scripts/verify_registry.py`, commits only the tiny thin-index metadata, and comments back on your issue

### Yanking a Broken or Vulnerable Release

Published release directories are immutable. To discourage new installs of a bad version without breaking existing lockfiles, open a **[Yank / Unyank Version](https://github.com/spid3r-spkg/spid3r-spkg.github.io/issues/new?template=yank.yml)** issue. GitHub Actions (`.github/workflows/yank.yml`) verifies ownership via `owners.toml`, updates `packages/<pkg>/yanked.txt`, and signs `yanked.txt.sig`.

---

## Repository & Thin-Index Architecture

```text
spid3r-spkg.github.io/
├── index.html                  # Strict-CSP gateway -> ./html/index.html (preserves legacy #pkg/... hashes)
├── html/                       # Modular multi-page developer portal (strict CSP, zero inline JS/CSS)
│   ├── index.html              # Overview & live Ed25519 registry status
│   ├── packages.html           # All Packages browser (search, category, target, license, sort)
│   ├── package.html            # Package detail (README, Install, Versions, Manifest, Live Verification)
│   ├── publish.html            # Publishing guide + interactive Preflight Validator
│   ├── docs.html               # Complete Developer & SPKM/SPKG Handbook
│   └── security.html           # Security & Trust Center (Ed25519 key, Advisories, Policy)
├── assets/
│   ├── css/registry.css        # Shared fluid design system
│   ├── js/                     # Shared core, layout, gateway, and per-page controllers
│   └── pkg-icons/              # SVG masters for the raster packages/<pkg>/icon.png tiles
├── scripts/
│   ├── publish_package.py      # Hardened publisher, deterministic tar builder, Ed25519 signer
│   ├── yank_package.py         # Owner-verified yanked.txt + .sig updater
│   ├── verify_registry.py      # Full cryptographic + portal HTML/CSP/link verifier
│   └── test_registry.py        # End-to-end automated unittest suite
├── registry.pub / registry.toml (+ .sig)
└── packages/                   # Stable thin-index wire protocol (100% compatible with spkm & spkg)
    ├── catalog.txt (+ .sig)
    ├── advisories.txt (+ .sig)
    ├── registry.pub / registry.toml (+ .sig)
    └── <package>/
        ├── index.txt (+ .sig)
        ├── icon.png           # Optional package icon (raster only, mirrored from [package].icon)
        ├── yanked.txt (+ .sig) # Optional
        ├── owners.toml
        ├── README.md
        └── <version>/
            ├── spider.toml
            ├── release.toml (+ .sig)
            ├── sha256.txt (+ .sig)
            └── manifest.sha256 (+ .sig)
```

---

## Local Verification & Testing

Run the full cryptographic, HTML CSP, link, and unit test suite locally:

```bash
python3 scripts/verify_registry.py
python3 -m unittest discover -s scripts -p "test_*.py" -v
```

To preview the portal and test `spkm` locally:

```bash
python3 -m http.server 8787
# Portal: http://127.0.0.1:8787/
# SPKM:   SPKM_REGISTRY=http://127.0.0.1:8787/packages spkm search net
```

---

## Maintainer Setup (One-Time)

1. In GitHub: **Settings → Secrets and variables → Actions → New repository secret**
   - Name: `REGISTRY_SIGN_KEY`
   - Value: your 64-hex Ed25519 private seed (matching `registry.pub`)
   - **Never commit `registry.key` or any `*.key` file** (blocked by `.gitignore` and CI).
2. Ensure **Settings → Actions → General → Workflow permissions** allows **Read and write permissions**.
3. Ensure the `publish` and `yank` labels exist in **Issues → Labels**.
