# Spid3r Package Registry — Release Runbook

This repository is the Spid3r package registry (hosted at
https://spid3r-spkg.github.io). Releases live under `packages/`; everything
there is signed with the registry's Ed25519 trust root. This document is the
runbook for publishing a release, and a record of the 2026-12-05 key-rotation
incident that made this runbook necessary.

## Layout

```
packages/
  registry.toml            registry descriptor; public_key = "<64 hex chars>" (the trust root)
  registry.pub             the same Ed25519 public key as a standalone file
  registry.toml.sig        detached signature over registry.toml
  catalog.txt(.sig)        signed catalog of all packages (name/versions/description/...)
  <name>/
    index.txt(.sig)        signed per-package version listing
    owners.toml, README.md, icon.png
    <version>/             one directory per release:
      sha256.txt(.sig)     checksum list, signed
      manifest.sha256(.sig) manifest checksums, signed
      release.toml(.sig)   release metadata (old format)
      package.tar, src/    payload (new format releases)
```

The trust root is `packages/registry.pub`, cross-checked against
`packages/registry.toml`'s `public_key`. Both must always equal
`b3e682e6e8620909a3afd86548e32e453ea07436e61b088de70931b915ed65a5`.
Signature files are 128 hex chars (64 raw Ed25519 bytes); message files are
raw bytes.

## Release procedure

1. **Set the signing key.** Export `SPID3R_SIGN_KEY` as the 32-byte Ed25519
   seed, 64 hex chars, matching `packages/registry.pub`. If it is unset,
   `spkg publish` will silently generate a **new** key and rotate the trust
   root — this is exactly how the 2026-12-05 incident happened. Never publish
   without it set.
2. **Publish in dependency order: landlord first, then bhalu** (bhalu depends
   on landlord):
   ```
   spkg publish --to-dir <this repo>/packages
   ```
3. **Verify everything.** Run
   ```
   python tools/verify_signatures.py
   ```
   and require **all** releases — including the new ones — to verify:
   `N verified, 0 failing`. CI (`.github/workflows/verify-signatures.yml`)
   runs the same check on every push and PR.
4. **Confirm the trust root did not move.** `git diff` must show
   `packages/registry.pub` and `packages/registry.toml` **UNCHANGED**. If
   either changed, stop: the new release was signed under a different key.
   Do not push; investigate.
5. **Commit** and push.

## Automated release (recommended)

`tools/release.py` performs steps 1–4 above mechanically, in the right order:

```bash
python tools/release.py \
    --landlord "<path>/landlord" --bhalu "<path>/bhalu" \
    --landlord-tag v0.6.0 --bhalu-tag v0.4.0 \
    --dry-run                 # preflight only: key, clean trees, tags exist
python tools/release.py ...   # publish + verify + commit (no push)
python tools/release.py ... --push
```

It refuses to start unless `registry.key` derives exactly the committed
`registry.pub` (cross-checked against `registry.toml`) and both checkouts are
clean with the requested tags present. It publishes each package from a
detached worktree of its **tag**, never from main, verifies all signatures
after each publish, restores the line-ending-only rewrites of the trust-root
files, and aborts before committing if any trust-root byte changed. Nothing is
pushed unless `--push` is given.

## The 2026-12-05 incident

During a release on 2026-12-05, `spkg publish` was run without
`SPID3R_SIGN_KEY` set. The tool generated a fresh Ed25519 key and rewrote
`registry.pub` and `registry.toml`'s `public_key` without any warning that
the trust root had changed. This silently invalidated all 11 previously
published releases (bhalu 0.1.0–0.3.0, connectivity 0.1.0, ffmpeg 0.1.0,
landlord 0.4.0/0.4.2, netstack 0.1.0, nettools 0.1.0–0.1.2) — every one of
them verifies only under the original key `b3e682e6…`, none under the new
one. The rotation was caught by manually verifying signatures against the
original key, and the working tree was reverted before anything was pushed.

This runbook and the `verify-signatures` CI job exist so this cannot happen
again unnoticed: any commit in which `registry.pub` no longer matches the
signatures of published releases fails CI.

## Current known state (2026-12-05)

The private key for the trust root `b3e682e6…` was briefly believed lost — the
repo only carried the public half, and until it was recovered, no new release
could be published without either recovering it or making an explicit decision
to rotate and re-sign all 11 existing releases.

**Resolved the same day.** A root-level `registry.key` (gitignored, never
committed) was found on the authoring machine, and its contents derive exactly
the public key `b3e682e6…` (verified with `cryptography` on 2026-12-05).
Publishing with `SPID3R_SIGN_KEY` set from it then produced `landlord 0.5.0`
and `bhalu 0.3.1` whose signatures verify alongside all 11 pre-existing
releases — 20 verified, 0 failing — with `registry.pub` and `registry.toml`
byte-identical to their committed state.

Two operational notes from that publish:

- `spkg publish` normalises `registry.pub` and `registry.toml.sig` from CRLF
  to LF even when the key is unchanged. The key bytes are identical, so the
  runbook's requirement is on the *key*, not the file's line endings; those
  two files are restored from HEAD after a publish to keep the diff clean.
- `registry.key` must never be committed (`.gitignore` has `*.key`, and the
  CI workflow rejects a committed `*.key`), but it is also the only copy of
  the trust root. Back it up somewhere safe and offline; losing it again
  would force the rotate-and-re-sign decision this incident avoided.
