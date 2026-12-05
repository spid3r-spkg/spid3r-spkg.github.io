#!/usr/bin/env python3
"""verify_signatures.py — release-integrity tripwire for the Spid3r package registry.

Answers one question: does every published release in packages/ still verify
against the registry's committed trust root (packages/registry.pub)?

For each packages/<name>/<version>/ release directory it checks:
  - sha256.txt.sig   against sha256.txt
  - manifest.sha256.sig against manifest.sha256
and additionally verifies catalog.txt.sig (packages root) and every
packages/<name>/index.txt.sig where those files exist. The key in
packages/registry.pub is cross-checked against registry.toml's public_key
field and the script fails loudly if the two ever disagree.

Run from the repository root (or anywhere — it locates itself):

    python tools/verify_signatures.py

Exit status: 0 if every check passes, 1 if anything is BAD or the trust
root is internally inconsistent.

Background: on 2026-12-05 `spkg publish` generated a fresh Ed25519 key and
silently rewrote registry.pub / registry.toml, leaving 11 published releases
unverifiable. A signature that no longer verifies under the committed key is
almost always a rotated trust root (the incident signature), so such failures
are reported distinctly as `BAD (wrong key)`.

Only third-party dependency: `cryptography`.
"""

from __future__ import annotations

import pathlib
import re
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

ROOT = pathlib.Path(__file__).resolve().parent.parent
PACKAGES = ROOT / "packages"

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
HEX64_RE = re.compile(r"^[0-9a-fA-F]{128}$")


def fail(msg: str) -> None:
    print(f"VERIFY FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def load_trust_root() -> bytes:
    """Load packages/registry.pub and cross-check it against registry.toml."""
    pub_file = PACKAGES / "registry.pub"
    toml_file = PACKAGES / "registry.toml"
    if not pub_file.is_file() or not toml_file.is_file():
        fail(f"trust root missing: {pub_file} / {toml_file}")

    pub_hex = pub_file.read_text(encoding="utf-8").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", pub_hex):
        fail(f"{pub_file} is not 64 hex chars: {pub_hex!r}")

    toml_text = toml_file.read_text(encoding="utf-8")
    m = re.search(r'^\s*public_key\s*=\s*"([0-9a-fA-F]{64})"', toml_text, re.MULTILINE)
    if not m:
        fail(f"no public_key found in {toml_file}")
    toml_key = m.group(1).lower()
    if toml_key != pub_hex:
        fail(
            "trust root mismatch: registry.pub and registry.toml disagree\n"
            f"  registry.pub:  {pub_hex}\n"
            f"  registry.toml: {toml_key}"
        )
    return bytes.fromhex(pub_hex)


def verify_file(pub: Ed25519PublicKey, msg_path: pathlib.Path, sig_path: pathlib.Path) -> str:
    """Verify a detached signature. Returns 'ok', 'wrong key' or 'malformed'."""
    try:
        sig_hex = sig_path.read_text(encoding="utf-8").strip()
        if not HEX64_RE.fullmatch(sig_hex):
            return "malformed"
        sig = bytes.fromhex(sig_hex)
        msg = msg_path.read_bytes()
        pub.verify(sig, msg)
        return "ok"
    except InvalidSignature:
        return "wrong key"
    except (OSError, ValueError):
        return "malformed"


def main() -> int:
    pub_bytes = load_trust_root()
    pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
    print(f"trust root: {pub_bytes.hex()}  (registry.pub == registry.toml)")

    verified = failing = skipped = 0

    def report(label: str, result: str) -> None:
        nonlocal verified, failing
        if result == "ok":
            verified += 1
            print(f"  {label}: ok")
        else:
            failing += 1
            if result == "wrong key":
                print(f"  {label}: BAD (wrong key)")
            else:
                print(f"  {label}: BAD (malformed signature)")

    # Registry-level listings
    catalog = PACKAGES / "catalog.txt"
    if catalog.is_file() and (PACKAGES / "catalog.txt.sig").is_file():
        report("packages/catalog.txt", verify_file(pub, catalog, PACKAGES / "catalog.txt.sig"))
    elif catalog.is_file() or (PACKAGES / "catalog.txt.sig").is_file():
        skipped += 1
        print("  packages/catalog.txt: missing files")

    # Per-package releases
    for pkg_dir in sorted(p for p in PACKAGES.iterdir() if p.is_dir()):
        # Package-level listing
        index = pkg_dir / "index.txt"
        if index.is_file() and (pkg_dir / "index.txt.sig").is_file():
            report(f"{pkg_dir.name}/index.txt", verify_file(pub, index, pkg_dir / "index.txt.sig"))
        elif index.is_file() or (pkg_dir / "index.txt.sig").is_file():
            skipped += 1
            print(f"  {pkg_dir.name}/index.txt: missing files")

        for rel_dir in sorted(d for d in pkg_dir.iterdir() if d.is_dir() and VERSION_RE.match(d.name)):
            label = f"{pkg_dir.name}/{rel_dir.name}"
            sha = rel_dir / "sha256.txt"
            sha_sig = rel_dir / "sha256.txt.sig"
            man = rel_dir / "manifest.sha256"
            man_sig = rel_dir / "manifest.sha256.sig"
            if not (sha.is_file() and sha_sig.is_file() and man.is_file() and man_sig.is_file()):
                skipped += 1
                print(f"  {label}: missing files")
                continue
            r1 = verify_file(pub, sha, sha_sig)
            r2 = verify_file(pub, man, man_sig)
            if r1 == "ok" and r2 == "ok":
                verified += 1
                print(f"  {label}: ok")
            else:
                for r in (r1, r2):
                    if r != "ok":
                        report(label, r)

    print(f"\n{verified} verified, {failing} failing, {skipped} skipped")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
