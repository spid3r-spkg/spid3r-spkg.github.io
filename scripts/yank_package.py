#!/usr/bin/env python3
"""Owner-verified version yank / unyank utility for spid3r-spkg.github.io.

Updates packages/<package>/yanked.txt and signs yanked.txt.sig with the
registry's Ed25519 private key (REGISTRY_SIGN_KEY). Never mutates or deletes
published release directories (immutability preserved).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from publish_package import (  # noqa: E402
    ACTOR_RE,
    PKG_NAME_RE,
    SEMVER_RE,
    fail,
    load_signing_key,
    semver_key,
    sign_file,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Yank or unyank a published Spid3r package version.")
    ap.add_argument("--package", required=True, help="Package name")
    ap.add_argument("--version", required=True, help="Published semver version to yank/unyank")
    ap.add_argument("--actor", required=True, help="GitHub username requesting the yank")
    ap.add_argument("--reason", default="", help="Optional yank reason (recorded in comment header)")
    ap.add_argument("--unyank", action="store_true", help="Remove version from yanked.txt")
    ap.add_argument("--allow-maintainer", action="store_true", help="Allow maintainer override of owners.toml")
    ap.add_argument("--registry-root", default="packages", help="Registry index root (default: packages)")
    args = ap.parse_args()

    pkg_name = args.package.strip()
    ver = args.version.strip().lstrip("v")
    actor = args.actor.strip()

    if not PKG_NAME_RE.fullmatch(pkg_name):
        fail(f"Invalid package name: '{pkg_name}'.")
    if not SEMVER_RE.fullmatch(ver):
        fail(f"Invalid semver version: '{ver}'.")
    if not ACTOR_RE.fullmatch(actor):
        fail(f"Invalid GitHub username: '{actor}'.")

    root = pathlib.Path(args.registry_root).resolve()
    pkg_dir = root / pkg_name
    if not pkg_dir.is_dir():
        fail(f"Package '{pkg_name}' does not exist in {root}.")

    idx_path = pkg_dir / "index.txt"
    if not idx_path.is_file():
        fail(f"{idx_path} is missing.")
    published = [
        v.strip()
        for v in idx_path.read_text(encoding="utf-8").splitlines()
        if v.strip() and not v.strip().startswith("#")
    ]
    if ver not in published:
        fail(f"Version '{ver}' is not published for '{pkg_name}' (published: {', '.join(published)}).")

    owners_path = pkg_dir / "owners.toml"
    if not owners_path.is_file():
        if not args.allow_maintainer:
            fail(f"{owners_path} is missing — only a maintainer can yank without owners.toml.")
    else:
        data = tomllib.loads(owners_path.read_text(encoding="utf-8-sig"))
        owners = [str(u).strip().lower() for u in data.get("github_users", []) if str(u).strip()]
        if actor.lower() not in owners and not args.allow_maintainer:
            fail(f"GitHub user '@{actor}' is not an authorized owner of '{pkg_name}'.")

    sign_key_hex = os.environ.get("REGISTRY_SIGN_KEY") or os.environ.get("SPID3R_SIGN_KEY") or ""
    if not sign_key_hex:
        fail("REGISTRY_SIGN_KEY environment variable is required.")
    priv = load_signing_key(root, sign_key_hex)

    yanked_path = pkg_dir / "yanked.txt"
    yanked: set[str] = set()
    if yanked_path.is_file():
        for line in yanked_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                yanked.add(s)

    if args.unyank:
        yanked.discard(ver)
        action = "unyanked"
    else:
        yanked.add(ver)
        action = "yanked"

    lines = [f"# Yanked versions for {pkg_name}"]
    if args.reason.strip():
        clean_reason = args.reason.replace("\r", " ").replace("\n", " ").strip()
        lines.append(f"# last update by @{actor}: {clean_reason}")
    for v in sorted(yanked, key=semver_key):
        lines.append(v)
    yanked_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sign_file(priv, yanked_path)
    print(f"OK: {action} {pkg_name}@{ver} and signed {yanked_path.name}.sig")


if __name__ == "__main__":
    main()
