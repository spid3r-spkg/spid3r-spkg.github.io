#!/usr/bin/env python3
"""release.py — publish landlord and bhalu to this registry without getting the
order or the signing key wrong.

This script exists because of the 2026-12-05 incident: `spkg publish` silently
generated a fresh Ed25519 key and rewrote the registry trust root, leaving all
11 then-published releases unverifiable. It was caught by manual signature
verification and reverted before the push, but nothing in the tooling made the
safe path the easy path.

It enforces the release procedure in REGISTRY.md mechanically:

  1. preflight — registry.key must derive exactly the committed registry.pub,
     both package checkouts must be clean, both tags must exist;
  2. publish landlord from a detached worktree of its tag (never from main —
     main may contain unreleased commits);
  3. verify every release signature;
  4. publish bhalu from its tag worktree;
  5. verify every release signature again;
  6. assert the trust root files are byte-identical to HEAD (allowing for the
     publish tool's line-ending normalisation, which is reverted);
  7. commit the registry.

Nothing is pushed unless --push is passed. Use --dry-run to print the plan.

    python tools/release.py \
        --landlord ../Spid3r Packages/landlord \
        --bhalu ../Spid3r Packages/bhalu \
        --landlord-tag v0.6.0 --bhalu-tag v0.4.0

Third-party dependency: cryptography (already required by verify_signatures.py).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ROOT / "packages"
VERIFIER = ROOT / "tools" / "verify_signatures.py"
KEY_FILE = ROOT / "registry.key"
TRUST_FILES = ("packages/registry.pub", "packages/registry.toml",
               "packages/registry.toml.sig")


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
        capture: bool = False) -> subprocess.CompletedProcess:
    """Run a command, echo it, and abort on failure."""
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None,
                          env=env, text=True, capture_output=capture)
    if capture:
        if proc.stdout:
            print(proc.stdout.rstrip())
    if proc.returncode != 0:
        if not capture and proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr)
        raise SystemExit(f"command failed ({proc.returncode}): {cmd[0]}")
    return proc


def git(repo: Path, *args: str, capture: bool = True) -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo), text=True,
                          capture_output=capture)
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed in {repo}: "
                         f"{(proc.stderr or proc.stdout).strip()}")
    return proc.stdout.strip() if capture else ""


def signing_key() -> str:
    """Read registry.key and prove it matches the committed public key."""
    if not KEY_FILE.exists():
        raise SystemExit(f"missing {KEY_FILE} — the registry's private key "
                         "must be present and gitignored")
    seed_text = KEY_FILE.read_text().strip()
    try:
        seed = bytes.fromhex(seed_text)
        private = Ed25519PrivateKey.from_private_bytes(seed)
    except Exception as exc:
        raise SystemExit(f"{KEY_FILE} is not a 32-byte Ed25519 seed: {exc}")
    derived = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    committed = (PACKAGES / "registry.pub").read_text().strip()
    descriptor = ""
    for line in (PACKAGES / "registry.toml").read_text().splitlines():
        if line.strip().startswith("public_key"):
            descriptor = line.split("=", 1)[1].strip().strip('"')
    if derived != committed or descriptor != committed:
        raise SystemExit(
            f"signing key mismatch: registry.key derives {derived}, "
            f"registry.pub has {committed}, registry.toml has {descriptor}")
    print(f"  key ok: {derived}")
    return seed_text


def check_versions(repo: Path, tag: str, const_file: str, const_name: str) -> str:
    """The manifest, the code's own version constant and the tag must agree.

    `landlord 0.5.0` sat on the published version for eight commits because
    LL_VERSION was never bumped; a release built from that tree would have
    shipped different code under a number the registry already holds.
    """
    import re

    # Read the tag, not the working tree: that is what gets published.
    toml = git(repo, "show", f"{tag}:spider.toml")
    m = re.search(r'^\s*version\s*=\s*"([^"]+)"', toml, re.MULTILINE)
    if not m:
        raise SystemExit(f"{repo.name}: no version in spider.toml at {tag}")
    declared = m.group(1)

    const = git(repo, "show", f"{tag}:src/{const_file}")
    c = re.search(rf'public const {const_name}: string = "([^"]+)"', const)
    if not c:
        raise SystemExit(f"{repo.name}: no {const_name} in src/{const_file} at {tag}")
    code = c.group(1)

    if declared != code:
        raise SystemExit(
            f"{repo.name}: spider.toml says {declared} but {const_name} says "
            f"{code} — `{repo.name} version` would print the wrong number")
    if tag != f"v{declared}":
        raise SystemExit(
            f"{repo.name}: tag {tag} does not match the declared version "
            f"{declared} (expected v{declared})")
    print(f"  {repo.name}: {declared} (manifest, {const_name}, tag agree)")
    return declared


def preflight(landlord: Path, bhalu: Path, ltag: str, btag: str,
              strict_clean: bool = True) -> None:
    if git(ROOT, "status", "--porcelain"):
        if strict_clean:
            raise SystemExit("registry working tree is not clean — commit or "
                             "stash its changes before releasing")
        print("  note: registry tree is dirty (dry run only)")
    for repo, tag in ((landlord, ltag), (bhalu, btag)):
        if git(repo, "status", "--porcelain"):
            raise SystemExit(f"{repo} is not clean")
        if not git(repo, "rev-parse", "-q", "--verify", f"refs/tags/{tag}"):
            raise SystemExit(f"tag {tag} does not exist in {repo}")
        print(f"  {repo.name}: {tag} -> {git(repo, 'rev-parse', '--short', tag)}")

    check_versions(landlord, ltag, "core.mt", "LL_VERSION")
    check_versions(bhalu, btag, "utils.mt", "ML_VERSION")


def verify() -> None:
    run([sys.executable, str(VERIFIER)], cwd=ROOT)
    # The verifier prints its own summary and exits non-zero on failure.


def publish(repo: Path, tag: str, sign_key: str, version: str) -> None:
    """Publish one package from a temporary tag worktree."""
    name = repo.name
    # Versions are immutable. Re-running a release for a version the registry
    # already holds would rewrite its bytes (tar timestamps alone differ), so
    # refuse instead of silently replacing a signed artefact.
    if (PACKAGES / name / version).is_dir():
        raise SystemExit(
            f"{name} {version} is already published — bump the version and tag "
            "again rather than overwriting a signed release")
    tmp = Path(tempfile.mkdtemp(prefix=f"spkg-{name}-"))
    shutil.rmtree(tmp)  # git worktree add needs a non-existent path
    env = dict(os.environ, SPID3R_SIGN_KEY=sign_key)
    try:
        run(["git", "worktree", "add", "--detach", str(tmp), tag], cwd=repo)
        run(["spkg", "publish", "--to-dir", str(PACKAGES)], cwd=tmp, env=env)
    finally:
        if tmp.exists():
            run(["git", "worktree", "remove", str(tmp), "--force"], cwd=repo)


def normalise_trust_files() -> None:
    """spkg publish rewrites CRLF files as LF. Key bytes never change; keep
    the committed bytes so the diff stays empty."""
    for rel in TRUST_FILES:
        current = (ROOT / rel).read_bytes()
        committed = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT,
                                   capture_output=True).stdout
        if current != committed:
            print(f"  restoring committed bytes of {rel} "
                  "(line-ending normalisation only)")
            (ROOT / rel).write_bytes(committed)


def assert_trust_root_unchanged() -> None:
    diff = git(ROOT, "diff", "--name-only", "--", *TRUST_FILES)
    if diff:
        raise SystemExit(
            "trust root changed after publish:\n" + diff +
            "\nDo not commit. The signing key did not match registry.pub.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--landlord", type=Path, required=True)
    ap.add_argument("--bhalu", type=Path, required=True)
    ap.add_argument("--landlord-tag", default="v0.6.0")
    ap.add_argument("--bhalu-tag", default="v0.4.0")
    ap.add_argument("--only", choices=("both", "landlord", "bhalu"),
                    default="both",
                    help="publish a single package (the other must already be "
                         "live at its tag)")
    ap.add_argument("--push", action="store_true",
                    help="push the registry commit (default: commit only)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    landlord = args.landlord.resolve()
    bhalu = args.bhalu.resolve()
    for repo in (landlord, bhalu):
        if not (repo / "spider.toml").exists():
            raise SystemExit(f"not a package checkout: {repo}")

    print("== preflight ==")
    key = signing_key()
    preflight(landlord, bhalu, args.landlord_tag, args.bhalu_tag,
              strict_clean=not args.dry_run)
    if args.dry_run:
        print("dry run: no publish, commit or push performed")
        return 0

    done = []
    if args.only in ("both", "landlord"):
        print("== publish landlord (dependency first) ==")
        publish(landlord, args.landlord_tag, key, args.landlord_tag.lstrip("v"))
        verify()
        done.append(f"landlord {args.landlord_tag}")
    if args.only in ("both", "bhalu"):
        print("== publish bhalu ==")
        publish(bhalu, args.bhalu_tag, key, args.bhalu_tag.lstrip("v"))
        verify()
        done.append(f"bhalu {args.bhalu_tag}")

    print("== trust root invariant ==")
    normalise_trust_files()
    assert_trust_root_unchanged()

    changed = git(ROOT, "status", "--porcelain")
    if not changed:
        print("nothing to commit — are these versions already published?")
        return 1
    print("== commit ==")
    run(["git", "add", "-A"], cwd=ROOT)
    run(["git", "commit", "-m", "release: " + " and ".join(done)], cwd=ROOT)
    if args.push:
        run(["git", "push", "origin", "main"], cwd=ROOT)
    else:
        print("commit created; push manually when ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
