#!/usr/bin/env python3
"""Standalone verifier for spid3r-spkg.github.io.

Validates:
  1. Cryptographic thin-index integrity (registry.pub, registry.toml, catalog.txt,
     advisories.txt, index.txt, yanked.txt, release.toml, sha256.txt, manifest.sha256,
     and all detached Ed25519 .sig files).
  2. Package directory security (no forbidden web/script files or private keys).
  3. Portal HTML integrity (all html/*.html pages present, strict CSP without
     'unsafe-inline' scripts/styles, zero inline style= attributes, and zero
     broken relative href/src asset links).
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys
import tarfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
FORBIDDEN_WEB_EXTS = {".html", ".htm", ".xhtml", ".js", ".mjs", ".cjs", ".css", ".svg", ".php", ".wasm"}
MAX_ICON_BYTES = 65536
ALLOWED_ICON_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
ICON_REL_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}/icon\.(png|jpg|jpeg|webp|gif)$")
REQUIRED_HTML_PAGES = [
    "html/index.html",
    "html/packages.html",
    "html/package.html",
    "html/publish.html",
    "html/docs.html",
    "html/security.html",
]


def fail(msg: str) -> None:
    print(f"VERIFY FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def detect_raster_mime(data: bytes) -> str | None:
    if not data or len(data) > MAX_ICON_BYTES:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def tree_hash(src_dir: pathlib.Path) -> str:
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    h = hashlib.sha256()
    for f in files:
        rel = f.relative_to(src_dir).as_posix().encode("utf-8")
        h.update(rel)
        h.update(b"\x00")
        h.update(f.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def manifest_and_tree_digest(manifest_bytes: bytes, sha_hex: str) -> str:
    h = hashlib.sha256()
    h.update(b"spid3r-release-v1\x00")
    h.update(manifest_bytes)
    h.update(b"\x00")
    h.update(sha_hex.strip().encode("utf-8"))
    h.update(b"\x00")
    return h.hexdigest()


def verify_sig(pub_key: Ed25519PublicKey, data_path: pathlib.Path, required: bool = True) -> None:
    sig_path = data_path.with_name(data_path.name + ".sig")
    if not sig_path.is_file():
        if required:
            fail(f"{data_path}: missing required signature {sig_path.name}")
        return
    sig_hex = sig_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{128}", sig_hex):
        fail(f"{sig_path}: invalid 64-byte hex signature")
    try:
        pub_key.verify(bytes.fromhex(sig_hex), data_path.read_bytes())
    except Exception as exc:
        fail(f"{sig_path}: Ed25519 signature verification failed ({exc})")


def verify_tar_parity(tar_path: pathlib.Path, expected_files: dict[str, bytes]) -> None:
    seen_lower = set()
    actual_files: dict[str, bytes] = {}
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if member.type in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK):
                fail(f"{tar_path}: unsupported PAX/GNU extended header ({member.name})")
            if member.islnk() or member.issym() or ":" in member.name or "\\" in member.name or member.name.startswith("/"):
                fail(f"{tar_path}: unsafe member {member.name}")
            if not (member.isreg() or member.isdir()):
                fail(f"{tar_path}: unsupported member type for {member.name}")
            parts = pathlib.PurePosixPath(member.name).parts
            if ".." in parts or not parts:
                fail(f"{tar_path}: traversal/empty path {member.name}")
            for part in parts:
                stem = part.split(".")[0].upper()
                if stem in RESERVED or part.endswith(".") or part.endswith(" "):
                    fail(f"{tar_path}: invalid/reserved name {member.name}")
            norm = "/".join(parts)
            low = norm.lower()
            if low in seen_lower:
                fail(f"{tar_path}: case-colliding member {member.name}")
            seen_lower.add(low)
            if member.isreg():
                fobj = tf.extractfile(member)
                actual_files[norm] = fobj.read() if fobj is not None else b""
    if set(actual_files.keys()) != set(expected_files.keys()):
        extra = sorted(set(actual_files.keys()) - set(expected_files.keys()))
        missing = sorted(set(expected_files.keys()) - set(actual_files.keys()))
        fail(f"{tar_path}: archive file set mismatch (extra={extra}, missing={missing})")
    for k, exp_bytes in expected_files.items():
        if actual_files[k] != exp_bytes:
            fail(f"{tar_path}: archive content mismatch for '{k}'")


def verify_portal_html(repo_root: pathlib.Path) -> int:
    pages = [repo_root / "index.html"] + [repo_root / p for p in REQUIRED_HTML_PAGES]
    for page in pages:
        if not page.is_file():
            fail(f"Missing required portal HTML file: {page.relative_to(repo_root).as_posix()}")
        text = page.read_text(encoding="utf-8")
        m_csp = re.search(r'<meta\s+http-equiv="Content-Security-Policy"\s+content="([^"]+)"', text, re.I)
        if not m_csp:
            fail(f"{page.name}: missing Content-Security-Policy meta tag")
        csp = m_csp.group(1)
        if "unsafe-inline" in csp.lower() or "unsafe-eval" in csp.lower():
            fail(f"{page.name}: CSP must not allow unsafe-inline or unsafe-eval: {csp}")
        if "script-src 'self'" not in csp or "style-src 'self'" not in csp:
            fail(f"{page.name}: CSP must enforce script-src 'self' and style-src 'self'")
        if re.search(r'\sstyle\s*=', text, re.I):
            fail(f"{page.name}: inline style= attribute found (violates strict style-src 'self')")
        for attr_match in re.finditer(r'(?:src|href)="([^"]+)"', text):
            ref = attr_match.group(1).strip()
            if not ref or ref.startswith(("http://", "https://", "#", "mailto:", "data:")):
                continue
            ref_path = ref.split("?", 1)[0].split("#", 1)[0]
            if not ref_path:
                continue
            resolved = (page.parent / ref_path).resolve()
            if not resolved.exists():
                fail(f"{page.relative_to(repo_root).as_posix()}: broken relative reference '{ref}'")
    return len(pages)


def verify_registry(repo_root: pathlib.Path, check_html: bool = True) -> tuple[int, int]:
    pkg_root = repo_root / "packages"
    if not pkg_root.is_dir():
        fail("packages/ directory is missing")

    pub_path = repo_root / "registry.pub"
    if not pub_path.is_file():
        fail("registry.pub is missing")
    pub_hex = pub_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", pub_hex):
        fail(f"registry.pub must be 64 hex chars, got {pub_hex!r}")
    pub_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))

    pkg_pub = pkg_root / "registry.pub"
    if not pkg_pub.is_file() or pkg_pub.read_text(encoding="utf-8").strip().lower() != pub_hex.lower():
        fail("packages/registry.pub is missing or does not match root registry.pub")

    for reg_toml_path in (repo_root / "registry.toml", pkg_root / "registry.toml"):
        if not reg_toml_path.is_file():
            fail(f"{reg_toml_path} is missing")
        reg_toml_text = reg_toml_path.read_text(encoding="utf-8")
        m_pk = re.search(r'^public_key\s*=\s*"([^"]+)"', reg_toml_text, re.M)
        if not m_pk or m_pk.group(1).strip().lower() != pub_hex.lower():
            fail(f"{reg_toml_path} public_key does not match registry.pub")
        verify_sig(pub_key, reg_toml_path, required=True)

    catalog_path = pkg_root / "catalog.txt"
    if not catalog_path.is_file():
        fail("packages/catalog.txt is missing")
    verify_sig(pub_key, catalog_path, required=True)

    adv_path = pkg_root / "advisories.txt"
    if adv_path.is_file():
        verify_sig(pub_key, adv_path, required=True)

    pkg_dirs = sorted(d for d in pkg_root.iterdir() if d.is_dir() and not d.name.startswith("."))

    catalog_names = set()
    catalog_icons: dict[str, str] = {}
    for line in catalog_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            cols = line.split("\t")
            if len(cols) < 7:
                fail(f"packages/catalog.txt row has fewer than 7 columns: {line!r}")
            cname = cols[0].strip()
            catalog_names.add(cname)
            if len(cols) >= 8 and cols[7].strip():
                icon_rel = cols[7].strip()
                if not ICON_REL_RE.fullmatch(icon_rel) or not icon_rel.startswith(f"{cname}/icon."):
                    fail(f"packages/catalog.txt invalid icon column for '{cname}': {icon_rel!r}")
                icon_path = pkg_root / icon_rel
                if not icon_path.is_file():
                    fail(f"packages/catalog.txt icon file missing for '{cname}': {icon_rel}")
                icon_data = icon_path.read_bytes()
                if detect_raster_mime(icon_data) is None:
                    fail(f"packages/catalog.txt icon failed raster/size check for '{cname}': {icon_rel}")
                catalog_icons[cname] = icon_rel

    for pkg in pkg_dirs:
        for f in pkg.rglob("*"):
            if f.is_file() and f.suffix.lower() in FORBIDDEN_WEB_EXTS:
                fail(f"{f}: forbidden web/script file inside package directory")
            if f.is_file() and f.name.endswith(".key"):
                fail(f"{f}: private key file inside package directory")
        for f in pkg.iterdir():
            if f.is_file() and f.stem == "icon":
                if f.suffix.lower() not in ALLOWED_ICON_EXTS:
                    fail(f"{f}: package icon has disallowed extension")
                if detect_raster_mime(f.read_bytes()) is None:
                    fail(f"{f}: package icon failed raster magic-byte or <= {MAX_ICON_BYTES} byte check")
        idx = pkg / "index.txt"
        if not idx.is_file():
            fail(f"{pkg}: missing index.txt")
        verify_sig(pub_key, idx, required=True)
        yanked = pkg / "yanked.txt"
        if yanked.is_file():
            verify_sig(pub_key, yanked, required=True)
        versions = [v.strip() for v in idx.read_text(encoding="utf-8").splitlines() if v.strip() and not v.strip().startswith("#")]
        if not versions:
            fail(f"{pkg}/index.txt has no versions")
        if pkg.name not in catalog_names:
            fail(f"{pkg.name} missing from packages/catalog.txt")
        owners_path = pkg / "owners.toml"
        if owners_path.is_file():
            owners_txt = owners_path.read_text(encoding="utf-8-sig")
            if not re.search(r'^github_users\s*=\s*\[', owners_txt, re.M):
                fail(f"{owners_path}: missing github_users array")
        for ver in versions:
            vdir = pkg / ver
            release_toml_path = vdir / "release.toml"
            if release_toml_path.is_file():
                for req in ("spider.toml", "release.toml", "release.toml.sig", "sha256.txt", "sha256.txt.sig", "manifest.sha256", "manifest.sha256.sig"):
                    if not (vdir / req).is_file():
                        fail(f"{vdir}: missing {req}")
                verify_sig(pub_key, release_toml_path, required=True)
                rt_txt = release_toml_path.read_text(encoding="utf-8")
                m_name = re.search(r'^name\s*=\s*"([^"]+)"', rt_txt, re.M)
                m_ver = re.search(r'^version\s*=\s*"([^"]+)"', rt_txt, re.M)
                m_url = re.search(r'^tarball_url\s*=\s*"([^"]+)"', rt_txt, re.M)
                m_tsha = re.search(r'^tarball_sha256\s*=\s*"([0-9a-fA-F]{64})"', rt_txt, re.M)
                if not m_name or m_name.group(1) != pkg.name:
                    fail(f"{release_toml_path}: name mismatch")
                if not m_ver or m_ver.group(1) != ver:
                    fail(f"{release_toml_path}: version mismatch")
                if not m_url or not m_url.group(1).startswith("https://"):
                    fail(f"{release_toml_path}: tarball_url must be https://")
                if not m_tsha:
                    fail(f"{release_toml_path}: missing valid 64-hex tarball_sha256")
                expected = (vdir / "sha256.txt").read_text(encoding="utf-8").strip()
                if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                    fail(f"{vdir}: sha256.txt must be 64 hex chars")
                verify_sig(pub_key, vdir / "sha256.txt", required=True)
                manifest_bytes = (vdir / "spider.toml").read_bytes()
                msha_declared = (vdir / "manifest.sha256").read_text(encoding="utf-8").strip()
                msha_computed = manifest_and_tree_digest(manifest_bytes, expected)
                if msha_declared != msha_computed:
                    fail(f"{vdir}: manifest.sha256 mismatch ({msha_declared} != {msha_computed})")
                verify_sig(pub_key, vdir / "manifest.sha256", required=True)
            else:
                for req in ("spider.toml", "sha256.txt", "sha256.txt.sig", "manifest.sha256", "manifest.sha256.sig", "package.tar"):
                    if not (vdir / req).is_file():
                        fail(f"{vdir}: missing {req}")
                expected = (vdir / "sha256.txt").read_text(encoding="utf-8").strip()
                actual = tree_hash(vdir / "src")
                if expected != actual:
                    fail(f"{vdir}: sha256.txt mismatch ({expected} != {actual})")
                verify_sig(pub_key, vdir / "sha256.txt", required=True)
                manifest_bytes = (vdir / "spider.toml").read_bytes()
                msha_declared = (vdir / "manifest.sha256").read_text(encoding="utf-8").strip()
                msha_computed = manifest_and_tree_digest(manifest_bytes, actual)
                if msha_declared != msha_computed:
                    fail(f"{vdir}: manifest.sha256 mismatch ({msha_declared} != {msha_computed})")
                verify_sig(pub_key, vdir / "manifest.sha256", required=True)
                disk_files = {"spider.toml": manifest_bytes}
                for p in sorted((vdir / "src").rglob("*")):
                    if p.is_file():
                        disk_files[p.relative_to(vdir).as_posix()] = p.read_bytes()
                verify_tar_parity(vdir / "package.tar", disk_files)

    html_count = verify_portal_html(repo_root) if check_html else 0
    return len(pkg_dirs), html_count


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Spid3r package registry signatures and portal integrity.")
    ap.add_argument("--root", default=".", help="Repository root directory (default: .)")
    ap.add_argument("--skip-html", action="store_true", help="Skip HTML portal & CSP verification")
    args = ap.parse_args()

    pkgs, pages = verify_registry(pathlib.Path(args.root).resolve(), check_html=not args.skip_html)
    print(f"OK: verified {pkgs} package(s), all Ed25519 signatures, and {pages} strict-CSP portal page(s).")


if __name__ == "__main__":
    main()
