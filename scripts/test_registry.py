#!/usr/bin/env python3
"""Automated unit & integration tests for publish_package.py, yank_package.py, and verify_registry.py."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent


def make_synthetic_registry(base: pathlib.Path) -> str:
    priv = Ed25519PrivateKey.generate()
    seed_hex = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex()
    pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

    pkg_root = base / "packages"
    pkg_root.mkdir(parents=True, exist_ok=True)
    for target in (base / "registry.pub", pkg_root / "registry.pub"):
        target.write_text(pub_hex + "\n", encoding="utf-8")

    for target, url in (
        (base / "registry.toml", "https://example.test"),
        (pkg_root / "registry.toml", "https://example.test/packages"),
    ):
        txt = f'name = "Test Registry"\napi_version = "1"\nurl = "{url}"\npublic_key = "{pub_hex}"\n'
        target.write_text(txt, encoding="utf-8")
        target.with_name(target.name + ".sig").write_text(priv.sign(target.read_bytes()).hex() + "\n", encoding="utf-8")

    cat = pkg_root / "catalog.txt"
    cat.write_text("# Spid3r Package Registry Catalog\n# name\tlatest\tversions\tdescription\tcategories\ttargets\tlicense\n", encoding="utf-8")
    cat.with_name(cat.name + ".sig").write_text(priv.sign(cat.read_bytes()).hex() + "\n", encoding="utf-8")
    return seed_hex


def make_sample_pkg(dest: pathlib.Path, name: str = "demo_pkg", ver: str = "0.1.0", entry: str = "src/lib.mt") -> None:
    (dest / "src").mkdir(parents=True, exist_ok=True)
    (dest / "spider.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "{ver}"\nentry = "{entry}"\ndescription = "Demo"\nlicense = "MIT"\ncategories = ["utils"]\ntargets = ["windows", "linux"]\n',
        encoding="utf-8",
    )
    (dest / "src" / "lib.mt").write_text("public fn ping() -> int { return 42; }\n", encoding="utf-8")
    (dest / "README.md").write_text(f"# {name}\n\nSample package.\n", encoding="utf-8")


class RegistryWorkflowTests(unittest.TestCase):
    def _run(self, script: str, args: list[str], seed_hex: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env["REGISTRY_SIGN_KEY"] = seed_hex
        return subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / script)] + args,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_publish_verify_immutability_typosquat_and_yank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            reg = root / "reg"
            seed = make_synthetic_registry(reg)
            src = root / "src_demo"
            make_sample_pkg(src, "demo_pkg", "0.1.0")
            tar_out = root / "out" / "package.tar"

            # 1. Valid publish succeeds and passes verify_registry.py
            r1 = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/demo_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertTrue(tar_out.is_file())

            rv = self._run("verify_registry.py", ["--root", str(reg), "--skip-html"], seed)
            self.assertEqual(rv.returncode, 0, rv.stderr)

            # 2. Re-publishing the exact same version fails (immutability)
            r_dup = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/demo_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_dup.returncode, 0)
            self.assertIn("immutability", r_dup.stderr.lower())

            # 3. Unauthorized actor cannot publish a new version
            src2 = root / "src_demo_2"
            make_sample_pkg(src2, "demo_pkg", "0.2.0")
            r_unauth = self._run(
                "publish_package.py",
                [
                    "--repo", "mallory/demo_pkg",
                    "--tag", "v0.2.0",
                    "--actor", "mallory",
                    "--source-dir", str(src2),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_unauth.returncode, 0)
            self.assertIn("not an authorized owner", r_unauth.stderr.lower())

            # 4. Hyphen/underscore typosquat collision is rejected
            src_typo = root / "src_typo"
            make_sample_pkg(src_typo, "demo-pkg", "0.1.0")
            r_typo = self._run(
                "publish_package.py",
                [
                    "--repo", "bob/demo-pkg",
                    "--tag", "v0.1.0",
                    "--actor", "bob",
                    "--source-dir", str(src_typo),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_typo.returncode, 0)
            self.assertIn("collides", r_typo.stderr.lower())

            # 5. Missing entry file is rejected
            src_bad_entry = root / "src_bad_entry"
            make_sample_pkg(src_bad_entry, "other_pkg", "0.1.0", entry="src/missing.mt")
            r_ent = self._run(
                "publish_package.py",
                [
                    "--repo", "bob/other_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "bob",
                    "--source-dir", str(src_bad_entry),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_ent.returncode, 0)
            self.assertIn("entry file does not exist", r_ent.stderr.lower())

            # 6. Yank fails for non-owner, succeeds for owner, and passes signature verification
            r_yank_bad = self._run(
                "yank_package.py",
                ["--package", "demo_pkg", "--version", "0.1.0", "--actor", "mallory", "--registry-root", str(reg / "packages")],
                seed,
            )
            self.assertNotEqual(r_yank_bad.returncode, 0)

            r_yank_ok = self._run(
                "yank_package.py",
                [
                    "--package", "demo_pkg",
                    "--version", "0.1.0",
                    "--actor", "alice",
                    "--reason", "buggy release",
                    "--registry-root", str(reg / "packages"),
                ],
                seed,
            )
            self.assertEqual(r_yank_ok.returncode, 0, r_yank_ok.stderr)

            rv2 = self._run("verify_registry.py", ["--root", str(reg), "--skip-html"], seed)
            self.assertEqual(rv2.returncode, 0, rv2.stderr)

            # 7. Tampering with yanked.txt breaks verify_registry.py (fail closed)
            yfile = reg / "packages" / "demo_pkg" / "yanked.txt"
            yfile.write_text(yfile.read_text(encoding="utf-8") + "# tampered\n", encoding="utf-8")
            rv_tamper = self._run("verify_registry.py", ["--root", str(reg), "--skip-html"], seed)
            self.assertNotEqual(rv_tamper.returncode, 0)

    def test_publish_with_valid_and_invalid_icons(self) -> None:
        tiny_png = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
            b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            reg = root / "reg"
            seed = make_synthetic_registry(reg)
            tar_out = root / "out" / "package.tar"

            # 1. Valid local PNG icon publishes to packages/<pkg>/icon.png & column 8 in catalog.txt
            src_ok = root / "src_icon_ok"
            make_sample_pkg(src_ok, "icon_pkg", "0.1.0")
            (src_ok / "assets").mkdir(parents=True, exist_ok=True)
            (src_ok / "assets" / "icon.png").write_bytes(tiny_png)
            (src_ok / "spider.toml").write_text(
                (src_ok / "spider.toml").read_text(encoding="utf-8") + 'icon = "assets/icon.png"\n',
                encoding="utf-8",
            )
            r_ok = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/icon_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src_ok),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            pub_icon = reg / "packages" / "icon_pkg" / "icon.png"
            self.assertTrue(pub_icon.is_file())
            self.assertEqual(pub_icon.read_bytes(), tiny_png)
            cat_txt = (reg / "packages" / "catalog.txt").read_text(encoding="utf-8")
            self.assertIn("\ticon_pkg/icon.png", cat_txt)

            rv_ok = self._run("verify_registry.py", ["--root", str(reg), "--skip-html"], seed)
            self.assertEqual(rv_ok.returncode, 0, rv_ok.stderr)

            # 2. External URL icon is rejected
            src_url = root / "src_icon_url"
            make_sample_pkg(src_url, "bad_url_pkg", "0.1.0")
            (src_url / "spider.toml").write_text(
                (src_url / "spider.toml").read_text(encoding="utf-8") + 'icon = "https://evil.example/a.png"\n',
                encoding="utf-8",
            )
            r_url = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/bad_url_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src_url),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_url.returncode, 0)
            self.assertIn("external urls are forbidden", r_url.stderr.lower())

            # 3. SVG icon is rejected
            src_svg = root / "src_icon_svg"
            make_sample_pkg(src_svg, "bad_svg_pkg", "0.1.0")
            (src_svg / "assets").mkdir(parents=True, exist_ok=True)
            (src_svg / "assets" / "icon.svg").write_text("<svg></svg>", encoding="utf-8")
            (src_svg / "spider.toml").write_text(
                (src_svg / "spider.toml").read_text(encoding="utf-8") + 'icon = "assets/icon.svg"\n',
                encoding="utf-8",
            )
            r_svg = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/bad_svg_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src_svg),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_svg.returncode, 0)
            self.assertIn("svg is forbidden", r_svg.stderr.lower())

            # 4. Path traversal is rejected
            src_trav = root / "src_icon_trav"
            make_sample_pkg(src_trav, "bad_trav_pkg", "0.1.0")
            (src_trav / "spider.toml").write_text(
                (src_trav / "spider.toml").read_text(encoding="utf-8") + 'icon = "../outside.png"\n',
                encoding="utf-8",
            )
            r_trav = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/bad_trav_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src_trav),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_trav.returncode, 0)

            # 5. Fake PNG (bad magic bytes) & oversized PNG (> 64 KiB) are rejected
            src_fake = root / "src_icon_fake"
            make_sample_pkg(src_fake, "bad_fake_pkg", "0.1.0")
            (src_fake / "assets").mkdir(parents=True, exist_ok=True)
            (src_fake / "assets" / "icon.png").write_bytes(b"not really a png file")
            (src_fake / "spider.toml").write_text(
                (src_fake / "spider.toml").read_text(encoding="utf-8") + 'icon = "assets/icon.png"\n',
                encoding="utf-8",
            )
            r_fake = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/bad_fake_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src_fake),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_fake.returncode, 0)
            self.assertIn("magic-byte", r_fake.stderr.lower())

            (src_fake / "assets" / "icon.png").write_bytes(tiny_png + b"\x00" * 70000)
            r_big = self._run(
                "publish_package.py",
                [
                    "--repo", "alice/bad_fake_pkg",
                    "--tag", "v0.1.0",
                    "--actor", "alice",
                    "--source-dir", str(src_fake),
                    "--registry-root", str(reg / "packages"),
                    "--out-tarball", str(tar_out),
                ],
                seed,
            )
            self.assertNotEqual(r_big.returncode, 0)
            self.assertIn("65536", r_big.stderr)

            # 6. Corrupting published icon.png breaks verify_registry.py (fail closed)
            pub_icon.write_bytes(b"<script>alert(1)</script>")
            rv_bad_icon = self._run("verify_registry.py", ["--root", str(reg), "--skip-html"], seed)
            self.assertNotEqual(rv_bad_icon.returncode, 0)


if __name__ == "__main__":
    unittest.main()
