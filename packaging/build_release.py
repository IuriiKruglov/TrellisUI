# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the release files of Trellis UI into dist/:
#   trellis_ui-<version>.zip   the add-on, an extension for Blender 5.2 and later
#   SHA256SUMS.txt             its checksum, in `sha256sum` format
#
# Usage (from anywhere, Python 3.11+, nothing to install):
#   python packaging/build_release.py                 build and check
#   python packaging/build_release.py --expect 1.4.0  also check that this is the version built
#   python packaging/build_release.py --blender "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe"
#                                                     also let Blender validate the zip
#
# The zip is reproducible: the same files give the same bytes on any machine whose Python has
# the same zlib (its entries carry a fixed date, 1980-01-01), so anyone can check the published
# checksum by building again.
#
# Authors: Iurii Kruglov & Claude (Anthropic)

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ADDON = "trellis_ui"
ROOT = Path(__file__).resolve().parent.parent
SOURCE, README, DIST = ROOT / ADDON, ROOT / "README.md", ROOT / "dist"
NEEDED = {"__init__.py", "blender_manifest.toml", "engine.py", "worker.py", "prompt.py", "outline.py", "trellis2.py",
          "skin.py", "smooth.py", "mesh.py", "cube2mesh.py", "requirements.txt", "licenses/TRELLIS.txt",
          "licenses/TRELLIS.2.txt", "licenses/CLIP.txt"}


def fail(message):
    sys.exit(f"build_release: ERROR: {message}")


def main():
    parser = argparse.ArgumentParser(description="Build the release files into dist/.")
    parser.add_argument("--expect", metavar="X.Y.Z", help="fail unless this is the version built (the tag without 'v')")
    parser.add_argument("--blender", metavar="PATH", help="a Blender executable to validate the zip with")
    options = parser.parse_args()

    files = {}
    for path in sorted(SOURCE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(SOURCE).as_posix()] = path.read_bytes().replace(b"\r\n", b"\n")    # git on Windows

    # --- checks
    if missing := NEEDED - set(files):
        fail(f"missing: {', '.join(sorted(missing))}")
    for name, data in files.items():
        text = data.decode("utf-8")
        if name.endswith(".py"):
            compile(text, name, "exec")
        if name.endswith((".py", ".toml")) and re.search(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}", text):
            fail(f"an e-mail address is in {name}")
    manifest = tomllib.loads(files["blender_manifest.toml"].decode("utf-8"))
    version = manifest["version"]
    if manifest["id"] != ADDON or manifest["license"] != ["SPDX:GPL-3.0-or-later"]:
        fail("id or license in the manifest is wrong")
    if options.expect and options.expect.lstrip("v") != version:
        fail(f"expected version {options.expect}, the manifest says {version}")
    if README.is_file():
        found = re.search(r"\*\*Version:\*\*\s*([0-9.]+)", README.read_text(encoding="utf-8"))
        if found and found.group(1) != version:
            fail(f"README.md says version {found.group(1)}, the manifest says {version}")

    # --- build
    DIST.mkdir(exist_ok=True)
    target = DIST / f"{ADDON}-{version}.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type, entry.create_system, entry.external_attr = zipfile.ZIP_DEFLATED, 3, 0o100644 << 16
            archive.writestr(entry, data, compresslevel=9)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() or any(archive.read(name) != data for name, data in files.items()):
            fail("the zip doesn't read back as written")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    (DIST / "SHA256SUMS.txt").write_text(f"{digest}  {target.name}\n", newline="\n")

    if options.blender:
        result = subprocess.run([options.blender, "--factory-startup", "--command", "extension", "validate", str(target)],
                                capture_output=True, text=True)
        print((result.stdout + result.stderr).strip())
        if result.returncode:
            fail("Blender did not accept the zip")
    print(f"Trellis UI {version}: dist/{target.name}, {target.stat().st_size} bytes, sha256 {digest}")


if __name__ == "__main__":
    main()
