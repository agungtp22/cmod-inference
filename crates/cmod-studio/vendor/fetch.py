#!/usr/bin/env python3
"""Re-download the offline artifact libraries served by cmod-studio at /studio/vendor/.

Files come from cdn.jsdelivr.net (npm mirror). Each file is checked against the SHA-256
published by data.jsdelivr.com before it is written. Run from anywhere:

    python3 -I crates/cmod-studio/vendor/fetch.py

After changing versions or the file list, update VENDOR_FILES in src/vendor.rs to match.
"""
import base64
import hashlib
import json
import pathlib
import re
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
UA = {"User-Agent": "cmod-studio-vendor-fetch"}

THREE_VERSION = "0.170.0"
D3_VERSION = "7.9.2"
CHARTJS_VERSION = "4.6.2"

# Curated three.js addons. Relative imports are followed automatically; anything not listed
# is redirected to the CDN at runtime by the server.
THREE_ADDONS = [
    "controls/OrbitControls.js",
    "controls/TrackballControls.js",
    "controls/PointerLockControls.js",
    "loaders/GLTFLoader.js",
    "loaders/FontLoader.js",
    "geometries/TextGeometry.js",
    "postprocessing/EffectComposer.js",
    "postprocessing/RenderPass.js",
    "postprocessing/UnrealBloomPass.js",
    "postprocessing/OutputPass.js",
    "postprocessing/ShaderPass.js",
    "math/ImprovedNoise.js",
    "math/SimplexNoise.js",
    "environments/RoomEnvironment.js",
    "libs/stats.module.js",
    "libs/lil-gui.module.min.js",
]

# (package@version, source path in package, destination under vendor/)
FILES = [
    (f"three@{THREE_VERSION}", "/build/three.module.min.js", "three/three.module.min.js"),
    (f"three@{THREE_VERSION}", "/LICENSE", "three/LICENSE"),
    (f"d3@{D3_VERSION}", "/dist/d3.min.js", "d3/d3.min.js"),
    (f"d3@{D3_VERSION}", "/LICENSE", "d3/LICENSE"),
    (f"chart.js@{CHARTJS_VERSION}", "/dist/chart.umd.min.js", "chartjs/chart.umd.min.js"),
    (f"chart.js@{CHARTJS_VERSION}", "/LICENSE.md", "chartjs/LICENSE.md"),
]


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


_hashes: dict[str, dict[str, str]] = {}


def expected_hash(pkg: str, path: str) -> str:
    if pkg not in _hashes:
        meta = json.loads(get(f"https://data.jsdelivr.com/v1/packages/npm/{pkg}?structure=flat"))
        _hashes[pkg] = {f["name"]: f["hash"] for f in meta["files"]}
    h = _hashes[pkg].get(path)
    if not h:
        sys.exit(f"{pkg}{path}: not in the package listing")
    return h


def fetch(pkg: str, path: str, dest: str) -> bytes:
    data = get(f"https://cdn.jsdelivr.net/npm/{pkg}{path}")
    got = base64.b64encode(hashlib.sha256(data).digest()).decode()
    if got != expected_hash(pkg, path):
        sys.exit(f"{pkg}{path}: SHA-256 mismatch (got {got})")
    out = HERE / dest
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"{len(data):>9}  {dest}")
    return data


def main() -> None:
    for pkg, path, dest in FILES:
        fetch(pkg, path, dest)
    pkg = f"three@{THREE_VERSION}"
    todo, done = list(THREE_ADDONS), set()
    while todo:
        rel = todo.pop()
        if rel in done:
            continue
        done.add(rel)
        src = fetch(pkg, "/examples/jsm/" + rel, "three/addons/" + rel).decode("utf-8")
        base = pathlib.PurePosixPath(rel).parent
        for dep in re.findall(r"""(?:from|import)\s*['"](\.{1,2}/[^'"]+)['"]""", src):
            parts = []
            for p in (base / dep).parts:
                if p == "..":
                    parts.pop()
                elif p != ".":
                    parts.append(p)
            todo.append("/".join(parts))
    print("addons:", " ".join(sorted(done)))


if __name__ == "__main__":
    main()
