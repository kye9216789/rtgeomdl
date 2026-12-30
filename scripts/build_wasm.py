#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "crates/rtgeomdl-wasm"
MANIFEST = CRATE / "Cargo.toml"
TARGET = "wasm32-unknown-unknown"


def build(binary, target_dir):
    manifest = ["--manifest-path", str(MANIFEST)]
    if target_dir is None:
        metadata = subprocess.check_output(
            ["cargo", "metadata", *manifest, "--format-version", "1", "--no-deps"]
        )
        target_dir = Path(json.loads(metadata)["target_directory"])
    subprocess.run(
        [
            "cargo",
            "build",
            *manifest,
            "--target",
            TARGET,
            "--release",
            "--target-dir",
            target_dir,
        ],
        check=True,
    )
    packages = tomllib.loads((CRATE / "Cargo.lock").read_text())["package"]
    versions = {p["version"] for p in packages if p["name"] == "wasm-bindgen"}
    cli = subprocess.check_output([binary, "--version"], text=True).strip()
    if len(versions) != 1 or cli.split()[:2] != ["wasm-bindgen", *versions]:
        raise SystemExit(f"Found {cli}, expected wasm-bindgen {sorted(versions)}")
    return target_dir / TARGET / "release/rtgeomdl_wasm.wasm"


def stage_package(stage, binary, wasm, version):
    stage.mkdir(parents=True, exist_ok=True)
    paths = []
    for folder, target in (("web", "web"), ("node", "nodejs")):
        output = stage / folder
        subprocess.run(
            [binary, wasm, "--target", target, "--out-dir", output], check=True
        )
        for suffix in (".js", ".d.ts", "_bg.wasm", "_bg.wasm.d.ts"):
            paths.append(output / f"rtgeomdl_wasm{suffix}")
    node = "./node/rtgeomdl_wasm.js"
    web = "./web/rtgeomdl_wasm.js"
    package = {
        "name": "rtgeomdl-wasm",
        "version": version,
        "license": "MIT",
        "type": "module",
        "main": node,
        "types": "./web/rtgeomdl_wasm.d.ts",
        "exports": {
            ".": {
                "browser": web,
                "node": node,
                "require": node,
                "import": web,
                "default": web,
            },
            "./web": web,
            "./node": node,
        },
        "files": ["web", "node", "README.md", "LICENSE"],
    }
    for path, data in (
        (stage / "package.json", package),
        (stage / "node/package.json", {"type": "commonjs"}),
    ):
        path.write_text(json.dumps(data, indent=2) + "\n")
        paths.append(path)
    for source in (ROOT / "LICENSE", CRATE / "README.md"):
        paths.append(Path(shutil.copyfile(source, stage / source.name)))
    return paths


def archive(stage, paths, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output, gzip.GzipFile(
        filename="", fileobj=output, mode="wb", mtime=0
    ) as stream:
        with tarfile.open(fileobj=stream, mode="w") as bundle:
            for path in sorted(paths):
                info = tarfile.TarInfo(path.relative_to(stage).as_posix())
                info.size = path.stat().st_size
                with path.open("rb") as source:
                    bundle.addfile(info, source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wasm-bindgen-bin", default="wasm-bindgen")
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--stage-dir", type=Path, default=ROOT / "target/wasm-pkg")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    version = tomllib.loads(MANIFEST.read_text())["package"]["version"]
    wasm = build(args.wasm_bindgen_bin, args.target_dir)
    paths = stage_package(args.stage_dir, args.wasm_bindgen_bin, wasm, version)
    destination = args.out_dir / f"rtgeomdl-wasm-v{version}.tar.gz"
    archive(args.stage_dir, paths, destination)
    print(destination)


if __name__ == "__main__":
    main()
