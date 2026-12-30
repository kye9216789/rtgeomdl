"""Check the Cargo packages and every distribution before publication."""

import argparse
import json
import re
import subprocess
import tarfile
import zipfile
from email.parser import BytesHeaderParser
from html.parser import HTMLParser
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def release_version(packages, tag):
    versions = {p["name"]: p["version"] for p in packages}
    version = versions.get("rtgeomdl-core")
    if (not version or versions.get("rtgeomdl-basis") != version
            or versions.get("rtgeomdl-py") != version or (tag is not None and tag != f"v{version}")):
        raise ValueError(f"Inconsistent release versions: {tag=}, {versions=}")
    return version


def check_wasm_manifest(manifest, version):
    package = tomllib.loads(manifest.read_text(encoding="utf-8"))["package"]
    if (package.get("name") != "rtgeomdl-wasm" or package.get("version") != version
            or package.get("publish") is not False):
        raise ValueError(f"Expected private rtgeomdl-wasm {version} with publish = false")


def check_wasm_bundle(directory, version):
    path = directory / f"rtgeomdl-wasm-v{version}.tar.gz"
    if list(directory.iterdir()) != [path]:
        raise ValueError(f"Expected only {path}")
    expected = {"package.json", "node/package.json", "LICENSE", "README.md"}
    expected.update(f"{target}/rtgeomdl_wasm{suffix}" for target in ("node", "web")
                    for suffix in (".js", ".d.ts", "_bg.wasm", "_bg.wasm.d.ts"))
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if (len(members) != len(expected) or set(archive.getnames()) != expected
                or any(not m.isfile() or not m.size for m in members)):
            raise ValueError(f"Invalid WASM bundle contents in {path}")
        package = json.load(archive.extractfile("package.json"))
        if package.get("name") != "rtgeomdl-wasm" or package.get("version") != version:
            raise ValueError(f"Invalid WASM package.json in {path}")
    print(f"Verified {path}")


def reject_wasm(names):
    for name in names:
        normalized = name.lower().replace("_", "-")
        if "rtgeomdl-wasm" in normalized or normalized.endswith(".wasm"):
            raise ValueError(f"WASM file in Python distribution: {name}")


def require_https(url):
    if not url or not url.startswith("https://"):
        raise ValueError(f"README.md links must use HTTPS: {url!r}")


class ReadmeLinks(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src"):
                require_https(value)
            elif key == "srcset":
                for candidate in (value or "").split(","):
                    require_https(candidate.strip().partition(" ")[0])


def check_release_documents(root, version):
    readme = root / "README.md"
    if not readme.is_file():
        raise ValueError("Missing release document: README.md")
    links = r"(?:\]\(|^\s*\[[^\]\n]+\]:)\s*<?([^\s)>]*)"
    content = readme.read_text(encoding="utf-8")
    parser = ReadmeLinks()
    parser.feed(content)
    parser.close()
    for url in re.findall(links, content, re.MULTILINE):
        require_https(url)

    patterns = {
        "CITATION.cff": r"""^version:[ \t]*["']?([^"'\s]+)["']?[ \t]*$""",
        "CHANGELOG.md": r"^## \[([0-9][^\]\n]*)\]",
        "docs/llms.txt": r"\A# rtgeomdl (\S+)[ \t]*$",
    }
    for filename, pattern in patterns.items():
        path = root / filename
        if not path.is_file():
            raise ValueError(f"Missing release document: {filename}")
        match = re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
        if not match or match[1] != version:
            raise ValueError(f"{filename}: expected release version {version}")


# Match the six native targets built by release.yml. Deployment versions vary on macOS.
TARGETS = {
    "manylinux_2_28_x86_64", "manylinux_2_28_aarch64",
    "musllinux_1_2_x86_64", "musllinux_1_2_aarch64",
    "macosx_arm64", "macosx_x86_64",
}


def release_target(platforms):
    targets = set()
    for platform in platforms:
        mac = re.fullmatch(r"macosx_[0-9]+_[0-9]+_(arm64|x86_64)", platform)
        if mac:
            targets.add(f"macosx_{mac[1]}")
            continue
        linux = re.fullmatch(r"(manylinux|musllinux)_[0-9]+_[0-9]+_(x86_64|aarch64)", platform)
        legacy = re.fullmatch(r"manylinux(?:1|2010|2014)_(x86_64|aarch64)", platform)
        if linux:
            baseline = "manylinux_2_28" if linux[1] == "manylinux" else "musllinux_1_2"
            targets.add(f"{baseline}_{linux[2]}")
        elif legacy:
            targets.add(f"manylinux_2_28_{legacy[1]}")
        else:
            raise ValueError(f"Unexpected platform: {platform}")
    if len(targets) != 1:
        raise ValueError(f"Mixed wheel targets: {platforms}")
    target = targets.pop()
    if not target.startswith("macosx_") and target not in platforms:
        raise ValueError(f"Missing required Linux compatibility tag: {target}")
    return target


def wheel_platforms(tag):
    prefix = "cp310-abi3-"
    if not tag.startswith(prefix):
        raise ValueError(f"Expected a cp310-abi3 wheel, got {tag}")
    return set(tag.removeprefix(prefix).split("."))


def check_artifact(path, version):
    platforms = None
    stem = f"rtgeomdl-{version}"
    if path.name.startswith(f"{stem}-") and path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            reject_wasm(wheel.namelist())
            [member] = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            if member != f"{stem}.dist-info/METADATA":
                raise ValueError(f"Unexpected metadata path in {path}: {member}")
            data = wheel.read(member)
            platforms = wheel_platforms(path.stem.removeprefix(f"{stem}-"))
            info = BytesHeaderParser().parsebytes(wheel.read(f"{stem}.dist-info/WHEEL"))
            declared = set()
            for tag in info.get_all("Tag", []):
                declared.update(wheel_platforms(tag))
            if platforms != declared:
                raise ValueError(f"Wheel tags disagree with filename: {path}")
    elif path.name == f"{stem}.tar.gz":
        with tarfile.open(path, "r:gz") as archive:
            reject_wasm(archive.getnames())
            [member] = [m for m in archive if m.name == f"{stem}/PKG-INFO" and m.isfile()]
            data = archive.extractfile(member).read()
            for filename in ("Cargo.toml", "src/lib.rs", "src/error.rs", "src/knot.rs", "src/basis.rs"):
                name = f"{stem}/crates/rtgeomdl-basis/{filename}"
                matches = [m for m in archive.getmembers() if m.name == name]
                if len(matches) != 1 or not matches[0].isfile():
                    raise ValueError(f"Expected one regular file {name} in {path}")
    else:
        raise ValueError(f"Unexpected artifact {path}, expected {stem}")
    headers = BytesHeaderParser().parsebytes(data)
    if headers.get_all("Name") != ["rtgeomdl"] or headers.get_all("Version") != [version]:
        raise ValueError(f"Expected {stem} metadata in {path}, got {headers.items()[:3]}")
    ranges = headers.get_all("Requires-Python", [])
    if len(ranges) != 1 or [part.strip() for part in ranges[0].split(",")] != [">=3.10", "<3.14"]:
        raise ValueError(f"Expected Requires-Python: >=3.10,<3.14 in {path}")
    print(f"Verified {path}")
    return platforms


def check_distributions(directory, version, *, rebuilt=False, local_target=None):
    files = list(directory.iterdir())
    wheels = []
    for path in files:
        platforms = check_artifact(path, version)
        if platforms is not None:
            wheels.append(platforms)
    if rebuilt:
        # The host toolchain chooses the rebuilt wheel's native Linux compatibility tag.
        if len(files) != 1 or len(wheels) != 1:
            raise ValueError("Expected one rebuilt wheel")
        return
    targets = {release_target(platforms) for platforms in wheels}
    if local_target == "macos-arm64":
        local_target = "macosx_arm64"
    required = {local_target} if local_target else TARGETS
    if len(files) != len(wheels) + 1 or len(wheels) != len(required) or targets != required:
        raise ValueError(f"Expected one sdist and one wheel per target, missing {required - targets}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag")
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--wasm-dist", type=Path, required=True)
    parser.add_argument("--local-target", choices=sorted(TARGETS | {"macos-arm64"}),
                        help="Check a single native build locally. Publication requires all six targets.")
    args = parser.parse_args()
    metadata = subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1"])
    version = release_version(json.loads(metadata)["packages"], args.tag)
    root = Path(__file__).resolve().parents[1]
    check_release_documents(root, version)
    check_wasm_manifest(root / "crates/rtgeomdl-wasm/Cargo.toml", version)
    check_wasm_bundle(args.wasm_dist, version)
    check_distributions(args.dist, version, local_target=args.local_target)
    check_distributions(args.rebuilt, version, rebuilt=True)
