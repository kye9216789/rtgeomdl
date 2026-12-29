"""Check the Cargo packages and every distribution before publication."""

import argparse
import json
import re
import subprocess
import tarfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path


def release_version(packages, tag):
    versions = {p["name"]: p["version"] for p in packages}
    version = versions.get("rtgeomdl-core")
    if (not version or versions.get("rtgeomdl-basis") != version
            or versions.get("rtgeomdl-py") != version or (tag is not None and tag != f"v{version}")):
        raise ValueError(f"Inconsistent release versions: {tag=}, {versions=}")
    return version


def check_release_documents(root, version):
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
    prefix = "cp312-cp312-"
    if not tag.startswith(prefix):
        raise ValueError(f"Expected a CPython 3.12 wheel, got {tag}")
    return set(tag.removeprefix(prefix).split("."))


def check_artifact(path, version):
    platforms = None
    stem = f"rtgeomdl-{version}"
    if path.name.startswith(f"{stem}-") and path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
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
    print(f"Verified {path}")
    return platforms


def check_distributions(directory, version, *, rebuilt=False):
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
    if len(files) != len(wheels) + 1 or len(wheels) != len(TARGETS) or targets != TARGETS:
        raise ValueError(f"Expected one sdist and one wheel per target, missing {TARGETS - targets}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag")
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    args = parser.parse_args()
    metadata = subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1"])
    version = release_version(json.loads(metadata)["packages"], args.tag)
    check_release_documents(Path(__file__).resolve().parents[1], version)
    check_distributions(args.dist, version)
    check_distributions(args.rebuilt, version, rebuilt=True)
