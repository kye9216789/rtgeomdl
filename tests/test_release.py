"""Exercise release checks without publishing or requiring a toolchain."""

import io
import runpy
import tarfile
import zipfile
from pathlib import Path

import pytest

checks = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_release.py"))
release_version = checks["release_version"]
check_distributions = checks["check_distributions"]
check_release_documents = checks["check_release_documents"]


@pytest.mark.parametrize("filename", ["CITATION.cff", "CHANGELOG.md", "docs/llms.txt"])
@pytest.mark.parametrize("failure", ["stale", "missing_version", "missing_file"])
def test_release_documents_require_current_version(tmp_path, filename, failure):
    documents = {
        "README.md": "[docs](https://example.org)",
        "CITATION.cff": 'cff-version: 1.2.0\nversion: "1.2.3"\n',
        "CHANGELOG.md": "## [Unreleased]\n## [1.2.3] - 2026-01-01\n## [1.2.2]\n",
        "docs/llms.txt": "# rtgeomdl 1.2.3\n",
    }
    (tmp_path / "docs").mkdir()
    for name, content in documents.items():
        (tmp_path / name).write_text(content)
    check_release_documents(tmp_path, "1.2.3")

    path = tmp_path / filename
    if failure == "missing_file":
        path.unlink()
    elif failure == "missing_version":
        path.write_text("See 1.2.3 elsewhere.")
    else:
        path.write_text(documents[filename].replace("1.2.3", "1.2.30") + documents[filename])
    with pytest.raises(ValueError, match=filename):
        check_release_documents(tmp_path, "1.2.3")


@pytest.mark.parametrize("tag", [None, "v1.2.3"])
@pytest.mark.parametrize("index", range(3))
def test_cargo_packages_must_agree_even_on_manual_builds(tag, index):
    packages = [
        {"name": "rtgeomdl-basis", "version": "1.2.3"},
        {"name": "rtgeomdl-core", "version": "1.2.3"},
        {"name": "rtgeomdl-py", "version": "1.2.3"},
    ]
    assert release_version(packages, tag) == "1.2.3"
    with pytest.raises(ValueError, match="Inconsistent"):
        release_version(packages, "v1.2.4")
    packages[index]["version"] = "1.2.4"
    with pytest.raises(ValueError, match="Inconsistent"):
        release_version(packages, tag)
    packages.pop(index)
    with pytest.raises(ValueError, match="Inconsistent"):
        release_version(packages, tag)


PLATFORMS = [
    "manylinux_2_28_x86_64.manylinux_2_29_x86_64",
    "manylinux_2_28_aarch64",
    "musllinux_1_2_x86_64",
    "musllinux_1_2_aarch64",
    "macosx_11_0_arm64",
    "macosx_10_12_x86_64",
]


BASIS_FILES = ("Cargo.toml", "src/lib.rs", "src/error.rs", "src/knot.rs", "src/basis.rs")


@pytest.mark.parametrize("filename", BASIS_FILES)
@pytest.mark.parametrize("kind", [None, tarfile.SYMTYPE])
def test_sdist_requires_regular_basis_files(tmp_path, filename, kind):
    make_matrix(tmp_path, [], invalid=filename, kind=kind)
    with pytest.raises(ValueError, match=f"crates/rtgeomdl-basis/{filename}"):
        checks["check_artifact"](tmp_path / "rtgeomdl-1.2.3.tar.gz", "1.2.3")


def metadata(version, requires_python):
    headers = f"Name: rtgeomdl\nVersion: {version}\n"
    if requires_python is not None:
        headers += f"Requires-Python: {requires_python}\n"
    return headers.encode()


def make_matrix(directory, tags, wheel_version="1.2.3", source_version="1.2.3", *,
                wheel_python=">=3.10,<3.14", source_python=">=3.10,<3.14",
                expand=False, invalid=None, kind=None):
    with tarfile.open(directory / "rtgeomdl-1.2.3.tar.gz", "w:gz") as archive:
        data = metadata(source_version, source_python)
        member = tarfile.TarInfo("rtgeomdl-1.2.3/PKG-INFO")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
        for filename in BASIS_FILES:
            member = tarfile.TarInfo(f"rtgeomdl-1.2.3/crates/rtgeomdl-basis/{filename}")
            if filename == invalid:
                if kind is None:
                    continue
                member.type = kind
            archive.addfile(member)
    for tag in tags:
        with zipfile.ZipFile(directory / f"rtgeomdl-1.2.3-{tag}.whl", "w") as wheel:
            wheel.writestr("rtgeomdl-1.2.3.dist-info/METADATA", metadata(wheel_version, wheel_python))
            if expand:
                tag = tag.replace(".", "\nTag: cp310-abi3-")
            wheel.writestr("rtgeomdl-1.2.3.dist-info/WHEEL", f"Tag: {tag}\n")


@pytest.mark.parametrize(("replacement", "reason"), [
    ("cp310-abi3-win_amd64", "Unexpected platform"),
    ("cp310-abi3-macosx_14_0_arm64", "missing.*macosx_x86_64"),
    ("cp310-abi3-manylinux_2_28_x86_64.macosx_10_12_x86_64", "Mixed wheel targets"),
])
def test_six_wheels_cannot_mask_missing_intel_mac(tmp_path, replacement, reason):
    make_matrix(tmp_path, [f"cp310-abi3-{p}" for p in PLATFORMS[:-1]] + [replacement])
    with pytest.raises(ValueError, match=reason):
        check_distributions(tmp_path, "1.2.3")


@pytest.mark.parametrize("field", ["wheel_version", "source_version"])
@pytest.mark.parametrize("bad_version", ["1.2.4", "1.2.3\nVersion: 1.2.4"])
def test_matching_filename_cannot_mask_bad_metadata(tmp_path, field, bad_version):
    make_matrix(tmp_path, [f"cp310-abi3-{p}" for p in PLATFORMS], **{field: bad_version})
    with pytest.raises(ValueError, match="metadata"):
        check_distributions(tmp_path, "1.2.3")


@pytest.mark.parametrize("field", ["wheel_python", "source_python"])
@pytest.mark.parametrize("bad_range", [
    None, ">=3.11,<3.14", ">=3.10", ">=3.10,<3.15", ">=3.10,<3.14\nRequires-Python: >=3.10,<3.14",
])
def test_requires_python_must_match_once(tmp_path, field, bad_range):
    make_matrix(tmp_path, ["cp310-abi3-macosx_11_0_arm64"], **{field: bad_range})
    with pytest.raises(ValueError, match="Requires-Python"):
        check_distributions(tmp_path, "1.2.3", local_target="macosx_arm64")


@pytest.mark.parametrize("bad_tag", [
    "cp39-abi3", "cp311-abi3", "cp312-abi3", "cp310-cp310", "cp311-cp311", "cp312-cp312",
])
@pytest.mark.parametrize("bad_field", ["filename", "header", "both"])
def test_wheel_requires_cp310_abi3_in_both_tags(tmp_path, bad_tag, bad_field):
    header = "cp310-abi3" if bad_field == "filename" else bad_tag
    make_matrix(tmp_path, [f"{header}-macosx_11_0_arm64"])
    if bad_field != "both":
        filename = "cp310-abi3" if bad_field == "header" else bad_tag
        wheel = next(tmp_path.glob("*.whl"))
        wheel.rename(wheel.with_name(wheel.name.replace(header, filename)))
    with pytest.raises(ValueError, match="Expected a cp310-abi3 wheel"):
        check_distributions(tmp_path, "1.2.3", local_target="macosx_arm64")


@pytest.mark.parametrize("index", range(6))
def test_each_platform_is_required(tmp_path, index):
    make_matrix(tmp_path, [f"cp310-abi3-{p}" for p in PLATFORMS])
    check_distributions(tmp_path, "1.2.3")
    with pytest.raises(ValueError, match="Unexpected artifact"):
        check_distributions(tmp_path, "1.2.4")
    next(tmp_path.glob(f"*-{PLATFORMS[index]}.whl")).unlink()
    target = PLATFORMS[index].split(".")[0]
    if target.startswith("macosx"):
        target = "macosx_" + target.split("_", 3)[-1]
    with pytest.raises(ValueError, match=f"missing.*{target}"):
        check_distributions(tmp_path, "1.2.3")


def test_renamed_wheel_is_rejected(tmp_path):
    make_matrix(tmp_path, ["cp310-abi3-win_amd64"])
    wheel = next(tmp_path.glob("*.whl"))
    wheel.rename(wheel.with_name(wheel.name.replace("win_amd64", "macosx_14_0_x86_64")))
    with pytest.raises(ValueError, match="disagree"):
        check_distributions(tmp_path, "1.2.3", rebuilt=True)


@pytest.mark.parametrize(("tag", "reason"), [
    ("manylinux_2_17_x86_64", "Missing required Linux compatibility tag"),
    ("manylinux_2_28_x86_64.manylinux_2_28_aarch64", "Mixed wheel targets"),
    ("musllinux_1_2_aarch64.manylinux_2_28_aarch64", "Mixed wheel targets"),
])
def test_linux_tag_requires_correct_baseline_and_consistent_target(tag, reason):
    with pytest.raises(ValueError, match=reason):
        checks["release_target"](tag.split("."))


def test_expanded_linux_headers_and_newer_mac_deployment(tmp_path):
    platforms = [
        "manylinux2014_x86_64.manylinux_2_28_x86_64",
        *PLATFORMS[1:4],
        "macosx_14_0_arm64",
        "macosx_13_0_x86_64",
    ]
    make_matrix(tmp_path, [f"cp310-abi3-{p}" for p in platforms], expand=True,
                wheel_python=">=3.10, <3.14", source_python=">=3.10, <3.14")
    check_distributions(tmp_path, "1.2.3")
    next(tmp_path.glob("*.tar.gz")).unlink()
    with pytest.raises(ValueError, match="one sdist"):
        check_distributions(tmp_path, "1.2.3")


@pytest.mark.parametrize("version,publish", [
    ("1.2.4", "publish = false"), ("1.2.3", "publish = true"), ("1.2.3", ""),
])
def test_private_wasm_version(tmp_path, version, publish):
    manifest = tmp_path / "Cargo.toml"
    package = '[package]\nname = "rtgeomdl-wasm"\n'
    manifest.write_text(package + 'version = "1.2.3"\npublish = false')
    checks["check_wasm_manifest"](manifest, "1.2.3")
    manifest.write_text(package + f'version = "{version}"\n{publish}')
    with pytest.raises(ValueError, match="publish = false"):
        checks["check_wasm_manifest"](manifest, "1.2.3")


@pytest.mark.parametrize("leak", ["crates/rtgeomdl-wasm/src/lib.rs", "rtgeomdl_wasm.js", "other.wasm"])
@pytest.mark.parametrize("wheel", [True, False])
def test_python_artifacts_reject_wasm(tmp_path, leak, wheel):
    make_matrix(tmp_path, ["cp310-abi3-macosx_14_0_arm64"])
    check_distributions(tmp_path, "1.2.3", local_target="macos-arm64")
    if wheel:
        with zipfile.ZipFile(next(tmp_path.glob("*.whl")), "a") as archive:
            archive.writestr(leak, b"x")
    else:
        path = next(tmp_path.glob("*.tar.gz"))
        with tarfile.open(path) as source, tarfile.open(tmp_path / "bad.tar.gz", "w:gz") as archive:
            for member in source:
                archive.addfile(member, source.extractfile(member))
            archive.addfile(tarfile.TarInfo(f"rtgeomdl-1.2.3/{leak}"))
        (tmp_path / "bad.tar.gz").replace(path)
    with pytest.raises(ValueError, match="WASM file"):
        check_distributions(tmp_path, "1.2.3", local_target="macosx_arm64")


@pytest.mark.parametrize("defect", [
    None, "version", "extra", "duplicate", "symlink", "LICENSE", "README.md", "package.json",
    "node/package.json", "web/rtgeomdl_wasm.js", "node/rtgeomdl_wasm.d.ts", "web/rtgeomdl_wasm_bg.wasm",
])
def test_wasm_bundle(tmp_path, defect):
    names = ["package.json", "node/package.json", "LICENSE", "README.md"]
    for folder in ("web", "node"):
        names.extend(f"{folder}/rtgeomdl_wasm{ext}" for ext in (".js", ".d.ts", "_bg.wasm", "_bg.wasm.d.ts"))
    if defect == "duplicate":
        names.append("LICENSE")
    if defect == "extra":
        (tmp_path / "extra").touch()
    with tarfile.open(tmp_path / "rtgeomdl-wasm-v1.2.3.tar.gz", "w:gz") as archive:
        for name in names:
            if name == defect:
                continue
            data = b'{"name":"rtgeomdl-wasm","version":"1.2.3"}'
            if defect == "version":
                data = data.replace(b"1.2.3", b"1.2.4")
            member = tarfile.TarInfo(name)
            if defect == "symlink" and name == "LICENSE":
                member.type = tarfile.SYMTYPE
                archive.addfile(member)
            else:
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    if defect is None:
        checks["check_wasm_bundle"](tmp_path, "1.2.3")
    else:
        with pytest.raises(ValueError, match="WASM|Expected only"):
            checks["check_wasm_bundle"](tmp_path, "1.2.3")


@pytest.mark.parametrize("link", [
    "[examples](crates/rtgeomdl-wasm/README.md)",
    "![image](../image.png)",
    "[docs](http://example.org)",
    "[docs]: <docs/index.md>",
    '<a href="#docs">Docs</a>',
    '<img src="../logo.svg">',
    '<source srcset="https://example.org/logo.svg 1x, logo.svg 2x">',
])
def test_readme_requires_https(tmp_path, link):
    (tmp_path / "README.md").write_text(link)
    with pytest.raises(ValueError, match="README.md.*HTTPS"):
        check_release_documents(tmp_path, "1.2.3")
