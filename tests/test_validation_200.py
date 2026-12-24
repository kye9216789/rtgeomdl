"""Regression fixtures for the public checker, without workspace-only files."""

import runpy
from pathlib import Path

import pytest


@pytest.fixture
def source_tree(tmp_path):
    checker = Path(__file__).resolve().parents[1] / "scripts/check_source.py"
    namespace = runpy.run_path(str(checker))
    check = namespace["check_source"]
    core = tmp_path / "crates/rtgeomdl-core/src"
    core.mkdir(parents=True)
    (tmp_path / "Cargo.toml").write_text('[profile.release]\nstrip = "none"\n')
    (tmp_path / "pyproject.toml").write_text("[tool.maturin]\n")
    (core / "lib.rs").write_text("#![forbid(unsafe_code)]\n")
    (core / "error.rs").write_text("#[non_exhaustive]\npub enum NurbsError {}\n")
    check.__globals__.update(ROOT=tmp_path, CORE=core)
    return check, core


def test_public_checker_allows_attributes_after_non_exhaustive(source_tree):
    check, core = source_tree
    (core / "error.rs").write_text(
        '#[non_exhaustive]\n#[derive(Debug)]\npub enum NurbsError {}\n'
    )
    check()


@pytest.mark.parametrize("separator", ["\n    ", " /* nested /* inner */ note */ ", " // note\n"])
def test_public_checker_rejects_split_faer_path(source_tree, separator):
    check, core = source_tree
    (core / "curve.rs").write_text(f"// header\nuse faer{separator}::Mat;\n")
    with pytest.raises(ValueError, match="curve.rs:2: use the linalg module"):
        check()


@pytest.mark.parametrize("source", [
    "/* sample: faer\n   ::Mat */\n",
    "/* outer /* inner */ faer::Mat */\n",
    "// faer::Mat\n",
    'const TEXT: &str = "escaped quote: \\" faer::Mat";\n',
    'const TEXT: &str = r##" // \n "# faer::Mat " "##;\n',
    'const TEXT: &[u8] = br#"faer::Mat"#;\n',
    'const TEXT: &core::ffi::CStr = cr#"faer::Mat"#;\n',
])
def test_public_checker_ignores_faer_in_comments_and_literals(source_tree, source):
    check, core = source_tree
    (core / "curve.rs").write_text(source)
    check()


def test_public_checker_resumes_after_literals_and_lifetimes(source_tree):
    check, core = source_tree
    (core / "curve.rs").write_text(
        'const TEXT: &str = r#"/* faer::Mat */"#;\n'
        "fn quote<'a>(_: &'a str) -> char { '\\'' }\n"
        "use r#faer /* actual dependency */ ::Mat;\n"
    )
    with pytest.raises(ValueError, match="curve.rs:3: use the linalg module"):
        check()
