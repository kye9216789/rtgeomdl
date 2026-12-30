"""Check the source invariants available in a public checkout.

Checks release stripping, the core's unsafe-code lint, the error enum's
attribute and ordinary qualified faer references outside the linalg module.
The CLI also checks dependency direction and public execution contracts.
CI also runs type-resolved Clippy checks separately. The workspace-only
check_design_compliance.py uses DESIGN.md for DAG ranks and additionally
checks kernel reuse, GIL boundaries and broken geomdl oracles.
"""

from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "crates/rtgeomdl-core/src"
RUST_TOKEN = re.compile(
    r"""
    (?P<line_comment>//[^\n]*)
    | (?P<block_comment>/\*)
    | (?P<raw_string>(?:br|cr|r)(?P<hashes>\#*)")
    | "(?:\\[\s\S]|[^"\\])*"
    | '(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\n])'
    | (?:r\#)?[^\W\d]\w*
    | ::
    | \S
    """,
    re.VERBOSE,
)
BLOCK_COMMENT_MARKER = re.compile(r"/\*|\*/")


def rust_tokens(source: str):
    """Yield tokens and offsets, skipping comments and hiding literal contents."""
    pos = 0
    while match := RUST_TOKEN.search(source, pos):
        token = match.group()
        pos = match.end()
        if match.group("line_comment"):
            continue
        if match.group("block_comment"):
            depth = 1
            pos = len(source)
            for marker in BLOCK_COMMENT_MARKER.finditer(source, match.end()):
                depth += 1 if marker.group() == "/*" else -1
                if depth == 0:
                    pos = marker.end()
                    break
            continue
        if match.group("raw_string"):
            closing = '"' + match.group("hashes")
            end = source.find(closing, pos)
            pos = len(source) if end == -1 else end + len(closing)
        if '"' in token or token.startswith("'"):
            token = "<literal>"
        yield token.removeprefix("r#"), match.start()


def qualified_faer_offset(source: str) -> int | None:
    """Locate a faer identifier followed by ::, ignoring Rust trivia."""
    faer_offset = None
    for token, offset in rust_tokens(source):
        if token == "::" and faer_offset is not None:
            return faer_offset
        faer_offset = offset if token == "faer" else None
    return None


def check_source():
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text())
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    if cargo["profile"]["release"]["strip"] != "none" or pyproject["tool"][
        "maturin"
    ].get("strip"):
        raise ValueError("Release builds must preserve native symbols")
    if not re.search(
        r"^#!\[forbid\(unsafe_code\)\]", (CORE / "lib.rs").read_text(), re.M
    ):
        raise ValueError("The core must forbid unsafe code")
    if not re.search(
        r"^#\[non_exhaustive\]\s+(?:#\[[^\]]*\]\s+)*pub enum NurbsError\b",
        (CORE / "error.rs").read_text(),
        re.M,
    ):
        raise ValueError("NurbsError must remain non-exhaustive")
    for path in CORE.rglob("*.rs"):
        if path.relative_to(CORE).parts[0] == "linalg":
            continue
        source = path.read_text()
        offset = qualified_faer_offset(source)
        if offset is not None:
            number = source.count("\n", 0, offset) + 1
            raise ValueError(f"{path}:{number}: use the linalg module for faer calls")


if __name__ == "__main__":
    from check_layers import check_layers

    check_source()
    check_layers(ROOT, rust_tokens)
    print("Public source checks passed.")
    if (ROOT / "DESIGN.md").is_file() and (
        ROOT / "scripts/check_design_compliance.py"
    ).is_file():
        print("Run python3 scripts/check_design_compliance.py for the workspace design checks.")
    else:
        print("Workspace design checks require the local DESIGN.md and its checker.")
