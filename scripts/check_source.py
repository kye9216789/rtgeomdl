"""Check distribution and Rust safety invariants from a clean source checkout."""

from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "crates/rtgeomdl-core/src"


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
        r"^#\[non_exhaustive\]\s+pub enum NurbsError\b",
        (CORE / "error.rs").read_text(),
        re.M,
    ):
        raise ValueError("NurbsError must remain non-exhaustive")
    for path in CORE.rglob("*.rs"):
        if path.relative_to(CORE).parts[0] == "linalg":
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\bfaer::", line.partition("//")[0]):
                raise ValueError(
                    f"{path}:{number}: use the linalg module for faer calls"
                )


if __name__ == "__main__":
    check_source()
