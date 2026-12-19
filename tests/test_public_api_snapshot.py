from __future__ import annotations

import json
from pathlib import Path

import rtgeomdl as rg

SNAPSHOT_PATH = Path(__file__).resolve().parent / "python_public_api_snapshot.json"


def test_python_public_api_matches_snapshot():
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    actual_all = sorted(rg.__all__)
    assert actual_all == expected["module_all"]

    for symbol in actual_all:
        assert hasattr(rg, symbol), f"rtgeomdl.__all__ entry {symbol!r} missing from module"

    actual_classes = {
        name: sorted(attr for attr in dir(getattr(rg, name)) if not attr.startswith("_"))
        for name in expected["classes"]
    }
    assert actual_classes == expected["classes"]
