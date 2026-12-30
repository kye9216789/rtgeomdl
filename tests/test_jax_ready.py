"""Exercise both synchronization failures without relying on device timing."""

import pytest

try:
    from builtins import ExceptionGroup
except ImportError:
    from exceptiongroup import ExceptionGroup

jax = pytest.importorskip("jax")
from jax_test_ready import ready  # noqa: E402


@pytest.mark.parametrize("case", ["success", "buffer", "effect", "duplicate", "message", "type"])
def test_ready_observes_both_stages(monkeypatch, case):
    result = object()
    calls = []
    primary = RuntimeError("ctrlpts NaN")
    effect = {
        "message": RuntimeError("ctrlpts infinity"),
        "type": ValueError("ctrlpts NaN"),
    }.get(case, RuntimeError("ctrlpts NaN"))

    def block(value):
        assert value is result
        calls.append("buffer")
        if case not in ("success", "effect"):
            raise primary

    def barrier():
        calls.append("effect")
        if case not in ("success", "buffer"):
            raise effect

    monkeypatch.setattr(jax, "block_until_ready", block)
    monkeypatch.setattr(jax, "effects_barrier", barrier)
    if case == "success":
        assert ready(result) is result
    elif case in ("message", "type"):
        with pytest.raises(ExceptionGroup) as caught:
            ready(result)
        assert caught.value.exceptions == (primary, effect)
    else:
        with pytest.raises(RuntimeError, match="ctrlpts NaN") as caught:
            ready(result)
        assert caught.value is (effect if case == "effect" else primary)
        if case == "duplicate":
            assert caught.value.__cause__ is effect
    assert calls == ["buffer", "effect"]
