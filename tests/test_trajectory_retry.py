from pathlib import Path
import math
import runpy

import pytest

torch = pytest.importorskip("torch")
example = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/trajectory_retry.py")
)


def test_physical_checks_separate_collision_speed_acceleration_and_invalid_time():
    # A straight line through the disk, then two safe arcs with different time limits.
    rows = torch.tensor(
        [[0.0, 2.0], [0.3, 1.55], [0.5, 1.95], [0.4, 0.0]], dtype=torch.float64
    )
    errors = example["physical_excess"](rows)
    assert errors[0].tolist() == pytest.approx([0.3, 0.0, 0.0], abs=1e-14, rel=0)
    assert errors[1].tolist() == pytest.approx([0.0, math.hypot(2, 1.2) / 1.55 - 1.5, 0.0], abs=1e-14, rel=0)
    assert errors[2].tolist() == pytest.approx([0.0, 0.0, 4 / 1.95**2 - 1.0], abs=1e-14, rel=0)
    assert torch.isinf(errors[3]).all()


def test_selective_retry_preserves_accepted_rows_with_equal_row_steps():
    first, uniform, selective = example["compare"]()
    assert first.accepted.tolist() == [True, True, False, False]
    assert first.row_steps == 4
    assert selective.row_steps == uniform.row_steps == 8
    assert torch.equal(first.rows[first.accepted], selective.rows[first.accepted])
    assert not uniform.accepted[2]  # Straight path is stationary by symmetry.
    assert selective.accepted.all()
    excess = example["physical_excess"]
    assert (excess(uniform.rows).amax(0) > 0).all()
    assert (excess(selective.rows) == 0).all()
    # Verify each decision using physical coordinates and seconds. Evaluate
    # endpoints and the stationary candidates for squared distance.
    for result in (first, uniform, selective):
        independently_feasible = []
        for h, duration in result.rows.tolist():
            assert math.isfinite(h) and math.isfinite(duration) and duration > 0
            candidates = [-1.0, 0.0, 1.0]
            if 2 * h**2 > 1:
                stationary = math.sqrt(1 - 1 / (2 * h**2))
                candidates.extend((-stationary, stationary))
            clearance = min(math.hypot(x, h * (1 - x**2)) for x in candidates)
            vx = 2 / duration
            speed = max(math.hypot(vx, -2 * h * x * vx) for x in (-1, 1))
            acceleration = abs(-2 * h * vx**2)
            independently_feasible.append(clearance >= 0.3 and speed <= 1.5 and acceleration <= 1.0)
        assert result.accepted.tolist() == independently_feasible
