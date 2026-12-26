"""Quantized-input checks for the fixed Torch layer and the dynamic host bridge."""

from contextlib import nullcontext
from fractions import Fraction
import logging

import numpy as np
import pytest

from bernstein_reference import check_component, component_budget, curve_reference

from rtgeomdl import DomainError, NurbsError

logger = logging.getLogger(__name__)

torch = pytest.importorskip("torch")
api = pytest.importorskip("rtgeomdl.torch")
half, bf16, single, double = torch.float16, torch.bfloat16, torch.float32, torch.float64


def _host(tensor):
    return tensor.detach().cpu().double().numpy()


def _cases():
    rng = np.random.default_rng(252103)
    for p, m, d in [(1, 3, 2), (2, 7, 3), (3, 17, 3), (5, 33, 2)]:
        yield (
            rng.uniform(-2, 2, (p + 1, d)),
            rng.uniform(0.5, 2, p + 1),
            rng.uniform(0.05, 0.95, m),
            rng.uniform(-1, 1, (m, d)),
        )
    yield (
        [[0.0, -1.0], [4.0, 1.0]],
        [1.0, 2.0],
        [0.0, 0.25, 0.5, 1.0],
        [[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0], [0.25, 0.5]],
    )


def _check_curve(
    device, case, control_dtype, weight_dtype, output=None, *, dynamic=False, amp=None
):
    controls, weights, params, seed = case

    def quantize(data, dtype):
        return torch.tensor(np.asarray(data, dtype=np.float64), dtype=dtype).to(device)

    x = quantize(controls, control_dtype).requires_grad_()
    w = quantize(weights, weight_dtype).requires_grad_() if weight_dtype else None
    u = quantize(params, control_dtype).requires_grad_(dynamic)
    work = torch.promote_types(control_dtype, weight_dtype) if w is not None else control_dtype
    result_dtype = output or work
    acc = double if dynamic or double in (work, result_dtype) else single
    g = quantize(seed, result_dtype)
    p = len(controls) - 1
    knots = [0.0] * (p + 1) + [1.0] * (p + 1)
    if not dynamic:
        layer = api.NurbsCurveLayer(
            knots, p, _host(u), device=device, dtype=control_dtype, out_dtype=output
        )
    leaves = [x] + ([w] if w is not None else []) + ([u] if dynamic else [])
    with torch.autocast(device, dtype=amp) if amp else nullcontext():
        y = api.eval_curve(u, x, knots, p, w) if dynamic else layer(x, w)
        grads = torch.autograd.grad(y, leaves, grad_outputs=g)
    assert y.dtype == result_dtype
    assert all(a.dtype == leaf.dtype for a, leaf in zip(grads, leaves, strict=True))
    reference = curve_reference(
        _host(x), None if w is None else _host(w), _host(u), _host(g), dynamic=dynamic
    )
    log_peaks = logger.isEnabledFor(logging.INFO)
    case_id = (
        f"degree={p} samples={len(u)} dynamic={dynamic} device={device} "
        f"controls={control_dtype} weights={weight_dtype} output={result_dtype} "
        f"acc={acc} amp={amp}"
    )
    for (op, ref, scale, depth), actual in zip(reference, (y, *grads), strict=True):
        assert actual.shape == ref.shape
        values = _host(actual)
        peak = None
        for index in np.ndindex(ref.shape):
            try:
                result = check_component(
                    values[index],
                    ref[index],
                    scale[index],
                    depth,
                    torch.finfo(acc),
                    torch.finfo(actual.dtype),
                )
            except AssertionError as exc:
                raise AssertionError(
                    f"{case_id} {op}{index} scale={scale[index]:.17g}: {exc}"
                ) from exc
            if not log_peaks:
                continue
            error, tolerance = result
            ratio = error / tolerance if tolerance else Fraction(0)
            if peak is None or ratio > peak[0]:
                peak = (ratio, index, error)
        if log_peaks:
            ratio, index, error = peak
            factor = f"{float(scale[index] / abs(ref[index])):.17g}" if ref[index] else "undefined"
            logger.info(
                "%s op=%s index=%s budget_fraction=%.17g error=%.17g scale=%.17g "
                "cancellation=%s depth=%d",
                case_id,
                op,
                index,
                ratio,
                error,
                scale[index],
                factor,
                depth,
            )


@pytest.fixture(params=["cpu", "mps"])
def device(request):
    if request.param == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    return request.param


@pytest.mark.parametrize("dtype", [half, bf16, single])
@pytest.mark.parametrize("rational", [False, True])
def test_quantized_curve(device, dtype, rational):
    for case in _cases():
        for dynamic in (False, True):
            _check_curve(device, case, dtype, dtype if rational else None, dynamic=dynamic)


def test_double_curve():
    for case in _cases():
        for w in (None, double):
            for dynamic in (False, True):
                _check_curve("cpu", case, double, w, dynamic=dynamic)
            _check_curve("cpu", case, single, single if w else None, double)


@pytest.mark.parametrize(
    "controls,weights,output",
    [
        (half, single, single),
        (single, bf16, single),
        (bf16, half, single),
        (single, half, half),
        (half, None, single),
        (bf16, None, single),
        (single, None, half),
        (half, half, single),
        (bf16, bf16, single),
        (single, single, half),
    ],
)
def test_leaf_and_return_casts(device, controls, weights, output):
    for case in _cases():
        _check_curve(device, case, controls, weights, output)


@pytest.mark.parametrize("amp,dynamic", [(half, False), (bf16, False), (bf16, True)])
def test_autocast_curve(device, amp, dynamic):
    for case in _cases():
        for weights in (None, single):
            _check_curve(device, case, single, weights, dynamic=dynamic, amp=amp)


@pytest.mark.parametrize("dtype", [half, bf16, single, double])
def test_signed_and_nonfinite_errors(dtype):
    info = torch.finfo(dtype)
    acc = torch.finfo(double if dtype == double else single)
    # The weighted endpoints contribute in the ratio 1:2 at the midpoint.
    expected = {
        "value": [[Fraction(8, 3), Fraction(5, 3)]],
        "controls": [[Fraction(1, 3)] * 2, [Fraction(2, 3)] * 2],
        "weights": [Fraction(-10, 9), Fraction(5, 9)],
        "params": [Fraction(40, 9)],
    }
    rows = curve_reference([[0.0, 1.0], [4.0, 2.0]], [1.0, 2.0], [0.5], [[1.0, 1.0]], dynamic=True)
    for op, ref, scale, depth in rows:
        assert ref.tolist() == expected.pop(op)
        component = ref.flat[0]
        assert component != 0, op
        args = component, scale.flat[0], depth, acc, info
        check_component(torch.tensor(float(component), dtype=dtype).item(), *args)
        for wrong in (-float(component), 2 * float(component), np.nan, np.inf, -np.inf):
            with pytest.raises(AssertionError):
                check_component(wrong, *args)
    assert not expected


def test_exact_range_and_cancellation():
    info = torch.finfo(double)
    maximum = Fraction(info.max)
    # The exact error is twice max64. Formatting it must not overflow.
    with pytest.raises(AssertionError, match=r"error=3[.]595.*e[+]308 > tolerance="):
        check_component(-info.max, maximum, maximum, 9, info, info)
    least = Fraction(info.tiny) * Fraction(info.eps)
    for ref, scale, expected in [
        (maximum + 1, maximum + 1, "overflow"),
        (least / 2, least / 2, "tiny"),
        (Fraction(1), 2 * maximum, "unresolved"),
        (Fraction(0), maximum, "cancel-zero"),
        (Fraction(0), Fraction(0), "structural-zero"),
    ]:
        tolerance, status = component_budget(ref, scale, 10, info, info)
        assert status == expected and tolerance >= 0
    with pytest.raises(AssertionError):
        check_component(1.0, Fraction(0), Fraction(0), 10, info, info)
    with pytest.raises(ValueError, match="gamma"):
        component_budget(Fraction(1), Fraction(1), 2**53, info, info)
    # A final FP16 cast adds half a minimum subnormal even at exact zero.
    tolerance, _ = component_budget(Fraction(0), Fraction(0), 10, info, torch.finfo(half))
    assert tolerance == Fraction(1, 2**25)


@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", half),
        ("cpu", bf16),
        ("cpu", single),
        ("cpu", double),
        ("mps", half),
        ("mps", bf16),
        ("mps", single),
    ],
)
def test_neighbors_and_invalid_inputs(device, dtype):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")

    def adjacent(value, toward):
        return torch.nextafter(
            torch.tensor(value, dtype=dtype), torch.tensor(toward, dtype=dtype)
        ).item()

    params = [
        0.0,
        adjacent(0, 1),
        adjacent(0.5, 0),
        0.5,
        adjacent(0.5, 1),
        adjacent(1, 0),
        1.0,
    ]
    case = ([[-1.0, 1.0], [1.0, 1.0]], [1.0, 1.0], params, [[1.0, -1.0]] * len(params))
    for dynamic in (False, True):
        _check_curve(device, case, dtype, dtype, dynamic=dynamic)
    knots = [0.0, 0.0, 1.0, 1.0]
    layer = api.NurbsCurveLayer(knots, 1, [0.5], dtype=dtype, device=device, validate_weights=True)
    x = torch.ones((2, 2), dtype=dtype, device=device)
    for invalid in (0.0, -1.0, np.nan, np.inf, -np.inf):
        weights = torch.tensor([1.0, invalid], dtype=dtype, device=device)
        with pytest.raises(ValueError, match="strictly positive and finite"):
            layer(x, weights)
        with pytest.raises(NurbsError):
            api.eval_curve(x.new_tensor([0.5]), x, knots, 1, weights)
    for invalid in (-0.25, 1.25, np.inf, np.nan):
        with pytest.raises(DomainError):
            api.NurbsCurveLayer(knots, 1, [invalid], dtype=dtype, device=device)
        with pytest.raises(ValueError):
            api.eval_curve(torch.tensor([invalid], dtype=dtype, device=device), x, knots, 1)


def test_frozen_term_scales_and_depths():
    # At the midpoint R=(1/3,2/3), H=(8/3,5/3). Each weight scale is
    # (sum |P_i| + 13/3)/3. The derivative envelope is (2/3,4/3).
    rational = curve_reference(
        [[0.0, 1.0], [4.0, 2.0]], [1.0, 2.0], [0.5], [[1.0, 1.0]], dynamic=True
    )
    expected = {
        "value": ([[Fraction(8, 3), Fraction(5, 3)]], 30),
        "controls": ([[Fraction(1, 3)] * 2, [Fraction(2, 3)] * 2], 27),
        "weights": ([Fraction(16, 9), Fraction(31, 9)], 63),
        "params": ([Fraction(52, 3)], 65),
    }
    for op, _, scale, depth in rational:
        assert (scale.tolist(), depth) == expected.pop(op)
    assert not expected

    # p=2, n=m=3, d=1 gives b=9, h=9+6+5=20 and q=42.
    # Control depth is 20+9+6+6. Both other VJPs cost 42+20+9+6+2+8.
    quadratic = curve_reference(
        [[0.0], [1.0], [2.0]], [1.0, 2.0, 1.0], [0.0, 0.5, 1.0], [[1.0]] * 3, dynamic=True
    )
    assert [(op, depth) for op, _, _, depth in quadratic] == [
        ("value", 42),
        ("controls", 41),
        ("weights", 87),
        ("params", 87),
    ]

    # Two opposite seeds cancel the control pullback. Neither its absolute
    # sum nor that of the zero midpoint value vanishes.
    polynomial = curve_reference([[-1.0], [1.0]], None, [0.5, 0.5], [[1.0], [-1.0]], dynamic=True)
    expected = {
        "value": ([[0], [0]], [[1], [1]], 9),
        "controls": ([[0], [0]], [[1], [1]], 9),
        "params": ([2, -2], [2, 2], 14),
    }
    for op, ref, scale, depth in polynomial:
        assert (ref.tolist(), scale.tolist(), depth) == expected.pop(op)
    assert not expected


def test_frozen_cast_budgets():
    # First weight at the rational midpoint above. FP32 gamma_63 = 63/(2^24-63).
    ref, scale = Fraction(-10, 9), Fraction(16, 9)
    arithmetic = Fraction(112, 2**24 - 63)
    base = arithmetic + Fraction(10, 9 * 2**53)
    for target, cast in [
        (single, 0),
        (half, (Fraction(10, 9) + arithmetic) / 2**11 + Fraction(1, 2**25)),
        (bf16, (Fraction(10, 9) + arithmetic) / 2**8 + Fraction(1, 2**134)),
    ]:
        assert component_budget(ref, scale, 63, torch.finfo(single), torch.finfo(target)) == (
            base + cast,
            "normal",
        )
    # Exact cancellation still pays for nine FP64 operations at unit scale.
    info = torch.finfo(double)
    assert component_budget(Fraction(0), Fraction(1), 9, info, info) == (
        Fraction(9, 2**53 - 9),
        "cancel-zero",
    )

    # At 9u one FP64 spacing is 16u². The excess of gamma_9 over 9u
    # is 81u²/(1-9u), strictly between five and six spacings.
    u = 2.0**-53
    inside = 9 * u + 80 * u**2
    outside = 9 * u + 96 * u**2
    args = Fraction(0), Fraction(1), 9, info, info
    for sign in (-1, 1):
        check_component(sign * inside, *args)
        for magnitude in (outside, 12 * u):
            with pytest.raises(AssertionError, match="cancel-zero"):
                check_component(sign * magnitude, *args)
