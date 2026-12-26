import numpy as np
import pytest

import rtgeomdl as rg

KU = np.array([-4.0, -4.0, 1.0, 1.0])
KV = np.array([5.0, 5.0, 11.0, 11.0])
POINTS = np.arange(12.0).reshape(2, 2, 3)
U_ERROR = "parameter u = 2 is outside the valid domain [-4, 1]"
V_ERROR = "parameter v = 12 is outside the valid domain [5, 11]"


def test_curve_domain_error():
    curve = rg.NurbsCurve(1, POINTS[0], KU)
    with pytest.raises(rg.DomainError) as error:
        curve.eval(2.0)
    assert str(error.value) == U_ERROR


@pytest.mark.parametrize("u,v,message", [(2.0, 7.0, U_ERROR), (0.0, 12.0, V_ERROR)])
@pytest.mark.parametrize("backend", ["core", "torch", "jax"])
def test_surface_domain_axis(backend, u, v, message):
    if backend == "core":
        surface = rg.NurbsSurface(1, 1, POINTS, KU, KV)
        calls = [
            lambda: surface.eval(u, v),
            lambda: surface.eval_ders(u, v, 1),
            lambda: surface.eval_ders_via_cpts(u, v, 1),
            lambda: surface.eval_grid(np.array([u]), np.array([v])),
        ]
    else:
        xp = pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
        api = pytest.importorskip(f"rtgeomdl.{backend}")
        layer = (
            api.NurbsSurfaceLayer if backend == "torch" else api.make_surface_eval_fn
        )
        args = (xp.asarray([u]), xp.asarray([v]), xp.asarray(POINTS), KU, KV, 1, 1)
        with pytest.raises(rg.DomainError) as error:
            layer(KU, KV, 1, 1, [u], [v])
        assert str(error.value) == message
        if backend == "jax":
            for evaluate in (api.eval_surface, api.eval_surface_grid):
                with pytest.raises(RuntimeError) as wrapped:
                    evaluate(*args).block_until_ready()
                assert f"DomainError: {message}" in str(wrapped.value)
            return
        calls = [lambda: api.eval_surface(*args), lambda: api.eval_surface_grid(*args)]
    for call in calls:
        with pytest.raises(rg.DomainError) as error:
            call()
        assert str(error.value) == message
