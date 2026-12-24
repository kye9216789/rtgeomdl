"""Run with the clean wheel environment's python -I."""

from importlib.metadata import version

import numpy as np
import rtgeomdl

if rtgeomdl.__version__ != version("rtgeomdl"):
    raise RuntimeError("Native extension version differs from installed metadata")

line = rtgeomdl.NurbsCurve(1, np.array([[0., 0.], [4., 8.]]), np.array([0., 0., 1., 1.]))
np.testing.assert_array_equal(line.eval_batch(np.array([0.25, 0.75])), [[1., 2.], [3., 6.]])
# Exercise the native fitting export using only the wheel's NumPy dependency.
axis = np.linspace(0.0, 1.0, 4)
u, v = np.meshgrid(axis, axis, indexing="ij")
grid = np.stack((u, v, u * v), axis=-1)
fit = rtgeomdl.fit_rational_surface(grid, 1, 1, 2, 2, params_u=axis, params_v=axis)
np.testing.assert_allclose(fit.surface.eval(0.25, 0.5), [0.25, 0.5, 0.125], rtol=0, atol=1e-12)
print(f"Verified rtgeomdl {rtgeomdl.__version__} from {rtgeomdl.__file__}")
