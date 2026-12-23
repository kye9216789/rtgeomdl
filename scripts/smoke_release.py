"""Run with the clean wheel environment's python -I."""

from importlib.metadata import version

import numpy as np
import rtgeomdl

if rtgeomdl.__version__ != version("rtgeomdl"):
    raise RuntimeError("Native extension version differs from installed metadata")

line = rtgeomdl.NurbsCurve(1, np.array([[0., 0.], [4., 8.]]), np.array([0., 0., 1., 1.]))
np.testing.assert_array_equal(line.eval_batch(np.array([0.25, 0.75])), [[1., 2.], [3., 6.]])
print(f"Verified rtgeomdl {rtgeomdl.__version__} from {rtgeomdl.__file__}")
