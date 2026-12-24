"""Exercise the native Python extension repeatedly under a host memory checker.

Linux: PYTHONMALLOC=malloc valgrind --leak-check=full --show-leak-kinds=definite \
    --errors-for-leak-kinds=definite --error-exitcode=1 python -I scripts/verify_native_memory.py
macOS: MallocStackLogging=1 leaks --atExit -- python -I scripts/verify_native_memory.py

Run with an installed extension. Attribute findings by stack, since these tools
observe the entire process, including NumPy and the Python runtime.
"""

import argparse

import numpy as np
import rtgeomdl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    count = parser.parse_args().iterations
    if count < 1:
        parser.error("--iterations must be positive")

    knots = np.array([0.0, 0.0, 1.0, 1.0])
    points = np.array([[0., 0.], [4., 8.]])
    axis = np.linspace(0.0, 1.0, 4)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    grid = np.stack((u, v, u * v), axis=-1)
    samples = np.array([0.25, 0.75])
    expected = [[1., 2.], [3., 6.]]
    for _ in range(count):
        curve = rtgeomdl.NurbsCurve(1, points, knots).insert_knot(0.5, 1)
        np.testing.assert_array_equal(curve.eval_batch(samples), expected)
        fit = rtgeomdl.fit_rational_surface(
            grid, 1, 1, 2, 2, params_u=axis, params_v=axis
        )
        np.testing.assert_allclose(
            fit.surface.eval(0.25, 0.5), [0.25, 0.5, 0.125], atol=1e-12, rtol=0
        )
    print(f"Completed {count} native extension iterations from {rtgeomdl.__file__}")


if __name__ == "__main__":
    main()
