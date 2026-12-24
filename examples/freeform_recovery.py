"""Recover a partially scanned freeform patch. All XYZ distances are in mm."""

import numpy as np

import rtgeomdl as rt

KU = np.array([0.0] * 4 + [0.18, 0.61] + [1.0] * 4)
KV = np.array([0.0] * 3 + [0.31, 0.76] + [1.0] * 3)


def footprint():
    return np.meshgrid(np.linspace(0, 120, 6), np.linspace(0, 80, 5), indexing="ij")


def sample_patch():
    """Simulate a scan with a missing disk and clean validation points inside it."""
    rng = np.random.default_rng(185)
    x, y = footprint()
    z = 7 * np.sin(x / 27 + y / 18) + rng.normal(0, 2, x.shape)
    weights = np.exp(rng.uniform(-0.4, 0.4, x.shape))
    patch = rt.NurbsSurface(3, 2, np.stack((x, y, z), axis=-1), KU, KV, weights)
    u, v = rng.random((2, 320))
    observed = np.hypot(u - 0.5, v - 0.5) >= 0.16
    scan_uv = u[observed], v[observed]
    test_uv = u[~observed], v[~observed]
    clean = patch.eval_batch(*scan_uv)
    noisy = clean + rng.normal(0, 0.02, clean.shape)
    return scan_uv, clean, noisy, test_uv, patch.eval_batch(*test_uv)


def recover(points, uv=None, initial=None, *, max_iter=30):
    """Keep measured UVs fixed. Without them refine a plane or a supplied seed."""
    u, v = (None, None) if uv is None else uv
    return rt.fit_rational_surface(
        points,
        3,
        2,
        6,
        5,
        knots_u=KU,
        knots_v=KV,
        params_u=u,
        params_v=v,
        init_mode="plane",
        initial_surface=initial,
        reparameterize=uv is None,
        max_iter=max_iter,
    )


def assess(surface, targets, *, point_tol=None):
    """Reevaluate every local candidate, including unconverged projections."""
    result = surface.project_points_batch(targets, point_tol=point_tol)
    xyz = surface.eval_batch(result.params_u, result.params_v)
    distances = np.linalg.norm(xyz - targets, axis=1)
    return distances, result.converged


def main():
    uv, clean, noisy, test_uv, targets = sample_patch()
    # A flat seed uses only the approximate workpiece footprint.
    x, y = footprint()
    seed = rt.NurbsSurface(3, 2, np.stack((x, y, np.zeros_like(x)), axis=-1), KU, KV)
    print(f"{len(clean)} observations, {len(targets)} held out in the hole (mm)")
    print("Noisy scans have 0.02 mm standard deviation per coordinate.")
    for label, points, params, initial in [
        ("clean, known UV", clean, uv, None),
        ("noisy, known UV", noisy, uv, None),
        ("noisy, inferred UV", noisy, None, None),
        ("noisy, inferred UV + flat seed", noisy, None, seed),
    ]:
        fit = recover(points, params, initial)
        print(
            f"\n{label}: converged={fit.converged}, steps={fit.iterations}, "
            f"training RMS={fit.rms_error:.3g}"
        )
        if not fit.converged:
            if params is None:
                print("Check coverage and try a seed aligned to the scan.")
            else:
                print("Check UV pairing and compare the residual with the noise level.")
        if params is not None:
            error = np.linalg.norm(fit.surface.eval_batch(*test_uv) - targets, axis=1)
            print(f"  known-UV max={error.max():.3g}")
        for tol in (None, 1e-13):
            d, ok = assess(fit.surface, targets, point_tol=tol)
            print(
                f"  point_tol={tol}: median={np.median(d):.3g}, max={d.max():.3g}, "
                f"unconverged={np.count_nonzero(~ok)}/{len(ok)}"
            )
            # A known pair is a feasible candidate even if the local search stopped.
            if params is not None and np.any(d > error + 1e-9):
                print("  A known UV is closer by >1e-9 mm. Retry project_point with init_uv.")
            if not ok.all():
                print("  Inspect returned UVs and retry with more projection starts.")


if __name__ == "__main__":
    main()
