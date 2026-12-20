from __future__ import annotations

import math

import numpy as np

import rtgeomdl as rg


def schedule_cnc_toolpath(
    *,
    num_samples: int = 200,
    v_max: float = 120.0,
    a_lat_max: float = 2500.0,
    chord_tol: float = 0.01,
) -> dict[str, object]:
    theta = np.linspace(0.0, 1.5 * math.pi, 160, dtype=np.float64)
    r = 40.0 + 8.0 * np.cos(3.0 * theta)
    contour = np.ascontiguousarray(
        np.column_stack([r * np.cos(theta), r * np.sin(theta)]),
        dtype=np.float64,
    )

    fit = rg.fit_rational_curve(
        contour,
        degree=3,
        num_ctrlpts=24,
        strategy="auto",
        reparam="schur_odr",
        smoothing_lambda=0.0,
    )
    curve = fit.curve

    total_length = curve.arc_length(tol=1e-10)
    params, points = curve.resample_arc_length(num_samples, tol=1e-9)
    curvatures = curve.curvature_batch(params)

    ds = total_length / (num_samples - 1)
    v_curv = np.sqrt(a_lat_max / np.maximum(curvatures, 1e-12))
    v_chord = np.sqrt(8.0 * chord_tol / np.maximum(curvatures, 1e-12)) * 200.0
    feedrates = np.minimum(v_max, np.minimum(v_curv, v_chord))

    lateral_accel = curvatures * (feedrates**2)
    step_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)

    gcode_lines = ["G90 G21", f"G0 X{points[0, 0]:.4f} Y{points[0, 1]:.4f}"]
    for pt, f_rate in zip(points[1:], feedrates[1:]):
        gcode_lines.append(f"G1 X{pt[0]:.4f} Y{pt[1]:.4f} F{f_rate * 60.0:.1f}")

    return {
        "fit_rms_error": fit.rms_error,
        "total_length": total_length,
        "nominal_ds": ds,
        "max_step_deviation": float(np.max(np.abs(step_lengths - ds))),
        "max_lateral_accel": float(np.max(lateral_accel)),
        "min_feedrate": float(np.min(feedrates)),
        "max_feedrate": float(np.max(feedrates)),
        "gcode_line_count": len(gcode_lines),
    }


def main() -> None:
    summary = schedule_cnc_toolpath()
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
