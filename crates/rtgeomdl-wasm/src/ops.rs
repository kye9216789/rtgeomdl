#![forbid(unsafe_code)]

use rtgeomdl_core::{
    unique_knots_and_mults, Aabb, DerivWorkspace, EvalWorkspace, NurbsCurve, NurbsError,
    NurbsSurface, ProjectionOptions, Side, SurfaceProjectionOptions,
};

pub fn bounds(mut aabb: Aabb) -> Vec<f64> {
    aabb.min.extend(aabb.max);
    aabb.min
}

pub fn knot_pairs(knots: &[f64]) -> Result<Vec<f64>, NurbsError> {
    Ok(unique_knots_and_mults(knots)?
        .into_iter()
        .flat_map(|(k, m)| [k, m as f64])
        .collect())
}

fn output_len(count: usize, stride: usize) -> Result<usize, NurbsError> {
    count
        .checked_mul(stride)
        .filter(|&len| len <= isize::MAX as usize / size_of::<f64>())
        .ok_or(NurbsError::InvalidRange {
            reason: "output exceeds addressable memory",
        })
}

fn check_output(count: usize, dim: usize, out: &[f64]) -> Result<(), NurbsError> {
    let expected = output_len(count, dim)?;
    if out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: out.len(),
        });
    }
    Ok(())
}

pub fn curve_batch_into(curve: &NurbsCurve, us: &[f64], out: &mut [f64]) -> Result<(), NurbsError> {
    check_output(us.len(), curve.dim(), out)?;
    let mut workspace = EvalWorkspace::new(curve)?;
    for (&u, point) in us.iter().zip(out.chunks_exact_mut(curve.dim())) {
        workspace.eval_into(u, point)?;
    }
    Ok(())
}

pub fn curve_batch(curve: &NurbsCurve, us: &[f64]) -> Result<Vec<f64>, NurbsError> {
    let mut out = vec![0.; output_len(us.len(), curve.dim())?];
    curve_batch_into(curve, us, &mut out)?;
    Ok(out)
}

pub fn curve_ders_batch(
    curve: &NurbsCurve,
    us: &[f64],
    order: usize,
) -> Result<Vec<f64>, NurbsError> {
    let mut workspace = DerivWorkspace::new(curve, order)?;
    let stride = output_len(order + 1, curve.dim())?;
    let mut out = vec![0.; output_len(us.len(), stride)?];
    for (&u, block) in us.iter().zip(out.chunks_exact_mut(stride)) {
        workspace.eval_ders_into(u, order, Side::Right, block)?;
    }
    Ok(out)
}

pub fn surface_batch_into(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    out: &mut [f64],
) -> Result<(), NurbsError> {
    check_output(us.len(), surface.dim(), out)?;
    surface.eval_batch_into(us, vs, out)
}

pub fn surface_grid(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    output_len(output_len(us.len(), vs.len())?, surface.dim())?;
    surface.eval_grid(us, vs)
}

pub fn resample(curve: &NurbsCurve, count: usize, tol: f64) -> Result<Vec<f64>, NurbsError> {
    output_len(count, curve.dim() + 1)?;
    let (mut params, points) = curve.resample_arc_length(count, tol)?;
    params.extend(points);
    Ok(params)
}

pub fn curve_options(
    max_iter: Option<usize>,
    point_tol: Option<f64>,
    cosine_tol: Option<f64>,
) -> ProjectionOptions {
    let defaults = ProjectionOptions::default();
    ProjectionOptions {
        max_iter: max_iter.unwrap_or(defaults.max_iter),
        point_tol: point_tol.unwrap_or(defaults.point_tol),
        cosine_tol: cosine_tol.unwrap_or(defaults.cosine_tol),
        ..defaults
    }
}

pub fn surface_options(
    init_u: Option<f64>,
    init_v: Option<f64>,
    max_iter: Option<usize>,
    point_tol: Option<f64>,
    cosine_tol: Option<f64>,
) -> Result<SurfaceProjectionOptions, NurbsError> {
    let init_uv = match (init_u, init_v) {
        (None, None) => None,
        (Some(u), Some(v)) => Some((u, v)),
        _ => {
            return Err(NurbsError::InvalidParameters {
                reason: "supply both initU and initV or neither",
            })
        }
    };
    let defaults = SurfaceProjectionOptions::default();
    Ok(SurfaceProjectionOptions {
        init_uv,
        max_iter: max_iter.unwrap_or(defaults.max_iter),
        point_tol: point_tol.unwrap_or(defaults.point_tol),
        cosine_tol: cosine_tol.unwrap_or(defaults.cosine_tol),
        ..defaults
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rtgeomdl_core::{generate_uniform, make_nurbs_circle};
    use std::f64::consts::FRAC_PI_2;

    fn line() -> NurbsCurve {
        NurbsCurve::new(1, 2, vec![0., 0., 2., 0.], vec![0., 0., 1., 1.], None).unwrap()
    }

    fn plane() -> NurbsSurface {
        let knots = vec![0., 0., 1., 1.];
        NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 1., 0.],
            knots.clone(),
            knots,
            None,
        )
        .unwrap()
    }

    fn close(actual: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!(
                (a - b).abs() <= tol,
                "{a} differs from {b} by more than {tol}"
            );
        }
    }

    #[test]
    fn curve_batch_preserves_order_endpoints_and_empty_input() {
        let c = line();
        let us = [1., 0.25, 0., 0.25];
        let expected = [2., 0., 0.5, 0., 0., 0., 0.5, 0.];
        let mut out = [f64::NAN; 8];
        curve_batch_into(&c, &us, &mut out).unwrap();
        assert_eq!(out, expected);
        assert_eq!(curve_batch(&c, &us).unwrap(), expected);
        assert!(curve_batch(&c, &[]).unwrap().is_empty());
        assert_eq!(bounds(c.hull_aabb()), [0., 0., 2., 0.]);
    }

    #[test]
    fn curve_derivatives_are_sample_then_order_then_coordinate() {
        let c = line();
        assert_eq!(
            curve_ders_batch(&c, &[0.25, 1.], 2).unwrap(),
            [0.5, 0., 2., 0., 0., 0., 2., 0., 2., 0., 0., 0.]
        );
        assert!(curve_ders_batch(&c, &[0.], usize::MAX).is_err());
    }

    #[test]
    fn rational_arc_geometry_and_workspace_match_analytic_circle() {
        let c = make_nurbs_circle(&[0., 0.], &[1., 0.], &[0., 1.], 2., 0., FRAC_PI_2).unwrap();
        let us = [0., 0.5, 1.];
        let d = 2_f64.sqrt();
        close(
            &curve_batch(&c, &us).unwrap(),
            &[2., 0., d, d, 0., 2.],
            1e-14,
        );
        close(&c.tangent(0.).unwrap(), &[0., 1.], 1e-14);
        close(&c.curvature_batch(&us).unwrap(), &[0.5; 3], 1e-14);
        close(&[c.signed_curvature_2d(0.5).unwrap()], &[0.5], 1e-14);
        close(
            &[c.total_arc_length(1e-10).unwrap()],
            &[std::f64::consts::PI],
            1e-9,
        );
        let ders = curve_ders_batch(&c, &us, 2).unwrap();
        for (&u, block) in us.iter().zip(ders.chunks_exact(6)) {
            close(block, &c.eval_ders(u, 2).unwrap(), 1e-13);
        }
    }

    #[test]
    fn resampling_packs_parameters_before_points() {
        close(
            &resample(&line(), 3, 1e-10).unwrap(),
            &[0., 0.5, 1., 0., 0., 1., 0., 2., 0.],
            1e-10,
        );
        assert!(resample(&line(), 1, 1e-10).is_err());
        assert!(resample(&line(), usize::MAX, 1e-10).is_err());
    }

    #[test]
    fn curve_projection_preserves_batch_diagnostics() {
        let c = crate::WasmNurbsCurve(line());
        let p = c
            .project_point(&[0.5, 1.], Some(0.1), Some(20), None, None)
            .unwrap();
        assert!(p.converged());
        close(&[p.u(), p.distance()], &[0.25, 1.], 1e-12);
        let batch = c
            .project_points_batch(&[0.5, 1., 1.5, -2.], Some(vec![0.1, 0.9]))
            .unwrap();
        close(&batch.0.params, &[0.25, 0.75], 1e-12);
        close(&batch.0.points, &[0.5, 0., 1.5, 0.], 1e-12);
        close(&batch.0.distances, &[1., 2.], 1e-12);
        assert_eq!(batch.converged(), [1, 1]);
        assert_eq!(batch.iterations().len(), 2);
        assert!(c
            .0
            .project_points_batch(&[0., 0.], Some(&[]), None)
            .is_err());
    }

    #[test]
    fn paired_surface_samples_and_cartesian_grid_have_distinct_layouts() {
        let s = plane();
        let us = [0.25, 1.];
        let vs = [0., 0.5];
        let mut out = [f64::NAN; 6];
        surface_batch_into(&s, &us, &vs, &mut out).unwrap();
        assert_eq!(out, [0.25, 0., 0., 1., 0.5, 0.]);
        assert_eq!(s.eval_batch(&us, &vs).unwrap(), out);
        assert_eq!(
            surface_grid(&s, &us, &vs).unwrap(),
            [0.25, 0., 0., 0.25, 0.5, 0., 1., 0., 0., 1., 0.5, 0.]
        );
        assert_eq!(bounds(s.hull_aabb().unwrap()), [0., 0., 0., 1., 1., 0.]);
    }

    #[test]
    fn surface_derivatives_normals_and_curvature_on_plane() {
        let s = plane();
        assert_eq!(s.eval(0.5, 0.25).unwrap(), [0.5, 0.25, 0.]);
        assert_eq!(
            s.eval_ders(0.5, 0.25, 1).unwrap(),
            [0.5, 0.25, 0., 0., 1., 0., 1., 0., 0., 0., 0., 0.]
        );
        assert_eq!(
            s.normal_batch(&[0., 1.], &[1., 0.]).unwrap(),
            [0., 0., 1., 0., 0., 1.]
        );
        let k = s.curvature(0.5, 0.25).unwrap();
        assert!(!k.degenerate);
        assert_eq!(k.normal, [0., 0., 1.]);
        assert_eq!(
            [k.gaussian, k.mean, k.principal_min, k.principal_max],
            [0.; 4]
        );
    }

    #[test]
    fn both_meshes_have_aligned_attributes_and_triangle_indices() {
        let s = plane();
        for mesh in [
            s.tessellate_uniform(3, 4).unwrap(),
            s.tessellate_adaptive(1e-3, 4).unwrap(),
        ] {
            assert_eq!(mesh.dim, 3);
            let n = mesh.vertices.len() / mesh.dim;
            assert_eq!(mesh.vertices.len(), 3 * n);
            assert_eq!(mesh.normals.len(), 3 * n);
            assert_eq!(mesh.uvs.len(), 2 * n);
            assert!(!mesh.faces.is_empty());
            assert_eq!(mesh.faces.len() % 3, 0);
            assert!(mesh.faces.iter().all(|&i| (i as usize) < n));
            for (uv, p) in mesh.uvs.chunks_exact(2).zip(mesh.vertices.chunks_exact(3)) {
                close(p, &[uv[0], uv[1], 0.], 1e-14);
            }
        }
        assert!(s.tessellate_uniform(1, 3).is_err());
        assert!(s.tessellate_adaptive(f64::NAN, 3).is_err());
    }

    #[test]
    fn seeded_local_projection_preserves_options_and_clamps_to_boundary() {
        let s = plane();
        let opts =
            surface_options(Some(0.6), Some(0.2), Some(30), Some(1e-10), Some(1e-11)).unwrap();
        assert_eq!(opts.init_uv, Some((0.6, 0.2)));
        assert_eq!(
            (opts.max_iter, opts.point_tol, opts.cosine_tol),
            (30, 1e-10, 1e-11)
        );
        let p = s.project_point_local(&[1.3, 0.75, 0.4], opts).unwrap();
        assert!(p.converged);
        close(&[p.u, p.v, p.distance], &[1., 0.75, 0.5], 1e-10);
        close(&p.point, &[1., 0.75, 0.], 1e-10);
        assert!(surface_options(None, Some(0.), None, None, None).is_err());
        assert!(s.project_point_local(&[0.; 3], Default::default()).is_err());
    }

    #[test]
    fn basis_partition_derivatives_and_knot_pairs() {
        let k = crate::generate_uniform_knots(2, 3).unwrap();
        let span = crate::find_span(2, 2, 0.5, &k).unwrap();
        assert_eq!(span, 2);
        assert_eq!(
            crate::basis_funs(span, 0.5, 2, &k).unwrap(),
            [0.25, 0.5, 0.25]
        );
        assert_eq!(
            crate::ders_basis_funs(span, 0.5, 2, 2, &k).unwrap(),
            [0.25, 0.5, 0.25, -1., 0., 1., 2., -4., 2.]
        );
        assert_eq!(crate::greville_abscissae(2, &k).unwrap(), [0., 0.5, 1.]);
        assert_eq!(knot_pairs(&k).unwrap(), [0., 3., 1., 3.]);
        assert!(generate_uniform(3, 3).is_err());
        assert!(knot_pairs(&[1., 0.]).is_err());
    }

    #[test]
    fn wrong_output_lengths_leave_buffers_untouched() {
        for len in [1, 3] {
            let mut out = vec![42.; len];
            assert!(curve_batch_into(&line(), &[0.], &mut out).is_err());
            assert_eq!(out, vec![42.; len]);
        }
        for len in [2, 4] {
            let mut out = vec![42.; len];
            assert!(surface_batch_into(&plane(), &[0.], &[0.], &mut out).is_err());
            assert_eq!(out, vec![42.; len]);
        }
        assert!(surface_batch_into(&plane(), &[0.], &[], &mut [0.; 3]).is_err());
        assert!(output_len(usize::MAX, 2).is_err());
    }

    #[test]
    fn invalid_geometry_and_nonfinite_parameters_are_rejected() {
        assert!(
            NurbsCurve::new(1, 2, vec![0.; 4], vec![0., 0., 1., 1.], Some(vec![1., 0.])).is_err()
        );
        assert!(NurbsSurface::new(
            1,
            1,
            2,
            2,
            3,
            vec![0.; 11],
            vec![0., 0., 1., 1.],
            vec![0., 0., 1., 1.],
            None
        )
        .is_err());
        assert!(curve_batch(&line(), &[f64::NAN]).is_err());
        assert!(curve_ders_batch(&line(), &[f64::INFINITY], 1).is_err());
        assert!(surface_grid(&plane(), &[0.], &[f64::NAN]).is_err());
    }
}

#[cfg(test)]
#[test]
fn native_reference_fixture() -> Result<(), NurbsError> {
    use rtgeomdl_core as core;
    let k = core::generate_uniform(2, 3)?;
    let c = NurbsCurve::new(
        2,
        3,
        vec![0., 0., 0., 1., 2., 1., 2., 0., 1.],
        k.clone(),
        Some(vec![1., 0.75, 1.]),
    )?;
    let planar = NurbsCurve::new(2, 2, vec![0., 0., 1., 2., 2., 0.], k.clone(), None)?;
    let circle = core::make_nurbs_circle(
        &[0.; 3],
        &[1., 0., 0.],
        &[0., 1., 0.],
        2.,
        0.,
        std::f64::consts::FRAC_PI_2,
    )?;
    let linear = core::generate_uniform(1, 2)?;
    let s = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![0., 0., 0., 0., 1., 0., 1., 0., 0., 1., 1., 1.],
        linear.clone(),
        linear,
        Some(vec![1., 1., 1., 1.25]),
    )?;
    let (u, v) = (0.375, 0.625);
    let us = [0., u, 1.];
    let vs = [1., v, 0.];
    let target = [0.4, 0.6, 0.3];
    let span = core::find_span(2, 2, u, &k)?;
    let mut fields = Vec::new();
    macro_rules! record {
        ($name:expr, $value:expr) => {
            fields.push(format!("  {:?}: {:?}", $name, $value))
        };
    }
    record!("span", span);
    record!("basis", core::basis_funs(span, u, 2, &k)?);
    record!("ders", core::ders_basis_funs(span, u, 2, 2, &k)?);
    let knots = core::generate_uniform(2, 5)?;
    record!("knots", knots);
    record!("greville", core::greville_abscissae(2, &knots)?);
    record!("pairs", knot_pairs(&knots)?);
    record!("circle", circle.eval(u)?);
    record!("signed", planar.signed_curvature_2d(u)?);
    record!("curve", c.eval(u)?);
    record!("curveBatch", curve_batch(&c, &us)?);
    record!("curveDers", c.eval_ders(u, 2)?);
    record!("tangent", c.tangent(u)?);
    record!("curvature", c.curvature(u)?);
    record!("arc", c.arc_length(u, v, 1e-9)?);
    record!("total", c.total_arc_length(1e-9)?);
    record!("resample", resample(&c, 4, 1e-9)?);
    record!("bounds", bounds(c.hull_aabb()));
    let p = c.project_point(&target, None, None)?;
    record!("projection", [p.u, p.distance]);
    record!("point", p.point);
    record!("iterations", p.iterations);
    record!("converged", p.converged);
    let batch = c.project_points_batch(&[0.4, 0.6, 0.3, 2., 0., 1.], None, None)?;
    record!("params", batch.params);
    record!("points", batch.points);
    record!("distances", batch.distances);
    record!("batchIterations", batch.iterations);
    record!("batchConverged", batch.converged);
    record!("surface", s.eval(u, v)?);
    record!("surfaceBatch", s.eval_batch(&us, &vs)?);
    record!("grid", s.eval_grid(&us, &vs)?);
    record!("surfaceDers", s.eval_ders(u, v, 2)?);
    record!("normal", s.normal(u, v)?);
    record!("normalBatch", s.normal_batch(&us, &vs)?);
    let curv = s.curvature(u, v)?;
    record!(
        "surfaceCurvature",
        [
            curv.gaussian,
            curv.mean,
            curv.principal_min,
            curv.principal_max
        ]
    );
    record!("degenerate", curv.degenerate);
    record!("curvatureNormal", curv.normal);
    for (name, m) in [
        ("uniform", s.tessellate_uniform(3, 3)?),
        ("adaptive", s.tessellate_adaptive(0.01, 2)?),
    ] {
        record!(format!("{name}Vertices"), m.vertices);
        record!(format!("{name}Normals"), m.normals);
        record!(format!("{name}Uvs"), m.uvs);
        record!(format!("{name}Faces"), m.faces);
    }
    let options = surface_options(Some(u), Some(v), None, None, None)?;
    for (name, p) in [
        ("global", s.project_point(&target, None)?),
        ("local", s.project_point_local(&target, options)?),
    ] {
        record!(name, [p.u, p.v, p.distance]);
        record!(format!("{name}Point"), p.point);
        record!(format!("{name}Iterations"), p.iterations);
        record!(format!("{name}Converged"), p.converged);
    }
    let actual = format!("{{\n{}\n}}\n", fields.join(",\n"));
    let expected = include_str!("../tests/reference_fixture.json");
    let tokens = |text: &'static str| text.split([' ', ',', '[', ']', '\n']);
    let mut reference = tokens(expected);
    for value in actual.split([' ', ',', '[', ']', '\n']) {
        let saved = reference.next().unwrap();
        if value != saved {
            assert!(
                (value.parse::<f64>().unwrap() - saved.parse::<f64>().unwrap()).abs() <= 1e-15,
                "{value} != {saved}"
            );
        }
    }
    assert_eq!(reference.next(), None);
    Ok(())
}
