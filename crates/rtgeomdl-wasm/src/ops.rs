#![forbid(unsafe_code)]

use rtgeomdl_core::{
    unique_knots_and_mults, Aabb, DerivWorkspace, EvalWorkspace, FitOptions, NurbsCurve,
    NurbsError, NurbsSurface, ParamMethod, ProjectionOptions, Side, SurfaceProjectionOptions,
};

pub fn bounds(mut aabb: Aabb) -> Vec<f64> {
    aabb.min.extend(aabb.max);
    aabb.min
}

const CAPACITY_ERROR: NurbsError = NurbsError::InvalidRange {
    reason: "buffer exceeds wasm32 addressable memory",
};

const MAX_LIVE_BYTES: usize = 1 << 30;

#[derive(Clone, Copy)]
struct MemoryBudget {
    remaining: usize,
}

impl MemoryBudget {
    fn charge(&mut self, count: usize, bytes_each: usize) -> Result<(), NurbsError> {
        let bytes = count.checked_mul(bytes_each).ok_or(CAPACITY_ERROR)?;
        self.remaining = self.remaining.checked_sub(bytes).ok_or(CAPACITY_ERROR)?;
        Ok(())
    }

    fn doubles(&mut self, len: usize, copies: usize) -> Result<(), NurbsError> {
        self.charge(
            len,
            copies.checked_mul(size_of::<f64>()).ok_or(CAPACITY_ERROR)?,
        )
    }

    fn basis(&mut self, degree: usize, order: usize) -> Result<(), NurbsError> {
        let stride = width(degree)?;
        self.doubles(output_len(stride, stride)?, 2)?;
        self.doubles(stride, 6)?;
        self.doubles(output_len(stride, width(order.min(degree))?)?, 1)
    }
}

const WASM_BUDGET: MemoryBudget = MemoryBudget {
    remaining: MAX_LIVE_BYTES,
};

fn reserved<T>(len: usize) -> Result<Vec<T>, NurbsError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| CAPACITY_ERROR)?;
    Ok(buf)
}

fn zeros(len: usize) -> Result<Vec<f64>, NurbsError> {
    let mut buf = reserved(len)?;
    buf.resize(len, 0.);
    Ok(buf)
}

pub fn parse_usize_arg(value: f64) -> Result<usize, NurbsError> {
    if !value.is_finite()
        || value < 0.
        || value.fract() != 0.
        || value > u32::MAX as f64
        || value > usize::MAX as f64
    {
        return Err(NurbsError::InvalidParameters {
            reason: "expected an unsigned 32-bit integer",
        });
    }
    Ok(value as usize)
}

fn buffer_len<T>(count: usize, stride: usize) -> Result<usize, NurbsError> {
    count
        .checked_mul(stride)
        .filter(|&len| len <= i32::MAX as usize / size_of::<T>())
        .ok_or(CAPACITY_ERROR)
}

pub fn output_len(count: usize, stride: usize) -> Result<usize, NurbsError> {
    buffer_len::<f64>(count, stride)
}

pub fn width(value: usize) -> Result<usize, NurbsError> {
    value.checked_add(1).ok_or(CAPACITY_ERROR)
}

pub fn basis_scratch(degree: usize, order: usize) -> Result<(), NurbsError> {
    if order > 1024 {
        return Err(NurbsError::InvalidRange {
            reason: "basis derivative order must be <= 1024",
        });
    }
    let stride = width(degree)?;
    output_len(stride, stride)?;
    output_len(width(order)?, stride)?;
    Ok(())
}

pub fn curve_stride(curve: &NurbsCurve, order: usize) -> Result<usize, NurbsError> {
    basis_scratch(curve.degree(), order)?;
    output_len(width(order)?, curve.dim())
}

pub fn surface_stride(surface: &NurbsSurface, order: usize) -> Result<usize, NurbsError> {
    if order > 256 {
        return Err(NurbsError::InvalidRange {
            reason: "surface derivative order must be <= 256",
        });
    }
    basis_scratch(surface.degree_u(), order)?;
    basis_scratch(surface.degree_v(), order)?;
    let rows = width(order)?;
    output_len(output_len(rows, rows)?, surface.dim())
}

fn validate_knots(knots: &[f64]) -> Result<(), NurbsError> {
    if knots.len() < 2
        || !knots.iter().all(|k| k.is_finite())
        || !knots.is_sorted()
        || knots[0] == knots[knots.len() - 1]
    {
        return Err(NurbsError::InvalidParameters {
            reason: "expected finite nondecreasing knots with a nonempty domain",
        });
    }
    Ok(())
}

pub fn validate_knot_vector(knots: &[f64], degree: usize) -> Result<usize, NurbsError> {
    validate_knots(knots)?;
    if degree >= knots.len() / 2
        || knots[degree] >= knots[knots.len() - 1 - degree]
        || knots
            .chunk_by(|a, b| a == b)
            .any(|run| run.len() > degree + 1)
    {
        return Err(NurbsError::InvalidParameters {
            reason: "invalid knot length, domain or multiplicity for degree",
        });
    }
    Ok(knots.len() - degree - 2)
}

pub fn validate_basis(knots: &[f64], degree: usize, span: usize, u: f64) -> Result<(), NurbsError> {
    let n = validate_knot_vector(knots, degree)?;
    if !u.is_finite()
        || span < degree
        || span > n
        || knots[span] == knots[span + 1]
        || !(knots[span]..=knots[span + 1]).contains(&u)
    {
        return Err(NurbsError::InvalidParameters {
            reason: "expected a finite parameter in a nonempty domain span",
        });
    }
    let stride = width(degree)?;
    output_len(1, stride)?;
    let reciprocals = degree.checked_mul(stride).ok_or(CAPACITY_ERROR)? / 2;
    output_len(1, reciprocals)?;
    Ok(())
}

pub fn basis_values(
    span: usize,
    u: f64,
    degree: usize,
    order: Option<usize>,
    knots: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    validate_basis(knots, degree, span, u)?;
    if let Some(order) = order {
        basis_scratch(degree, order)?;
        rtgeomdl_core::ders_basis_funs(span, u, degree, order, knots)
    } else {
        rtgeomdl_core::basis_funs(span, u, degree, knots)
    }
}

pub fn knot_pairs(knots: &[f64]) -> Result<Vec<f64>, NurbsError> {
    validate_knots(knots)?;
    let runs = knots.chunk_by(|a, b| a == b).count();
    buffer_len::<(f64, usize)>(runs.next_power_of_two(), 1)?;
    output_len(runs, 2)?;
    Ok(unique_knots_and_mults(knots)?
        .into_iter()
        .flat_map(|(k, m)| [k, m as f64])
        .collect())
}

pub fn grid_size(surface: &NurbsSurface, nu: usize, nv: usize) -> Result<(), NurbsError> {
    if nu == 0 || nv == 0 {
        return Ok(());
    }
    output_len(output_len(nu, nv)?, surface.dim())?;
    grid_scratch(surface, nu, nv)
}

fn grid_scratch(surface: &NurbsSurface, nu: usize, nv: usize) -> Result<(), NurbsError> {
    let rows = output_len(nu, surface.degree_u() + 1)?.min(surface.num_ctrlpts_u());
    output_len(nv, surface.degree_v() + 1)?;
    let components = surface.dim() + usize::from(surface.is_rational());
    const GRID_V_TILE: usize = 64;
    output_len(output_len(rows, components)?, nv.min(GRID_V_TILE))?;
    Ok(())
}

fn domain_spans(knots: &[f64], degree: usize) -> usize {
    knots[degree..knots.len() - degree]
        .windows(2)
        .filter(|w| w[0] < w[1])
        .count()
}

pub fn curve_geometry(
    curve: &NurbsCurve,
    order: usize,
    projection: bool,
) -> Result<(), NurbsError> {
    curve_stride(curve, order)?;
    let degree = curve.degree();
    let spans = domain_spans(curve.knots(), degree);
    const PREPARED_MAX_DEGREE: usize = 32;
    let components = curve.dim() + usize::from(curve.is_rational());
    output_len(curve.num_ctrlpts(), components)?;
    if curve.is_clamped() && (degree <= PREPARED_MAX_DEGREE || projection) {
        output_len(
            output_len(spans.next_power_of_two(), degree + 1)?,
            components,
        )?;
    }
    if degree <= PREPARED_MAX_DEGREE && curve.is_clamped() {
        let coefficients = (0..=order.min(degree)).map(|k| degree + 1 - k).sum();
        output_len(output_len(spans, coefficients)?, components)?;
    }
    if projection {
        const MAX_SAMPLES_PER_SPAN: usize = 64;
        output_len(output_len(spans, MAX_SAMPLES_PER_SPAN)?, curve.dim())?;
    }
    Ok(())
}

pub fn projection_grid(surface: &NurbsSurface) -> Result<(), NurbsError> {
    let samples = |knots: &[f64], degree: usize| {
        width(output_len(
            domain_spans(knots, degree),
            (degree + 2).max(4),
        )?)
    };
    grid_size(
        surface,
        samples(surface.knots_u(), surface.degree_u())?,
        samples(surface.knots_v(), surface.degree_v())?,
    )
}

pub fn mesh_size(
    surface: &NurbsSurface,
    uniform: Option<(usize, usize)>,
    depth: usize,
) -> Result<(), NurbsError> {
    const MAX_VERTICES: usize = 16_777_216;
    let axis = |knots: &[f64], degree: usize, count: Option<usize>| {
        output_len(knots.len().next_power_of_two(), 2)?;
        let breaks = knots
            .chunk_by(|a, b| a == b)
            .filter(|run| {
                run.len() > degree
                    && run[0] > knots[degree]
                    && run[0] < knots[knots.len() - 1 - degree]
            })
            .count();
        let base = count.unwrap_or_else(|| 2 * domain_spans(knots, degree) + 1);
        let initial = base.saturating_add(2 * breaks);
        let refined = initial
            .saturating_sub(1)
            .saturating_mul(1 << depth.min(12))
            .saturating_add(1);
        Ok::<_, NurbsError>((initial, refined.min(MAX_VERTICES / 2)))
    };
    let (u, um) = axis(surface.knots_u(), surface.degree_u(), uniform.map(|x| x.0))?;
    let (v, vm) = axis(surface.knots_v(), surface.degree_v(), uniform.map(|x| x.1))?;
    grid_size(surface, u, v)?;
    let max_vertices = um.saturating_mul(vm).min(MAX_VERTICES);
    output_len(max_vertices, 3)?;
    buffer_len::<u32>(max_vertices, 6)?;
    grid_scratch(surface, um, vm)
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
    let stride = curve_stride(curve, order)?;
    let len = output_len(us.len(), stride)?;
    let mut workspace = DerivWorkspace::new(curve, order)?;
    let mut out = vec![0.; len];
    for (&u, block) in us.iter().zip(out.chunks_exact_mut(stride)) {
        workspace.eval_ders_into(u, order, Side::Right, block)?;
    }
    Ok(out)
}

pub fn surface_batch(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    output_len(us.len(), surface.dim())?;
    surface.eval_batch(us, vs)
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
    grid_size(surface, us.len(), vs.len())?;
    surface.eval_grid(us, vs)
}

fn fit_surface_size(
    [nu, nv]: [usize; 2],
    dim: usize,
    [pu, pv]: [usize; 2],
    [cu, cv]: [usize; 2],
    smoothing: bool,
) -> Result<(), NurbsError> {
    let mut shared = WASM_BUDGET;
    let points = output_len(nu, nv)?;
    let grid = output_len(points, dim)?;
    let intermediate = output_len(output_len(cu, nv)?, dim)?;
    let net = output_len(output_len(cu, cv)?, dim)?;
    shared.doubles(grid, 3)?;
    shared.doubles(points, 1)?;
    shared.doubles(intermediate, 2)?;
    shared.doubles(net, 2)?;
    for (samples, degree, controls) in [(nu, pu, cu), (nv, pv, cv)] {
        shared.basis(degree, 2)?;
        shared.doubles(samples, 4)?;
        shared.doubles(controls, 2)?;
        shared.doubles(output_len(samples, width(degree)?)?, 1)?;
    }
    for (samples, degree, controls, rhs) in [(nu, pu, cu, nv), (nv, pv, cv, cu)] {
        let mut axis = shared;
        let band = output_len(controls, width(2 * degree)?)?;
        axis.doubles(band, 4)?;
        let mut rows = samples;
        if smoothing && degree > 1 {
            let order = degree - 1;
            let nodes = order.div_ceil(16) * order.min(16);
            let fairness = output_len(controls.saturating_sub(degree), nodes)?;
            let bands = output_len(fairness, width(degree)?)?;
            axis.doubles(bands.next_power_of_two(), 1)?;
            axis.doubles(fairness.next_power_of_two(), 1)?;
            axis.doubles(output_len(fairness, controls)?, 1)?;
            rows = rows.checked_add(fairness).ok_or(CAPACITY_ERROR)?;
        }
        let padded_rows = rows.checked_next_multiple_of(16).ok_or(CAPACITY_ERROR)?;
        let rhs_cols = output_len(rhs, dim)?;
        let augmented = output_len(rows, controls)?;
        let faer_matrix = output_len(padded_rows, controls)?;
        let padded_rhs = output_len(padded_rows, rhs_cols)?;
        axis.doubles(augmented, 1)?;
        axis.doubles(faer_matrix, 3)?;
        axis.doubles(padded_rhs, 5)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn approximate_surface_op(
    points: &[f64],
    samples: [usize; 2],
    dim: usize,
    degrees: [usize; 2],
    controls: [usize; 2],
    method: Option<&str>,
    pin_endpoints: Option<bool>,
    smoothing_lambda: Option<f64>,
) -> Result<NurbsSurface, NurbsError> {
    let param_method = match method.unwrap_or("chord").to_ascii_lowercase().as_str() {
        "uniform" => ParamMethod::Uniform,
        "chord" | "chord_length" | "chordlength" => ParamMethod::ChordLength,
        "centripetal" => ParamMethod::Centripetal,
        _ => {
            return Err(NurbsError::InvalidParameters {
                reason: "expected uniform, chord or centripetal parameterization",
            })
        }
    };
    let options = FitOptions {
        param_method,
        pin_endpoints: pin_endpoints.unwrap_or(true),
        smoothing_lambda: smoothing_lambda.unwrap_or(0.),
        ..FitOptions::default()
    };
    fit_surface_size(
        samples,
        dim,
        degrees,
        controls,
        options.smoothing_lambda > 0.,
    )?;
    Ok(rtgeomdl_core::approximate_surface(
        points,
        samples[0],
        samples[1],
        dim,
        degrees[0],
        degrees[1],
        controls[0],
        controls[1],
        &options,
    )?
    .surface)
}

fn paired_count(us: &[f64], vs: &[f64]) -> Result<usize, NurbsError> {
    if us.len() != vs.len() {
        return Err(NurbsError::InvalidParameters {
            reason: "u and v parameter slices must have equal length",
        });
    }
    Ok(us.len())
}

fn grid_count(surface: &NurbsSurface, us: &[f64], vs: &[f64]) -> Result<usize, NurbsError> {
    for (params, (start, end)) in [(us, surface.domain_u()), (vs, surface.domain_v())] {
        for &u in params {
            if !u.is_finite() || !(start..=end).contains(&u) {
                return Err(NurbsError::ParameterOutOfDomain { u, start, end });
            }
        }
    }
    output_len(us.len(), vs.len())
}

fn surface_budget(
    surface: &NurbsSurface,
    [nu, nv]: [usize; 2],
    order: usize,
) -> Result<MemoryBudget, NurbsError> {
    let mut budget = WASM_BUDGET;
    for len in [
        nu,
        nv,
        surface.ctrlpts().len(),
        surface.knots_u().len(),
        surface.knots_v().len(),
        surface.weights().map_or(0, <[f64]>::len),
    ] {
        budget.doubles(len, 1)?;
    }
    budget.basis(surface.degree_u(), order)?;
    budget.basis(surface.degree_v(), order)?;
    let q = width(surface.degree_v())?;
    budget.doubles(output_len(q, surface.dim())?, 1)?;
    if surface.is_rational() {
        let cells = output_len(width(order)?, width(order)?)?;
        let ad_buf = output_len(cells, surface.dim())?;
        let homog_ders = output_len(cells, width(surface.dim())?)?;
        budget.doubles(q, 1)?;
        budget.doubles(ad_buf, 1)?;
        budget.doubles(cells, 1)?;
        budget.doubles(homog_ders, 1)?;
    }
    Ok(budget)
}

fn ders_size(
    surface: &NurbsSurface,
    inputs: [usize; 2],
    count: usize,
    order: usize,
    grid: bool,
) -> Result<(usize, usize), NurbsError> {
    let stride = surface_stride(surface, order)?;
    let len = output_len(count, stride)?;
    if count > 0 {
        let mut budget = surface_budget(surface, inputs, order)?;
        budget.doubles(len, 1)?;
        if grid {
            budget.doubles(count, 2)?;
        }
    }
    Ok((len, stride))
}

pub fn surface_ders_batch(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    order: usize,
) -> Result<Vec<f64>, NurbsError> {
    let (len, _) = ders_size(
        surface,
        [us.len(), vs.len()],
        paired_count(us, vs)?,
        order,
        false,
    )?;
    let mut out = zeros(len)?;
    surface.eval_ders_batch_into(us, vs, order, &mut out)?;
    Ok(out)
}

pub fn surface_ders_grid(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    order: usize,
) -> Result<Vec<f64>, NurbsError> {
    let count = grid_count(surface, us, vs)?;
    let (len, stride) = ders_size(surface, [us.len(), vs.len()], count, order, true)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = zeros(len)?;
    let mut row_us = zeros(vs.len())?;
    for (&u, row) in us.iter().zip(out.chunks_exact_mut(vs.len() * stride)) {
        row_us.fill(u);
        surface.eval_ders_batch_into(&row_us, vs, order, row)?;
    }
    Ok(out)
}

pub struct SurfaceCurvatureBatch {
    pub gaussian: Vec<f64>,
    pub mean: Vec<f64>,
    pub principal_min: Vec<f64>,
    pub principal_max: Vec<f64>,
    pub normals: Vec<f64>,
    pub degenerate: Vec<u32>,
}

fn curvature_size(
    surface: &NurbsSurface,
    inputs: [usize; 2],
    count: usize,
) -> Result<usize, NurbsError> {
    let stride = surface_stride(surface, 2)?;
    let normals_len = output_len(count, 3)?;
    buffer_len::<u32>(count, 1)?;
    let mut budget = surface_budget(surface, inputs, 2)?;
    budget.doubles(stride, 1)?;
    budget.charge(count, 7 * size_of::<f64>() + size_of::<u32>())?;
    Ok(normals_len)
}

fn collect_curvature(
    surface: &NurbsSurface,
    inputs: [usize; 2],
    count: usize,
    pairs: impl Iterator<Item = (f64, f64)>,
) -> Result<SurfaceCurvatureBatch, NurbsError> {
    if surface.dim() != 3 {
        return Err(NurbsError::InvalidDimension { dim: surface.dim() });
    }
    let normals_len = curvature_size(surface, inputs, count)?;
    let mut out = SurfaceCurvatureBatch {
        gaussian: reserved(count)?,
        mean: reserved(count)?,
        principal_min: reserved(count)?,
        principal_max: reserved(count)?,
        normals: reserved(normals_len)?,
        degenerate: reserved(count)?,
    };
    for (u, v) in pairs {
        let k = surface.curvature(u, v)?;
        out.gaussian.push(k.gaussian);
        out.mean.push(k.mean);
        out.principal_min.push(k.principal_min);
        out.principal_max.push(k.principal_max);
        out.normals.extend(k.normal);
        out.degenerate.push(u32::from(k.degenerate));
    }
    Ok(out)
}

pub fn surface_curvature_batch(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
) -> Result<SurfaceCurvatureBatch, NurbsError> {
    collect_curvature(
        surface,
        [us.len(), vs.len()],
        paired_count(us, vs)?,
        us.iter().copied().zip(vs.iter().copied()),
    )
}

pub fn surface_curvature_grid(
    surface: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
) -> Result<SurfaceCurvatureBatch, NurbsError> {
    let pairs = us.iter().flat_map(|&u| vs.iter().map(move |&v| (u, v)));
    collect_curvature(
        surface,
        [us.len(), vs.len()],
        grid_count(surface, us, vs)?,
        pairs,
    )
}

pub fn resample(curve: &NurbsCurve, count: usize, tol: f64) -> Result<Vec<f64>, NurbsError> {
    output_len(count, curve.dim() + 1)?;
    curve_geometry(curve, 1, false)?;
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
        let p =
            c.0.project_point(
                &[0.5, 1.],
                Some(0.1),
                Some(curve_options(Some(20), None, None)),
            )
            .unwrap();
        assert!(p.converged);
        close(&[p.u, p.distance], &[0.25, 1.], 1e-12);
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
        let k = generate_uniform(2, 3).unwrap();
        assert_eq!(validate_knot_vector(&k, 2).unwrap(), 2);
        let span = rtgeomdl_core::find_span(2, 2, 0.5, &k).unwrap();
        assert_eq!(span, 2);
        assert_eq!(
            basis_values(span, 0.5, 2, None, &k).unwrap(),
            [0.25, 0.5, 0.25]
        );
        assert_eq!(
            basis_values(span, 0.5, 2, Some(2), &k).unwrap(),
            [0.25, 0.5, 0.25, -1., 0., 1., 2., -4., 2.]
        );
        assert_eq!(
            rtgeomdl_core::greville_abscissae(2, &k).unwrap(),
            [0., 0.5, 1.]
        );
        assert_eq!(knot_pairs(&k).unwrap(), [0., 3., 1., 3.]);
        assert!(generate_uniform(3, 3).is_err());
        assert!(knot_pairs(&[1., 0.]).is_err());
    }

    #[test]
    fn surface_batches_match_scalar_samples_in_cartesian_order() {
        let s = plane();
        let us = [1., 0.25];
        let vs = [0., 0.5, 1.];
        let ders = surface_ders_grid(&s, &us, &vs, 2).unwrap();
        let curvature = surface_curvature_grid(&s, &us, &vs).unwrap();
        assert_eq!(curvature.degenerate, [0; 6]);
        assert_eq!(curvature.gaussian, [0.; 6]);
        for (i, block) in ders.chunks_exact(27).enumerate() {
            let (u, v) = (us[i / 3], vs[i % 3]);
            assert_eq!(block, s.eval_ders(u, v, 2).unwrap());
            assert_eq!(&curvature.normals[i * 3..i * 3 + 3], &[0., 0., 1.]);
        }
        assert_eq!(
            surface_ders_batch(&s, &us, &vs[..2], 0).unwrap(),
            [1., 0., 0., 0.25, 0.5, 0.]
        );
        assert_eq!(
            surface_curvature_batch(&s, &us, &vs[..2]).unwrap().mean,
            [0.; 2]
        );
    }

    #[test]
    fn surface_batches_validate_even_when_empty() {
        let s = plane();
        assert!(surface_ders_batch(&s, &[], &[0.], 1).is_err());
        assert!(surface_curvature_batch(&s, &[0.], &[]).is_err());
        assert!(surface_ders_grid(&s, &[], &[], 257).is_err());
        assert!(surface_ders_grid(&s, &[0.], &[], 2).unwrap().is_empty());
        assert!(surface_curvature_grid(&s, &[], &[0.])
            .unwrap()
            .normals
            .is_empty());
        for x in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            for (us, vs) in [(&[x][..], &[][..]), (&[][..], &[x][..])] {
                assert!(surface_ders_grid(&s, us, vs, 1).is_err());
                assert!(surface_curvature_grid(&s, us, vs).is_err());
            }
        }
    }

    #[test]
    fn wasm32_live_budget_is_inclusive_and_checked() {
        let mut budget = WASM_BUDGET;
        budget.doubles(1 << 26, 2).unwrap();
        assert!(budget.charge(1, 1).is_err());
        let mut budget = WASM_BUDGET;
        assert!(budget.charge(usize::MAX, 2).is_err());
        assert!(reserved::<f64>(usize::MAX).is_err());
    }

    #[test]
    fn wasm32_fit_counts_simultaneous_qr_buffers_on_either_axis() {
        for n in [3200, 9300] {
            assert!(fit_surface_size([n, 2], 3, [3, 1], [n, 2], true).is_err());
            assert!(fit_surface_size([2, n], 3, [1, 3], [2, n], true).is_err());
        }
        assert!(fit_surface_size([33, 25], 3, [3, 3], [9, 7], true).is_ok());
    }

    #[test]
    fn wasm32_curvature_counts_inputs_and_all_outputs() {
        let s = plane();
        assert!(curvature_size(&s, [8460; 2], 8460 * 8460).is_err());
        for n in [15_000_000, 57_000_000] {
            assert!(curvature_size(&s, [n; 2], n).is_err());
        }
        assert!(curvature_size(&s, [16384; 2], 16384).is_ok());
    }

    #[test]
    fn wasm32_derivatives_count_rational_scratch_and_grid_staging() {
        let knots = vec![0., 0., 1., 1.];
        for dim in [800, 4095] {
            let s = NurbsSurface::new(
                1,
                1,
                2,
                2,
                dim,
                vec![0.; 4 * dim],
                knots.clone(),
                knots.clone(),
                Some(vec![1., 1., 1., 2.]),
            )
            .unwrap();
            for grid in [false, true] {
                assert!(ders_size(&s, [1, 1], 1, 255, grid).is_err());
                assert!(ders_size(&s, [1, 1], 1, 2, grid).is_ok());
            }
        }
        assert!(ders_size(&plane(), [6000, 5000], 30_000_000, 0, true).is_err());
    }

    #[test]
    fn surface_fit_checks_dense_banded_and_augmented_sizes() {
        let n = 16384;
        assert!(fit_surface_size([n, n], 3, [1, 1], [2, 2], false).is_err());
        assert!(fit_surface_size([2, n], 3, [1, 1], [2, n], false).is_err());
        assert!(fit_surface_size([12000, 2], 3, [11500, 1], [12000, 2], false).is_err());
        assert!(fit_surface_size([3000, 2], 3, [3, 1], [3000, 2], false).is_ok());
        assert!(fit_surface_size([10000, 2], 3, [3, 1], [10000, 2], false).is_err());
        assert!(fit_surface_size([10000, 2], 3, [3, 1], [10000, 2], true).is_err());
        assert!(fit_surface_size([1000, 40000], 3, [3, 1], [1000, 2], true).is_err());
        assert!(fit_surface_size([2, 2], 3, [usize::MAX, 1], [2, 2], true).is_err());
    }

    #[test]
    fn wasm32_capacity_checks_precede_output_and_scratch_allocations() {
        let n = 16384;
        let samples = vec![0.; n];
        let k = vec![0., 0., 1., 1.];
        let s = NurbsSurface::new(1, 1, 2, 2, n, vec![0.; 4 * n], k.clone(), k, None).unwrap();
        assert!(surface_batch(&s, &samples, &samples).is_err());
        assert!(surface_ders_batch(&plane(), &samples, &samples, 127).is_err());
        assert!(surface_ders_grid(&plane(), &samples, &samples, 0).is_err());
        assert!(surface_curvature_grid(&plane(), &samples, &samples).is_err());
        assert!(surface_curvature_grid(&plane(), &samples, &samples[..n / 2]).is_err());
        assert!(surface_curvature_grid(&plane(), &samples, &samples[..5000]).is_err());
        assert_eq!(s.eval(0.5, 0.5).unwrap(), samples);
        assert!(surface_stride(&s, 127).is_err());
        assert!(grid_size(&s, n, 1).is_err());
        assert!(mesh_size(&plane(), Some((n, n)), 0).is_err());
        let mut knots = vec![0.; 2 * n + 2];
        knots[n + 1..].fill(1.);
        assert!(basis_values(n, 0.5, n, Some(1), &knots).is_err());
        assert!(basis_scratch(n - 1, 0).is_err());
        assert!(basis_scratch(n - 2, 1).is_ok());
        assert!(basis_scratch(1, usize::MAX).is_err());
        assert!(curve_ders_batch(&line(), &vec![0.; 8 * n], 1023).is_err());
        assert!(output_len(n * n - 1, 1).is_ok());
        assert!(output_len(n * n, 1).is_err());
    }

    #[test]
    fn numeric_arguments_are_exact_unsigned_wasm32_integers() {
        for invalid in [
            1.8,
            2.9,
            -1.,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            4294967298.,
        ] {
            assert!(parse_usize_arg(invalid).is_err());
        }
        assert_eq!(parse_usize_arg(0.).unwrap(), 0);
        assert_eq!(parse_usize_arg(u32::MAX as f64).unwrap(), u32::MAX as usize);
        assert_eq!(curve_ders_batch(&line(), &[0.], 0).unwrap(), [0., 0.]);
        assert!(plane().tessellate_adaptive(0.01, 0).is_ok());
        let opts = surface_options(Some(0.), Some(0.), None, None, None).unwrap();
        assert_eq!(opts.init_uv, Some((0., 0.)));
    }

    #[test]
    fn basis_requires_a_finite_parameter_in_a_nonempty_span() {
        let k = [0., 0., 1., 1.];
        for u in [f64::NAN, f64::INFINITY, 2., -f64::EPSILON] {
            for order in [None, Some(1)] {
                assert!(basis_values(1, u, 1, order, &k).is_err());
            }
        }
        for bad in [[0., 0., f64::NAN, 1.], [0., 0., 1., 0.], [0.; 4]] {
            assert!(basis_values(1, 0.25, 1, None, &bad).is_err());
            assert!(knot_pairs(&bad).is_err());
        }
        assert!(validate_knot_vector(&k, usize::MAX).is_err());
        assert!(validate_basis(&k, 1, usize::MAX, 0.).is_err());
        let repeated = [0., 0., 0.5, 0.5, 1., 1.];
        assert!(validate_basis(&repeated, 1, 2, 0.5).is_err());
        for (span, u) in [(1, 0.), (1, 0.5), (3, 0.5), (3, 1.)] {
            let d = basis_values(span, u, 1, Some(1), &repeated).unwrap();
            assert_eq!(d[0] + d[1], 1.);
            assert_eq!(d[2] + d[3], 0.);
        }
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
    record!("surfaceDersBatch", surface_ders_batch(&s, &us, &vs, 2)?);
    record!("surfaceDersGrid", surface_ders_grid(&s, &us, &vs[..2], 2)?);
    let collapsed = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![0.; 12],
        s.knots_u().to_vec(),
        s.knots_v().to_vec(),
        None,
    )?;
    for (name, batch) in [
        ("curvatureBatch", surface_curvature_batch(&s, &us, &vs)?),
        ("curvatureGrid", surface_curvature_grid(&s, &us, &vs[..2])?),
        (
            "collapsed",
            surface_curvature_batch(&collapsed, &[u], &[v])?,
        ),
    ] {
        record!(format!("{name}Count"), batch.gaussian.len());
        record!(format!("{name}Gaussian"), batch.gaussian);
        record!(format!("{name}Mean"), batch.mean);
        record!(format!("{name}PrincipalMin"), batch.principal_min);
        record!(format!("{name}PrincipalMax"), batch.principal_max);
        record!(format!("{name}Normals"), batch.normals);
        record!(format!("{name}Degenerate"), batch.degenerate);
    }
    let mut wave = Vec::new();
    for i in 0..11 {
        for j in 0..9 {
            let x = i as f64 / 10.;
            let y = j as f64 / 8.;
            let noise = ((i * 17 + j * 13) % 11) as f64 - 5.;
            let z = (6. * x).sin() * (5. * y).cos() + 0.005 * noise;
            wave.extend([x, y, (z * 1e6).round() / 1e6]);
        }
    }
    record!("wave", wave);
    for (name, method, pin, lambda, param_method) in [
        ("defaultFit", None, None, None, ParamMethod::ChordLength),
        (
            "waveFit",
            Some("uniform"),
            Some(false),
            Some(0.000018),
            ParamMethod::Uniform,
        ),
    ] {
        let fitted =
            approximate_surface_op(&wave, [11, 9], 3, [3, 3], [6, 5], method, pin, lambda)?;
        let options = FitOptions {
            param_method,
            pin_endpoints: pin.unwrap_or(true),
            smoothing_lambda: lambda.unwrap_or(0.),
            ..FitOptions::default()
        };
        let reference = core::approximate_surface(&wave, 11, 9, 3, 3, 3, 6, 5, &options)?.surface;
        assert_eq!(fitted.ctrlpts(), reference.ctrlpts());
        assert_eq!(fitted.eval_grid(&us, &vs)?, reference.eval_grid(&us, &vs)?);
        record!(format!("{name}Ctrlpts"), reference.ctrlpts());
        record!(format!("{name}KnotsU"), reference.knots_u());
        record!(format!("{name}KnotsV"), reference.knots_v());
        record!(format!("{name}Grid"), reference.eval_grid(&us, &vs)?);
    }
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
