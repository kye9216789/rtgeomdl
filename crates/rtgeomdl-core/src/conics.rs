use crate::basis::ScaledF64;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::homog::local_weight_scale;
use crate::param::{dist, dot, norm, safe_unit_vec};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, PI};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConicType {
    Circle,
    Ellipse,
    Parabola,
    Hyperbola,
    Line,
    Degenerate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConicBezierArc {
    pub p0: Vec<f64>,
    pub p1: Vec<f64>,
    pub p2: Vec<f64>,
    pub w1: f64,
    pub dim: usize,
}

fn validate_finite_slice(vals: &[f64], context: &'static str) -> Result<(), NurbsError> {
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context,
                index: idx,
                value: v,
            });
        }
    }
    Ok(())
}

fn orthonormal_frame(
    x_axis: &[f64],
    y_axis: &[f64],
    dim: usize,
) -> Result<(Vec<f64>, Vec<f64>), NurbsError> {
    if dim < 2 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if x_axis.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: x_axis.len(),
        });
    }
    if y_axis.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: y_axis.len(),
        });
    }
    validate_finite_slice(x_axis, "x_axis")?;
    validate_finite_slice(y_axis, "y_axis")?;

    let mut ux = vec![0.0_f64; dim];
    if safe_unit_vec(x_axis, &mut ux).is_none() {
        return Err(NurbsError::DegenerateData {
            reason: "x_axis must be non-zero",
        });
    }

    let mut uy_init = vec![0.0_f64; dim];
    if safe_unit_vec(y_axis, &mut uy_init).is_none() {
        return Err(NurbsError::DegenerateData {
            reason: "y_axis must be non-zero",
        });
    }
    let proj = dot(&uy_init, &ux);
    let y_orth: Vec<f64> = uy_init
        .iter()
        .zip(ux.iter())
        .map(|(&yv, &xv)| yv - proj * xv)
        .collect();
    let mut uy = vec![0.0_f64; dim];
    match safe_unit_vec(&y_orth, &mut uy) {
        Some(ny) if ny > 1e-12 => Ok((ux, uy)),
        _ => Err(NurbsError::DegenerateData {
            reason: "x_axis and y_axis must be linearly independent",
        }),
    }
}

fn orthogonal_sin_unit(u0: &[f64], u1: &[f64]) -> (f64, Vec<f64>) {
    let dim = u0.len();
    let c = dot(u0, u1);
    let mut v = vec![0.0_f64; dim];
    if c >= 0.0 {
        for k in 0..dim {
            v[k] = u1[k] - u0[k];
        }
    } else {
        for k in 0..dim {
            v[k] = u1[k] + u0[k];
        }
    }
    let p1 = dot(&v, u0);
    for k in 0..dim {
        v[k] -= p1 * u0[k];
    }
    let p2 = dot(&v, u0);
    for k in 0..dim {
        v[k] -= p2 * u0[k];
    }
    let mut e1 = vec![0.0_f64; dim];
    match safe_unit_vec(&v, &mut e1) {
        Some(s) => (s, e1),
        None => (0.0, e1),
    }
}

fn intersect_lines_nd(p0: &[f64], d0: &[f64], p1: &[f64], d1: &[f64]) -> Option<(f64, f64, f64)> {
    let dim = p0.len();
    let mut u0 = vec![0.0_f64; dim];
    let mut u1 = vec![0.0_f64; dim];
    let n0 = safe_unit_vec(d0, &mut u0)?;
    let n1 = safe_unit_vec(d1, &mut u1)?;

    let (sin_theta, e1) = orthogonal_sin_unit(&u0, &u1);
    if sin_theta <= 1e-13 {
        return None;
    }

    let c = dot(&u0, &u1);
    let mut diff = vec![0.0_f64; dim];
    for k in 0..dim {
        diff[k] = p1[k] - p0[k];
    }
    let diff_u0 = dot(&diff, &u0);
    let diff_e1 = dot(&diff, &e1);
    let s1_unit = -diff_e1 / sin_theta;
    let s0_unit = diff_u0 + s1_unit * c;
    if !s0_unit.is_finite() || !s1_unit.is_finite() {
        return None;
    }

    let mut gap_vec = vec![0.0_f64; dim];
    for k in 0..dim {
        gap_vec[k] = diff[k] - diff_u0 * u0[k] - diff_e1 * e1[k];
    }
    let gap = norm(&gap_vec);
    let t0 = s0_unit / n0;
    let t1 = s1_unit / n1;
    if !t0.is_finite() || !t1.is_finite() || !gap.is_finite() {
        return None;
    }
    Some((t0, t1, gap))
}

impl ConicBezierArc {
    pub fn eval(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: 0.0,
                end: 1.0,
            });
        }
        let b0 = (1.0 - u) * (1.0 - u);
        let b1 = 2.0 * u * (1.0 - u);
        let b2 = u * u;
        let denom = if self.w1 == 0.0 {
            b0 + b2
        } else {
            b0 + b1 * self.w1 + b2
        };
        if denom.abs() <= 1e-15 {
            return Err(NurbsError::ZeroRationalDenominator { u });
        }
        let out: Vec<f64> = (0..self.dim)
            .map(|d| {
                let mid_term = if self.w1 == 0.0 {
                    b1 * self.p1[d]
                } else {
                    b1 * self.w1 * self.p1[d]
                };
                (b0 * self.p0[d] + mid_term + b2 * self.p2[d]) / denom
            })
            .collect();
        Ok(out)
    }

    pub fn split(&self) -> Result<(Self, Self), NurbsError> {
        if !self.w1.is_finite() || self.w1 <= -1.0 {
            return Err(NurbsError::InvalidParameters {
                reason: "conic weight w1 must be strictly greater than -1 to split",
            });
        }
        let denom = 1.0 + self.w1;
        let w_new = (0.5 * denom).sqrt();
        let mut q1 = vec![0.0_f64; self.dim];
        let mut r1 = vec![0.0_f64; self.dim];
        let mut s = vec![0.0_f64; self.dim];
        for d in 0..self.dim {
            let p1_hom = if self.w1 == 0.0 {
                self.p1[d]
            } else {
                self.w1 * self.p1[d]
            };
            q1[d] = (self.p0[d] + p1_hom) / denom;
            r1[d] = (p1_hom + self.p2[d]) / denom;
            s[d] = 0.5 * (q1[d] + r1[d]);
        }
        let left = Self {
            p0: self.p0.clone(),
            p1: q1,
            p2: s.clone(),
            w1: w_new,
            dim: self.dim,
        };
        let right = Self {
            p0: s,
            p1: r1,
            p2: self.p2.clone(),
            w1: w_new,
            dim: self.dim,
        };
        Ok((left, right))
    }

    pub fn to_nurbs_curve(&self) -> Result<NurbsCurve, NurbsError> {
        if self.w1 > 0.0 {
            let mut ctrlpts = Vec::with_capacity(3 * self.dim);
            ctrlpts.extend_from_slice(&self.p0);
            ctrlpts.extend_from_slice(&self.p1);
            ctrlpts.extend_from_slice(&self.p2);
            return NurbsCurve::new(
                2,
                self.dim,
                ctrlpts,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                Some(vec![1.0, self.w1, 1.0]),
            );
        }
        let (left, right) = self.split()?;
        assemble_conic_arcs(&[left, right])
    }
}

fn assemble_conic_arcs(arcs: &[ConicBezierArc]) -> Result<NurbsCurve, NurbsError> {
    if arcs.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }
    let dim = arcs[0].dim;
    let n_arcs = arcs.len();
    let num_ctrlpts = 2 * n_arcs + 1;
    let mut ctrlpts = Vec::with_capacity(num_ctrlpts * dim);
    let mut weights = Vec::with_capacity(num_ctrlpts);

    ctrlpts.extend_from_slice(&arcs[0].p0);
    weights.push(1.0);
    for arc in arcs {
        if arc.w1 <= 0.0 || !arc.w1.is_finite() {
            return Err(NurbsError::NonPositiveWeight {
                index: weights.len(),
                weight: arc.w1,
            });
        }
        ctrlpts.extend_from_slice(&arc.p1);
        weights.push(arc.w1);
        ctrlpts.extend_from_slice(&arc.p2);
        weights.push(1.0);
    }

    let mut knots = Vec::with_capacity(num_ctrlpts + 3);
    knots.extend_from_slice(&[0.0, 0.0, 0.0]);
    for k in 1..n_arcs {
        let u = k as f64 / n_arcs as f64;
        knots.push(u);
        knots.push(u);
    }
    knots.extend_from_slice(&[1.0, 1.0, 1.0]);

    NurbsCurve::new(2, dim, ctrlpts, knots, Some(weights))
}

pub fn make_nurbs_circle(
    center: &[f64],
    x_axis: &[f64],
    y_axis: &[f64],
    radius: f64,
    theta_start: f64,
    theta_end: f64,
) -> Result<NurbsCurve, NurbsError> {
    let dim = center.len();
    validate_finite_slice(center, "center")?;
    let (ux, uy) = orthonormal_frame(x_axis, y_axis, dim)?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "radius must be finite and strictly positive",
        });
    }
    if !theta_start.is_finite() || !theta_end.is_finite() {
        return Err(NurbsError::InvalidRange {
            reason: "arc angles must be finite",
        });
    }

    let two_pi = 2.0 * PI;
    let mut end = theta_end;
    if end < theta_start {
        if theta_start - end <= 1e-12 {
            return Err(NurbsError::InvalidRange {
                reason: "arc sweep angle must be strictly positive",
            });
        }
        end += two_pi;
    }
    let mut theta = end - theta_start;
    if theta <= 1e-15 {
        return Err(NurbsError::InvalidRange {
            reason: "arc sweep angle must be strictly positive",
        });
    }
    if theta > two_pi + 1e-12 {
        return Err(NurbsError::InvalidRange {
            reason: "arc sweep angle must not exceed 2*pi",
        });
    }
    if theta > two_pi {
        theta = two_pi;
    }

    let narcs = if theta <= FRAC_PI_2 + 1e-15 {
        1usize
    } else if theta <= PI + 1e-15 {
        2usize
    } else if theta <= 3.0 * FRAC_PI_2 + 1e-15 {
        3usize
    } else {
        4usize
    };

    let dtheta = theta / narcs as f64;
    let w1 = (0.5 * dtheta).cos();
    let mid_r = radius / w1;

    let point_at = |ang: f64, rad: f64| -> Vec<f64> {
        let (sa, ca) = ang.sin_cos();
        (0..dim)
            .map(|d| center[d] + rad * (ca * ux[d] + sa * uy[d]))
            .collect()
    };

    let mut arcs = Vec::with_capacity(narcs);
    let mut prev_p = point_at(theta_start, radius);
    let full_circle = (theta - two_pi).abs() <= 1e-12;
    let start_p = prev_p.clone();

    for k in 0..narcs {
        let a0 = theta_start + k as f64 * dtheta;
        let a_mid = a0 + 0.5 * dtheta;
        let a1 = a0 + dtheta;
        let p1 = point_at(a_mid, mid_r);
        let p2 = if full_circle && k + 1 == narcs {
            start_p.clone()
        } else {
            point_at(a1, radius)
        };
        arcs.push(ConicBezierArc {
            p0: prev_p,
            p1,
            p2: p2.clone(),
            w1,
            dim,
        });
        prev_p = p2;
    }

    assemble_conic_arcs(&arcs)
}

pub fn make_one_conic_arc(
    p0: &[f64],
    t0: &[f64],
    p2: &[f64],
    t2: &[f64],
    p: &[f64],
) -> Result<ConicBezierArc, NurbsError> {
    let dim = p0.len();
    if dim < 2 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    for (arr, name) in [(p0, "p0"), (t0, "t0"), (p2, "p2"), (t2, "t2"), (p, "p")] {
        if arr.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: arr.len(),
            });
        }
        validate_finite_slice(arr, name)?;
    }

    let mut ut0 = vec![0.0_f64; dim];
    let mut ut2 = vec![0.0_f64; dim];
    if safe_unit_vec(t0, &mut ut0).is_none() || safe_unit_vec(t2, &mut ut2).is_none() {
        return Err(NurbsError::DegenerateData {
            reason: "end tangents must be non-zero",
        });
    }

    let v02: Vec<f64> = (0..dim).map(|d| p2[d] - p0[d]).collect();
    let mut u02 = vec![0.0_f64; dim];
    let Some(chord_len) = safe_unit_vec(&v02, &mut u02) else {
        return Err(NurbsError::DegenerateData {
            reason: "conic arc endpoints p0 and p2 must be distinct",
        });
    };
    let dp0: Vec<f64> = (0..dim).map(|d| p[d] - p0[d]).collect();
    let dp2: Vec<f64> = (0..dim).map(|d| p[d] - p2[d]).collect();
    if norm(&dp0) <= 1e-14 * chord_len || norm(&dp2) <= 1e-14 * chord_len {
        return Err(NurbsError::DegenerateData {
            reason: "interior conic point p must be distinct from p0 and p2",
        });
    }

    let (sin_t, _) = orthogonal_sin_unit(&ut0, &ut2);
    let coplanar_tol = 1e-7 * chord_len;

    if sin_t <= 1e-12 {
        let (alpha0, s_chord, gap) =
            intersect_lines_nd(p, &ut0, p0, &u02).ok_or(NurbsError::DegenerateData {
                reason: "parallel tangents are collinear with chord",
            })?;
        let alpha2 = s_chord / chord_len;
        if gap > coplanar_tol {
            return Err(NurbsError::DegenerateData {
                reason: "conic arc inputs must be coplanar",
            });
        }
        if alpha2 <= 1e-12 || alpha2 >= 1.0 - 1e-12 {
            return Err(NurbsError::InvalidParameters {
                reason: "interior point projects outside chord in parallel-tangent conic",
            });
        }
        let a = (alpha2 / (1.0 - alpha2)).sqrt();
        let u = a / (1.0 + a);
        let b = 2.0 * u * (1.0 - u);
        let scale = -alpha0 * (1.0 - b) / b;
        let p1: Vec<f64> = ut0.iter().map(|&v| scale * v).collect();
        return Ok(ConicBezierArc {
            p0: p0.to_vec(),
            p1,
            p2: p2.to_vec(),
            w1: 0.0,
            dim,
        });
    }

    let (s0, _s2, tangent_gap) =
        intersect_lines_nd(p0, &ut0, p2, &ut2).ok_or(NurbsError::DegenerateData {
            reason: "tangent lines failed to intersect",
        })?;
    if tangent_gap > coplanar_tol {
        return Err(NurbsError::DegenerateData {
            reason: "tangent rays are skew (non-coplanar)",
        });
    }
    let p1: Vec<f64> = (0..dim).map(|d| p0[d] + s0 * ut0[d]).collect();
    let v1p: Vec<f64> = (0..dim).map(|d| p[d] - p1[d]).collect();
    let mut u1p = vec![0.0_f64; dim];
    let p1p_len = match safe_unit_vec(&v1p, &mut u1p) {
        Some(len) if len > 1e-14 * chord_len => len,
        _ => {
            return Err(NurbsError::DegenerateData {
                reason: "interior point coincides with tangent intersection p1",
            });
        }
    };

    let (_gamma, s_chord, shoulder_gap) =
        intersect_lines_nd(&p1, &u1p, p0, &u02).ok_or(NurbsError::DegenerateData {
            reason: "shoulder line parallel to chord",
        })?;
    let alpha2 = s_chord / chord_len;
    if shoulder_gap > coplanar_tol {
        return Err(NurbsError::DegenerateData {
            reason: "interior point p is not coplanar with tangent triangle",
        });
    }
    if alpha2 <= 1e-12 || alpha2 >= 1.0 - 1e-12 {
        return Err(NurbsError::InvalidParameters {
            reason: "interior point does not yield a valid conic shoulder parameter in (0, 1)",
        });
    }

    let a = (alpha2 / (1.0 - alpha2)).sqrt();
    let u = a / (1.0 + a);
    let u_p1_minus_p: Vec<f64> = u1p.iter().map(|&v| -v).collect();
    let denom = 2.0 * u * (1.0 - u) * p1p_len;
    if denom <= 1e-15 * chord_len {
        return Err(NurbsError::DegenerateData {
            reason: "degenerate denominator in conic weight calculation",
        });
    }
    let num = (1.0 - u) * (1.0 - u) * dot(&dp0, &u_p1_minus_p) + u * u * dot(&dp2, &u_p1_minus_p);
    let w1 = num / denom;
    if !w1.is_finite() || w1 <= -1.0 {
        return Err(NurbsError::InvalidParameters {
            reason: "conic arc weight w1 <= -1 corresponds to an unbounded branch",
        });
    }

    Ok(ConicBezierArc {
        p0: p0.to_vec(),
        p1,
        p2: p2.to_vec(),
        w1,
        dim,
    })
}

pub fn make_open_conic(
    p0: &[f64],
    t0: &[f64],
    p2: &[f64],
    t2: &[f64],
    p: &[f64],
) -> Result<NurbsCurve, NurbsError> {
    let arc = make_one_conic_arc(p0, t0, p2, t2, p)?;
    if arc.w1 <= -1.0 {
        return Err(NurbsError::InvalidParameters {
            reason: "conic arc weight w1 <= -1 is unbounded",
        });
    }
    if arc.w1 >= 1.0 {
        return arc.to_nurbs_curve();
    }

    let nsegs = if arc.w1 == 0.0 {
        2usize
    } else {
        let v10: Vec<f64> = (0..arc.dim).map(|d| arc.p0[d] - arc.p1[d]).collect();
        let v12: Vec<f64> = (0..arc.dim).map(|d| arc.p2[d] - arc.p1[d]).collect();
        let mut u10 = vec![0.0_f64; arc.dim];
        let mut u12 = vec![0.0_f64; arc.dim];
        let cos_ang = if safe_unit_vec(&v10, &mut u10).is_some()
            && safe_unit_vec(&v12, &mut u12).is_some()
        {
            dot(&u10, &u12).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let theta = cos_ang.acos();
        if arc.w1 > 0.0 && theta > FRAC_PI_3 {
            1usize
        } else if arc.w1 < 0.0 && theta > FRAC_PI_2 {
            4usize
        } else {
            2usize
        }
    };

    match nsegs {
        1 => arc.to_nurbs_curve(),
        2 => {
            let (left, right) = arc.split()?;
            assemble_conic_arcs(&[left, right])
        }
        _ => {
            let (left, right) = arc.split()?;
            let (a0, a1) = left.split()?;
            let (a2, a3) = right.split()?;
            assemble_conic_arcs(&[a0, a1, a2, a3])
        }
    }
}

pub fn conic_shape_factor(w0: f64, w1: f64, w2: f64) -> Result<f64, NurbsError> {
    if !w0.is_finite() || !w1.is_finite() || !w2.is_finite() {
        return Err(NurbsError::NonFiniteValue {
            context: "conic_weights",
            index: 0,
            value: w1,
        });
    }
    if w0 <= 0.0 {
        return Err(NurbsError::NonPositiveWeight {
            index: 0,
            weight: w0,
        });
    }
    if w2 <= 0.0 {
        return Err(NurbsError::NonPositiveWeight {
            index: 2,
            weight: w2,
        });
    }
    let middle = ScaledF64::from_f64(w1);
    let endpoints = ScaledF64::from_f64(w0).mul(ScaledF64::from_f64(w2));
    Ok(middle.mul(middle).div(endpoints).to_f64())
}

pub fn classify_conic_bezier(
    p0: &[f64],
    p1: &[f64],
    p2: &[f64],
    w0: f64,
    w1: f64,
    w2: f64,
) -> Result<ConicType, NurbsError> {
    let dim = p0.len();
    if dim < 2 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if p1.len() != dim || p2.len() != dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: dim,
            actual: if p1.len() != dim { p1.len() } else { p2.len() },
        });
    }
    validate_finite_slice(p0, "p0")?;
    validate_finite_slice(p1, "p1")?;
    validate_finite_slice(p2, "p2")?;
    let k = conic_shape_factor(w0, w1, w2)?;

    let v02: Vec<f64> = (0..dim).map(|d| p2[d] - p0[d]).collect();
    let mut u02 = vec![0.0_f64; dim];
    let Some(len02) = safe_unit_vec(&v02, &mut u02) else {
        return Ok(ConicType::Degenerate);
    };

    if w1 == 0.0 {
        let mut u1 = vec![0.0_f64; dim];
        let Some(len1) = safe_unit_vec(p1, &mut u1) else {
            return Ok(ConicType::Line);
        };
        if len1 <= 1e-14 * len02 {
            return Ok(ConicType::Line);
        }
        let cos_orth = dot(&u1, &u02).abs();
        if cos_orth <= 1e-9 && (len1 - 0.5 * len02).abs() <= 1e-9 * len02 {
            return Ok(ConicType::Circle);
        }
        return Ok(ConicType::Ellipse);
    }

    let v01: Vec<f64> = (0..dim).map(|d| p1[d] - p0[d]).collect();
    let v12: Vec<f64> = (0..dim).map(|d| p2[d] - p1[d]).collect();
    let mut u01 = vec![0.0_f64; dim];
    let mut u12 = vec![0.0_f64; dim];
    let Some(len01) = safe_unit_vec(&v01, &mut u01) else {
        return Ok(ConicType::Line);
    };
    let Some(len12) = safe_unit_vec(&v12, &mut u12) else {
        return Ok(ConicType::Line);
    };
    if len01 <= 1e-14 * len02 || len12 <= 1e-14 * len02 {
        return Ok(ConicType::Line);
    }
    let cos_col = dot(&u01, &u12).abs();
    if (1.0 - cos_col).abs() <= 1e-12 {
        return Ok(ConicType::Line);
    }

    if k.is_nan() {
        return Ok(ConicType::Degenerate);
    }
    if (k - 1.0).abs() <= 1e-10 {
        return Ok(ConicType::Parabola);
    }
    if k > 1.0 {
        return Ok(ConicType::Hyperbola);
    }

    let cos_apex = (-dot(&u01, &u12)).clamp(-1.0, 1.0);
    let apex = cos_apex.acos();
    let sweep = PI - apex;
    let w_circle = (0.5 * sweep).cos();
    let w_std = k.sqrt();
    if (len01 - len12).abs() <= 1e-9 * (len01 + len12) && (w_std - w_circle).abs() <= 1e-9 {
        Ok(ConicType::Circle)
    } else {
        Ok(ConicType::Ellipse)
    }
}

pub(crate) fn normalize_implicit_coeffs(mut coeffs: [f64; 6]) -> Result<[f64; 6], NurbsError> {
    let n = norm(&coeffs);
    if !n.is_finite() || n == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "implicit conic coefficients are zero or non-finite",
        });
    }
    let mut sign = 1.0_f64;
    for &v in &coeffs {
        if v.abs() > 1e-12 * n {
            if v < 0.0 {
                sign = -1.0;
            }
            break;
        }
    }
    for v in &mut coeffs {
        *v = (*v / n) * sign;
    }
    Ok(coeffs)
}

fn transform_implicit_to_normalized(
    coeffs: [f64; 6],
    cx: f64,
    cy: f64,
    scale: f64,
) -> Result<[f64; 6], NurbsError> {
    let max_abs = coeffs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return Err(NurbsError::DegenerateData {
            reason: "implicit conic coefficients are zero or non-finite",
        });
    }
    let a = coeffs[0] / max_abs;
    let b = coeffs[1] / max_abs;
    let c = coeffs[2] / max_abs;
    let d = coeffs[3] / max_abs;
    let e = coeffs[4] / max_abs;
    let f = coeffs[5] / max_abs;

    let m = scale.max(cx.abs()).max(cy.abs()).max(1.0);
    let sc = scale / m;
    let ux = cx / m;
    let uy = cy / m;
    let sc2 = sc * sc;
    let an = a * sc2;
    let bn = b * sc2;
    let cn = c * sc2;
    let dn = (2.0 * a * ux + b * uy + d / m) * sc;
    let en = (b * ux + 2.0 * c * uy + e / m) * sc;
    let fn_val = a * ux * ux + b * ux * uy + c * uy * uy + (d * ux + e * uy) / m + (f / m) / m;
    normalize_implicit_coeffs([an, bn, cn, dn, en, fn_val])
}

pub(crate) fn transform_implicit_from_normalized(
    coeffs_n: [f64; 6],
    cx: f64,
    cy: f64,
    scale: f64,
) -> Result<[f64; 6], NurbsError> {
    let [an, bn, cn, dn, en, fn_val] = coeffs_n;
    let m = scale.max(cx.abs()).max(cy.abs()).max(1.0);
    let sc = scale / m;
    let ux = cx / m;
    let uy = cy / m;
    let a = (an / m) / m;
    let b = (bn / m) / m;
    let c = (cn / m) / m;
    let d = (-2.0 * an * ux - bn * uy + dn * sc) / m;
    let e = (-bn * ux - 2.0 * cn * uy + en * sc) / m;
    let f = an * ux * ux
        + bn * ux * uy
        + cn * uy * uy
        - dn * sc * ux
        - en * sc * uy
        + fn_val * sc * sc;
    normalize_implicit_coeffs([a, b, c, d, e, f])
}

pub fn classify_implicit_conic(coeffs: [f64; 6]) -> Result<ConicType, NurbsError> {
    validate_finite_slice(&coeffs, "implicit_conic")?;
    let max_abs = coeffs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return Ok(ConicType::Degenerate);
    }
    let a = coeffs[0] / max_abs;
    let b = coeffs[1] / max_abs;
    let c = coeffs[2] / max_abs;
    let d = coeffs[3] / max_abs;
    let e = coeffs[4] / max_abs;
    let f = coeffs[5] / max_abs;

    let quad_norm = norm(&[a, b, c]);
    let lin_norm = norm(&[d, e]);
    if quad_norm == 0.0 {
        return Ok(if lin_norm > 0.0 {
            ConicType::Line
        } else {
            ConicType::Degenerate
        });
    }

    let qa = a / quad_norm;
    let qb = b / quad_norm;
    let qc = c / quad_norm;
    let disc_q = qb * qb - 4.0 * qa * qc;
    let disc_scale = qb * qb + 4.0 * (qa * qc).abs();

    if disc_q.abs() <= 1e-14 || disc_q.abs() <= 1e-12 * disc_scale {
        if lin_norm == 0.0 {
            return Ok(ConicType::Degenerate);
        }
        let hb = 0.5 * qb;
        let (vx, vy) = if qa.abs() >= qc.abs() {
            let n = norm(&[qa, hb]);
            (qa / n, hb / n)
        } else {
            let n = norm(&[hb, qc]);
            (hb / n, qc / n)
        };
        let dq = -(d / lin_norm) * vy + (e / lin_norm) * vx;
        if dq.abs() <= 1e-12 {
            return Ok(ConicType::Degenerate);
        }
        return Ok(ConicType::Parabola);
    }

    let delta = qa * qc - 0.25 * qb * qb;
    let f_c = if lin_norm == 0.0 {
        if f == 0.0 {
            return Ok(ConicType::Degenerate);
        }
        f
    } else {
        let ud = d / lin_norm;
        let ue = e / lin_norm;
        let ux = (0.25 * qb * ue - 0.5 * qc * ud) / delta;
        let uy = (0.25 * qb * ud - 0.5 * qa * ue) / delta;
        let lin_quad = 0.5 * (ud * ux + ue * uy);
        let ratio = lin_norm / quad_norm;
        let lin_scale = if ratio.is_finite() {
            lin_norm * ratio
        } else {
            f64::INFINITY
        };
        if lin_scale.is_finite() {
            let shift = lin_scale * lin_quad;
            if shift.is_finite() {
                let val = f + shift;
                let f_scale = f.abs() + shift.abs();
                if !val.is_finite() || f_scale == 0.0 || val.abs() <= 4.0 * f64::EPSILON * f_scale {
                    return Ok(ConicType::Degenerate);
                }
                val
            } else if lin_quad.abs() <= 4.0 * f64::EPSILON {
                return Ok(ConicType::Degenerate);
            } else {
                lin_quad
            }
        } else if lin_quad.abs() <= 4.0 * f64::EPSILON {
            return Ok(ConicType::Degenerate);
        } else {
            lin_quad
        }
    };

    if disc_q > 0.0 {
        Ok(ConicType::Hyperbola)
    } else if f_c * (qa + qc) >= 0.0 {
        Ok(ConicType::Degenerate)
    } else if (qa - qc).abs() <= 1e-9 * (qa.abs() + qc.abs())
        && qb.abs() <= 1e-9 * (qa.abs() + qc.abs())
    {
        Ok(ConicType::Circle)
    } else {
        Ok(ConicType::Ellipse)
    }
}

#[inline]
pub fn eval_implicit_conic(coeffs: [f64; 6], x: f64, y: f64) -> f64 {
    let [a, b, c, d, e, f] = coeffs;
    a * x * x + b * x * y + c * y * y + d * x + e * y + f
}

pub fn implicit_to_rational_conic(
    coeffs: [f64; 6],
    p0: [f64; 2],
    p2: [f64; 2],
    p_mid: [f64; 2],
) -> Result<NurbsCurve, NurbsError> {
    validate_finite_slice(&coeffs, "implicit_conic")?;
    validate_finite_slice(&p0, "p0")?;
    validate_finite_slice(&p2, "p2")?;
    validate_finite_slice(&p_mid, "p_mid")?;

    let cx = p0[0] / 3.0 + p2[0] / 3.0 + p_mid[0] / 3.0;
    let cy = p0[1] / 3.0 + p2[1] / 3.0 + p_mid[1] / 3.0;
    let r0 = dist(&p0, &[cx, cy]);
    let r2 = dist(&p2, &[cx, cy]);
    let rm = dist(&p_mid, &[cx, cy]);
    let scale = r0.max(r2).max(rm);
    if !scale.is_finite() || scale == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "conic arc endpoints and midpoint are collapsed",
        });
    }
    let p0_n = [(p0[0] - cx) / scale, (p0[1] - cy) / scale];
    let p2_n = [(p2[0] - cx) / scale, (p2[1] - cy) / scale];
    let pmid_n = [(p_mid[0] - cx) / scale, (p_mid[1] - cy) / scale];
    let coeffs_n = transform_implicit_to_normalized(coeffs, cx, cy, scale)?;

    let kind = classify_implicit_conic(coeffs_n)?;
    if matches!(kind, ConicType::Degenerate | ConicType::Line) {
        return Err(NurbsError::DegenerateData {
            reason: "implicit conic is degenerate or linear",
        });
    }

    let [a, b, c, d, e, _f] = coeffs_n;
    let grad = |pt: [f64; 2]| -> [f64; 2] {
        [
            2.0 * a * pt[0] + b * pt[1] + d,
            b * pt[0] + 2.0 * c * pt[1] + e,
        ]
    };
    let g0 = grad(p0_n);
    let g2 = grad(p2_n);
    if norm(&g0) <= 1e-14 || norm(&g2) <= 1e-14 {
        return Err(NurbsError::DegenerateData {
            reason: "vanishing gradient at implicit conic endpoint",
        });
    }
    let t0 = [-g0[1], g0[0]];
    let t2 = [-g2[1], g2[0]];
    let curve_n = make_open_conic(&p0_n, &t0, &p2_n, &t2, &pmid_n)?;

    let n_cp = curve_n.num_ctrlpts();
    let cp_n = curve_n.ctrlpts();
    let mut cp_orig = Vec::with_capacity(n_cp * 2);
    for i in 0..n_cp {
        cp_orig.push(cx + scale * cp_n[2 * i]);
        cp_orig.push(cy + scale * cp_n[2 * i + 1]);
    }
    NurbsCurve::new(
        2,
        2,
        cp_orig,
        curve_n.knots().to_vec(),
        curve_n.weights().map(|w| w.to_vec()),
    )
}

fn quadratic_bezier_to_implicit(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    w0: f64,
    w1: f64,
    w2: f64,
) -> Result<[f64; 6], NurbsError> {
    let line_coeffs = |pa: [f64; 2], pb: [f64; 2]| -> [f64; 3] {
        [pa[1] - pb[1], pb[0] - pa[0], pa[0] * pb[1] - pa[1] * pb[0]]
    };
    let l0 = line_coeffs(p1, p2);
    let l1 = line_coeffs(p2, p0);
    let l2 = line_coeffs(p0, p1);

    let w_scale = local_weight_scale(&[w0, w1.abs().max(w0.min(w2)), w2]);
    let sw0 = w0 / w_scale;
    let sw1 = w1 / w_scale;
    let sw2 = w2 / w_scale;
    let c1 = 4.0 * sw1 * sw1;
    let c2 = sw0 * sw2;
    let coeffs = [
        c1 * l0[0] * l2[0] - c2 * l1[0] * l1[0],
        c1 * (l0[0] * l2[1] + l0[1] * l2[0]) - 2.0 * c2 * l1[0] * l1[1],
        c1 * l0[1] * l2[1] - c2 * l1[1] * l1[1],
        c1 * (l0[0] * l2[2] + l0[2] * l2[0]) - 2.0 * c2 * l1[0] * l1[2],
        c1 * (l0[1] * l2[2] + l0[2] * l2[1]) - 2.0 * c2 * l1[1] * l1[2],
        c1 * l0[2] * l2[2] - c2 * l1[2] * l1[2],
    ];
    normalize_implicit_coeffs(coeffs).map_err(|_| NurbsError::DegenerateData {
        reason: "rational quadratic control polygon is collinear or degenerate",
    })
}

pub fn rational_conic_to_implicit(curve: &NurbsCurve) -> Result<[f64; 6], NurbsError> {
    if curve.degree() != 2 {
        return Err(NurbsError::InvalidDegree {
            degree: curve.degree(),
            num_ctrlpts: curve.num_ctrlpts(),
        });
    }
    if curve.dim() != 2 {
        return Err(NurbsError::InvalidDimension { dim: curve.dim() });
    }
    let segs = curve.decompose_bezier()?;
    if segs.is_empty() {
        return Err(NurbsError::EmptyControlPoints);
    }

    let cp_all = curve.ctrlpts();
    let n_all = curve.num_ctrlpts();
    let inv_n = 1.0 / n_all as f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for i in 0..n_all {
        cx += cp_all[2 * i] * inv_n;
        cy += cp_all[2 * i + 1] * inv_n;
    }
    let mut scale = 0.0_f64;
    for i in 0..n_all {
        let r = dist(&[cp_all[2 * i], cp_all[2 * i + 1]], &[cx, cy]);
        scale = scale.max(r);
    }
    if !scale.is_finite() || scale == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "rational quadratic control polygon is collapsed",
        });
    }

    let extract_norm = |seg: &NurbsCurve| -> Result<[f64; 6], NurbsError> {
        let cp = seg.ctrlpts();
        let p0 = [(cp[0] - cx) / scale, (cp[1] - cy) / scale];
        let p1 = [(cp[2] - cx) / scale, (cp[3] - cy) / scale];
        let p2 = [(cp[4] - cx) / scale, (cp[5] - cy) / scale];
        let (w0, w1, w2) = match seg.weights() {
            Some(ws) => (ws[0], ws[1], ws[2]),
            None => (1.0, 1.0, 1.0),
        };
        quadratic_bezier_to_implicit(p0, p1, p2, w0, w1, w2)
    };

    let base_norm = extract_norm(&segs[0])?;
    for seg in &segs[1..] {
        let other_norm = extract_norm(seg)?;
        let diff_sq: f64 = base_norm
            .iter()
            .zip(other_norm.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum();
        if diff_sq.sqrt() > 1e-7 {
            return Err(NurbsError::InvalidParameters {
                reason: "multi-span quadratic curve does not lie on a single conic",
            });
        }
    }
    transform_implicit_from_normalized(base_norm, cx, cy, scale)
}

pub fn make_higher_order_circle(
    center: &[f64],
    x_axis: &[f64],
    y_axis: &[f64],
    radius: f64,
    degree: usize,
) -> Result<NurbsCurve, NurbsError> {
    let dim = center.len();
    validate_finite_slice(center, "center")?;
    let (ux, uy) = orthonormal_frame(x_axis, y_axis, dim)?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(NurbsError::InvalidRange {
            reason: "radius must be finite and strictly positive",
        });
    }
    if degree < 3 {
        return Err(NurbsError::InvalidRange {
            reason: "higher-order circle requires degree >= 3",
        });
    }

    let lift_2d = |pts_2d: &[(f64, f64)]| -> Vec<f64> {
        let mut out = Vec::with_capacity(pts_2d.len() * dim);
        for &(lx, ly) in pts_2d {
            for d in 0..dim {
                out.push(center[d] + radius * (lx * ux[d] + ly * uy[d]));
            }
        }
        out
    };

    if degree == 3 || degree == 4 {
        let pts_2d = [
            (1.0, 0.0),
            (1.0, 2.0),
            (-1.0, 2.0),
            (-1.0, 0.0),
            (-1.0, -2.0),
            (1.0, -2.0),
            (1.0, 0.0),
        ];
        let weights = vec![1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let cubic = NurbsCurve::new(3, dim, lift_2d(&pts_2d), knots, Some(weights))?;
        if degree == 3 {
            return Ok(cubic);
        }
        return cubic.elevate_degree(1);
    }

    let pts_2d = [
        (1.0, 0.0),
        (1.0, 4.0),
        (-3.0, 2.0),
        (-3.0, -2.0),
        (1.0, -4.0),
        (1.0, 0.0),
    ];
    let weights = vec![1.0, 0.2, 0.2, 0.2, 0.2, 1.0];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let quintic = NurbsCurve::new(5, dim, lift_2d(&pts_2d), knots, Some(weights))?;
    if degree == 5 {
        Ok(quintic)
    } else {
        quintic.elevate_degree(degree - 5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::Side;

    #[test]
    fn validation_195_conic_weights_with_unbalanced_exponents() {
        let w0 = f64::from_bits(1);
        let w1 = 2.0_f64.powi(-26);
        let w2 = 2.0_f64.powi(1022);
        // Both w1^2 and w0*w2 are exactly 2^-52.
        for (a, b) in [(w0, w2), (w2, w0)] {
            assert_eq!(conic_shape_factor(a, w1, b).unwrap(), 1.0);
            assert_eq!(conic_shape_factor(a, -w1, b).unwrap(), 1.0);
            assert_eq!(
                classify_conic_bezier(&[0.0, 0.0], &[1.0, 2.0], &[2.0, 0.0], a, w1, b).unwrap(),
                ConicType::Parabola
            );
        }
        // Both squared products underflow, while their quotient is finite.
        assert_eq!(conic_shape_factor(w0, 2.0 * w0, w0).unwrap(), 4.0);
    }

    #[test]
    fn test_a7_1_make_nurbs_circle_angles_3d_and_c1() {
        let center = [1.0, -2.0, 3.0];
        let x_ax = [1.0, 1.0, 0.0];
        let y_ax = [0.0, 0.0, 2.0];
        let r = 2.5;
        for &(deg_sweep, expected_arcs) in &[
            (30.0_f64, 1usize),
            (90.0, 1),
            (90.5, 2),
            (180.0, 2),
            (270.0, 3),
            (360.0, 4),
        ] {
            let sweep = deg_sweep.to_radians();
            let crv = make_nurbs_circle(&center, &x_ax, &y_ax, r, 0.3, 0.3 + sweep).unwrap();
            assert_eq!(crv.num_ctrlpts(), 2 * expected_arcs + 1);
            for k in 0..=40 {
                let u = k as f64 / 40.0;
                let pt = crv.eval(u).unwrap();
                let dist = ((pt[0] - center[0]).powi(2)
                    + (pt[1] - center[1]).powi(2)
                    + (pt[2] - center[2]).powi(2))
                .sqrt();
                assert!((dist - r).abs() < 1e-13);
            }
            let len = crv.arc_length(0.0, 1.0, 1e-11).unwrap();
            assert!((len - r * sweep).abs() < 1e-10);
            let kappa = crv.curvature(0.37).unwrap();
            assert!((kappa - 1.0 / r).abs() < 1e-11);
        }

        let full = make_nurbs_circle(&center, &x_ax, &y_ax, r, 0.0, 2.0 * PI).unwrap();
        let p0 = full.eval(0.0).unwrap();
        let p1 = full.eval(1.0).unwrap();
        for d in 0..3 {
            assert!((p0[d] - p1[d]).abs() < 1e-13);
        }
        for knot in [0.25, 0.5, 0.75] {
            let dl = full.eval_ders_side(knot, 1, Side::Left).unwrap();
            let dr = full.eval_ders_side(knot, 1, Side::Right).unwrap();
            for d in 0..3 {
                assert!((dl[3 + d] - dr[3 + d]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_a7_2_a7_3_and_s7_7_conics_and_higher_order_circles() {
        let p0 = [2.0, 0.0];
        let t0 = [0.0, 1.0];
        let p2 = [0.0, 1.0];
        let t2 = [-1.0, 0.0];
        let p_mid = [2.0_f64.sqrt(), 0.5 * 2.0_f64.sqrt()];
        let arc = make_one_conic_arc(&p0, &t0, &p2, &t2, &p_mid).unwrap();
        assert!((arc.w1 - (FRAC_PI_2 * 0.5).cos()).abs() < 1e-12);

        let crv = make_open_conic(&p0, &t0, &p2, &t2, &p_mid).unwrap();
        let coeffs = rational_conic_to_implicit(&crv).unwrap();
        assert_eq!(classify_implicit_conic(coeffs).unwrap(), ConicType::Ellipse);
        for k in 0..=20 {
            let pt = crv.eval(k as f64 / 20.0).unwrap();
            assert!(eval_implicit_conic(coeffs, pt[0], pt[1]).abs() < 1e-12);
        }
        let roundtrip = implicit_to_rational_conic(coeffs, p0, p2, p_mid).unwrap();
        let coeffs2 = rational_conic_to_implicit(&roundtrip).unwrap();
        for (a, b) in coeffs.iter().zip(coeffs2.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        let semi = make_one_conic_arc(
            &[1.0, 0.0],
            &[0.0, 1.0],
            &[-1.0, 0.0],
            &[0.0, -1.0],
            &[0.0, 1.0],
        )
        .unwrap();
        assert_eq!(semi.w1, 0.0);
        assert!((semi.p1[0]).abs() < 1e-12 && (semi.p1[1] - 1.0).abs() < 1e-12);
        let semi_pt = semi.eval(0.5).unwrap();
        assert!((semi_pt[0]).abs() < 1e-12 && (semi_pt[1] - 1.0).abs() < 1e-12);
        let semi_crv = make_open_conic(
            &[1.0, 0.0],
            &[0.0, 1.0],
            &[-1.0, 0.0],
            &[0.0, -1.0],
            &[0.0, 1.0],
        )
        .unwrap();
        assert_eq!(semi_crv.num_ctrlpts(), 5);
        assert!(semi_crv.weights().unwrap().iter().all(|&w| w > 0.0));

        let comp = make_open_conic(
            &[1.0, 0.0],
            &[0.0, 1.0],
            &[0.0, 1.0],
            &[-1.0, 0.0],
            &[-0.5 * 2.0_f64.sqrt(), -0.5 * 2.0_f64.sqrt()],
        )
        .unwrap();
        assert!(comp.weights().unwrap().iter().all(|&w| w > 0.0));
        for k in 0..=30 {
            let pt = comp.eval(k as f64 / 30.0).unwrap();
            assert!((pt[0] * pt[0] + pt[1] * pt[1] - 1.0).abs() < 1e-12);
        }

        for deg in [3usize, 4, 5] {
            let ho = make_higher_order_circle(
                &[0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0],
                &[0.0, 1.0, 0.0],
                3.0,
                deg,
            )
            .unwrap();
            assert_eq!(ho.degree(), deg);
            assert!(ho.weights().unwrap().iter().all(|&w| w > 0.0));
            for k in 0..=40 {
                let pt = ho.eval(k as f64 / 40.0).unwrap();
                let r = (pt[0] * pt[0] + pt[1] * pt[1]).sqrt();
                assert!((r - 3.0).abs() < 1e-12);
                assert!((pt[2] - 1.0).abs() < 1e-12);
            }
            let d0 = ho.eval_ders(0.0, 1).unwrap();
            let d1 = ho.eval_ders(1.0, 1).unwrap();
            for d in 0..3 {
                assert!((d0[d] - d1[d]).abs() < 1e-12);
                assert!((d0[3 + d] - d1[3 + d]).abs() < 1e-11);
            }
        }
    }
}
