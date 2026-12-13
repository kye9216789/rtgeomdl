use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::roots::solve_2x2_closed_form;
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

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm_sq(a: &[f64]) -> f64 {
    a.iter().map(|&x| x * x).sum()
}

#[inline]
fn norm(a: &[f64]) -> f64 {
    norm_sq(a).sqrt()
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

    let nx = norm(x_axis);
    if nx <= 1e-15 {
        return Err(NurbsError::DegenerateData {
            reason: "x_axis must be non-zero",
        });
    }
    let ux: Vec<f64> = x_axis.iter().map(|&v| v / nx).collect();

    let ny_orig = norm(y_axis);
    if ny_orig <= 1e-15 {
        return Err(NurbsError::DegenerateData {
            reason: "y_axis must be non-zero",
        });
    }
    let proj = dot(y_axis, &ux);
    let y_orth: Vec<f64> = y_axis
        .iter()
        .zip(ux.iter())
        .map(|(&yv, &xv)| yv - proj * xv)
        .collect();
    let ny = norm(&y_orth);
    if ny <= 1e-12 * ny_orig {
        return Err(NurbsError::DegenerateData {
            reason: "x_axis and y_axis must be linearly independent",
        });
    }
    let uy: Vec<f64> = y_orth.iter().map(|&v| v / ny).collect();
    Ok((ux, uy))
}

fn intersect_lines_nd(p0: &[f64], d0: &[f64], p1: &[f64], d1: &[f64]) -> Option<(f64, f64, f64)> {
    let dim = p0.len();
    let a00 = norm_sq(d0);
    let a11 = norm_sq(d1);
    if a00 <= 0.0 || a11 <= 0.0 {
        return None;
    }
    let a01 = -dot(d0, d1);
    let mut diff = vec![0.0_f64; dim];
    for k in 0..dim {
        diff[k] = p1[k] - p0[k];
    }
    let b0 = dot(d0, &diff);
    let b1 = -dot(d1, &diff);

    let (s0, s1) = solve_2x2_closed_form(a00, a01, a01, a11, b0, b1, 1e-12)?;
    let mut gap_sq = 0.0_f64;
    for k in 0..dim {
        let q0 = p0[k] + s0 * d0[k];
        let q1 = p1[k] + s1 * d1[k];
        let e = q0 - q1;
        gap_sq += e * e;
    }
    Some((s0, s1, gap_sq.sqrt()))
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

    let nt0 = norm(t0);
    let nt2 = norm(t2);
    if nt0 == 0.0 || nt2 == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "end tangents must be non-zero",
        });
    }
    let ut0: Vec<f64> = t0.iter().map(|&v| v / nt0).collect();
    let ut2: Vec<f64> = t2.iter().map(|&v| v / nt2).collect();

    let v02: Vec<f64> = (0..dim).map(|d| p2[d] - p0[d]).collect();
    let chord_len = norm(&v02);
    if chord_len == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "conic arc endpoints p0 and p2 must be distinct",
        });
    }
    let u02: Vec<f64> = v02.iter().map(|&v| v / chord_len).collect();
    let dp0: Vec<f64> = (0..dim).map(|d| p[d] - p0[d]).collect();
    let dp2: Vec<f64> = (0..dim).map(|d| p[d] - p2[d]).collect();
    if norm(&dp0) <= 1e-14 * chord_len || norm(&dp2) <= 1e-14 * chord_len {
        return Err(NurbsError::DegenerateData {
            reason: "interior conic point p must be distinct from p0 and p2",
        });
    }

    let cos_t = dot(&ut0, &ut2).abs();
    let coplanar_tol = 1e-7 * chord_len;

    if cos_t >= 1.0 - 1e-12 {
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
    let p1p_len = norm(&v1p);
    if p1p_len <= 1e-14 * chord_len {
        return Err(NurbsError::DegenerateData {
            reason: "interior point coincides with tangent intersection p1",
        });
    }
    let u1p: Vec<f64> = v1p.iter().map(|&v| v / p1p_len).collect();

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
    let p1_minus_p: Vec<f64> = (0..dim).map(|d| p1[d] - p[d]).collect();
    let denom = 2.0 * u * (1.0 - u) * norm_sq(&p1_minus_p);
    if denom <= 1e-30 * chord_len * chord_len {
        return Err(NurbsError::DegenerateData {
            reason: "degenerate denominator in conic weight calculation",
        });
    }
    let num = (1.0 - u) * (1.0 - u) * dot(&dp0, &p1_minus_p) + u * u * dot(&dp2, &p1_minus_p);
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
        let denom = norm(&v10) * norm(&v12);
        let cos_ang = if denom > 0.0 {
            (dot(&v10, &v12) / denom).clamp(-1.0, 1.0)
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
    Ok((w1 * w1) / (w0 * w2))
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
    let len02 = norm(&v02);
    if len02 == 0.0 {
        return Ok(ConicType::Degenerate);
    }

    if w1 == 0.0 {
        let len1 = norm(p1);
        if len1 <= 1e-14 * len02 {
            return Ok(ConicType::Line);
        }
        let cos_orth = dot(p1, &v02).abs() / (len1 * len02);
        if cos_orth <= 1e-9 && (len1 - 0.5 * len02).abs() <= 1e-9 * len02 {
            return Ok(ConicType::Circle);
        }
        return Ok(ConicType::Ellipse);
    }

    let v01: Vec<f64> = (0..dim).map(|d| p1[d] - p0[d]).collect();
    let v12: Vec<f64> = (0..dim).map(|d| p2[d] - p1[d]).collect();
    let len01 = norm(&v01);
    let len12 = norm(&v12);
    if len01 <= 1e-14 * len02 || len12 <= 1e-14 * len02 {
        return Ok(ConicType::Line);
    }
    let cos_col = dot(&v01, &v12).abs() / (len01 * len12);
    if (1.0 - cos_col).abs() <= 1e-12 {
        return Ok(ConicType::Line);
    }

    if (k - 1.0).abs() <= 1e-10 {
        return Ok(ConicType::Parabola);
    }
    if k > 1.0 {
        return Ok(ConicType::Hyperbola);
    }

    let v10: Vec<f64> = (0..dim).map(|d| p0[d] - p1[d]).collect();
    let cos_apex = (dot(&v10, &v12) / (len01 * len12)).clamp(-1.0, 1.0);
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

fn normalize_implicit_coeffs(mut coeffs: [f64; 6]) -> Result<[f64; 6], NurbsError> {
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
    let [a, b, c, d, e, f] = coeffs;
    let s2 = scale * scale;
    let an = a * s2;
    let bn = b * s2;
    let cn = c * s2;
    let dn = (2.0 * a * cx + b * cy + d) * scale;
    let en = (b * cx + 2.0 * c * cy + e) * scale;
    let fn_val = a * cx * cx + b * cx * cy + c * cy * cy + d * cx + e * cy + f;
    normalize_implicit_coeffs([an, bn, cn, dn, en, fn_val])
}

fn transform_implicit_from_normalized(
    coeffs_n: [f64; 6],
    cx: f64,
    cy: f64,
    scale: f64,
) -> Result<[f64; 6], NurbsError> {
    let [an, bn, cn, dn, en, fn_val] = coeffs_n;
    let inv_s = 1.0 / scale;
    let inv_s2 = inv_s * inv_s;
    let a = an * inv_s2;
    let b = bn * inv_s2;
    let c = cn * inv_s2;
    let d = -2.0 * a * cx - b * cy + dn * inv_s;
    let e = -b * cx - 2.0 * c * cy + en * inv_s;
    let f = a * cx * cx + b * cx * cy + c * cy * cy - dn * inv_s * cx - en * inv_s * cy + fn_val;
    normalize_implicit_coeffs([a, b, c, d, e, f])
}

pub fn classify_implicit_conic(coeffs: [f64; 6]) -> Result<ConicType, NurbsError> {
    validate_finite_slice(&coeffs, "implicit_conic")?;
    let total_norm = norm(&coeffs);
    if total_norm == 0.0 {
        return Ok(ConicType::Degenerate);
    }
    let [a, b, c, d, e, f] = coeffs;
    let quad_sq = a * a + b * b + c * c;
    let quad_norm = quad_sq.sqrt();
    let lin_norm = (d * d + e * e).sqrt();
    if quad_norm == 0.0 {
        return Ok(if lin_norm > 0.0 {
            ConicType::Line
        } else {
            ConicType::Degenerate
        });
    }

    let disc = b * b - 4.0 * a * c;
    let disc_ratio = disc / quad_sq;

    if disc_ratio.abs() <= 1e-10 {
        if lin_norm == 0.0 {
            return Ok(ConicType::Degenerate);
        }
        let hb = 0.5 * b;
        let (vx, vy) = if a.abs() >= c.abs() {
            let n = (a * a + hb * hb).sqrt();
            (a / n, hb / n)
        } else {
            let n = (hb * hb + c * c).sqrt();
            (hb / n, c / n)
        };
        let dq = -d * vy + e * vx;
        if dq.abs() <= 1e-12 * lin_norm {
            return Ok(ConicType::Degenerate);
        }
        return Ok(ConicType::Parabola);
    }

    let delta = a * c - 0.25 * b * b;
    let xc = (0.25 * b * e - 0.5 * c * d) / delta;
    let yc = (0.25 * b * d - 0.5 * a * e) / delta;
    if !xc.is_finite() || !yc.is_finite() {
        return Ok(ConicType::Degenerate);
    }
    let f_c = f + 0.5 * (d * xc + e * yc);
    let f_scale = f.abs() + 0.5 * ((d * xc).abs() + (e * yc).abs());
    if !f_c.is_finite() || f_scale == 0.0 || f_c.abs() <= 1e-14 * f_scale {
        return Ok(ConicType::Degenerate);
    }

    if disc > 0.0 {
        Ok(ConicType::Hyperbola)
    } else if f_c * (a + c) >= 0.0 {
        Ok(ConicType::Degenerate)
    } else if (a - c).abs() <= 1e-9 * (a.abs() + c.abs()) && b.abs() <= 1e-9 * (a.abs() + c.abs()) {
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

    let cx = (p0[0] + p2[0] + p_mid[0]) / 3.0;
    let cy = (p0[1] + p2[1] + p_mid[1]) / 3.0;
    let r0 = ((p0[0] - cx).powi(2) + (p0[1] - cy).powi(2)).sqrt();
    let r2 = ((p2[0] - cx).powi(2) + (p2[1] - cy).powi(2)).sqrt();
    let rm = ((p_mid[0] - cx).powi(2) + (p_mid[1] - cy).powi(2)).sqrt();
    let scale = r0.max(r2).max(rm);
    if !scale.is_finite() || scale == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "conic arc endpoints and midpoint are collapsed",
        });
    }
    let inv_s = 1.0 / scale;
    let p0_n = [(p0[0] - cx) * inv_s, (p0[1] - cy) * inv_s];
    let p2_n = [(p2[0] - cx) * inv_s, (p2[1] - cy) * inv_s];
    let pmid_n = [(p_mid[0] - cx) * inv_s, (p_mid[1] - cy) * inv_s];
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

    let c1 = 4.0 * w1 * w1;
    let c2 = w0 * w2;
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
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for i in 0..n_all {
        cx += cp_all[2 * i];
        cy += cp_all[2 * i + 1];
    }
    cx /= n_all as f64;
    cy /= n_all as f64;
    let mut scale = 0.0_f64;
    for i in 0..n_all {
        let r = ((cp_all[2 * i] - cx).powi(2) + (cp_all[2 * i + 1] - cy).powi(2)).sqrt();
        scale = scale.max(r);
    }
    if !scale.is_finite() || scale == 0.0 {
        return Err(NurbsError::DegenerateData {
            reason: "rational quadratic control polygon is collapsed",
        });
    }
    let inv_s = 1.0 / scale;

    let extract_norm = |seg: &NurbsCurve| -> Result<[f64; 6], NurbsError> {
        let cp = seg.ctrlpts();
        let p0 = [(cp[0] - cx) * inv_s, (cp[1] - cy) * inv_s];
        let p1 = [(cp[2] - cx) * inv_s, (cp[3] - cy) * inv_s];
        let p2 = [(cp[4] - cx) * inv_s, (cp[5] - cy) * inv_s];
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
