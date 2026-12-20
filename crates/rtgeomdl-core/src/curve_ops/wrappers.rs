use super::degree_kernels::{degree_reduce_kernel, elevate_degree_kernel, remove_knot_kernel};
use super::kernels::{
    clamp_kernel, decompose_bezier_kernel, eval_corner_cut_kernel, insert_knot_kernel,
    refine_knots_kernel, reverse_kernel, unclamp_kernel,
};
use super::{center_points, unshift_points, ChunkMetric};
use crate::basis::find_span_mult;
use crate::curve::NurbsCurve;
use crate::error::NurbsError;
use crate::homog::{
    geometric_weight_scale, lift_strided_scaled, local_weight_scale, project_strided, HomogCurve,
};
use crate::knot::{is_clamped, is_periodic_knots};
use crate::param::dist as safe_dist;

#[cfg(test)]
pub(super) fn curve_to_homog(curve: &NurbsCurve) -> Result<HomogCurve, NurbsError> {
    HomogCurve::from_euclidean(
        curve.degree(),
        curve.dim(),
        curve.ctrlpts(),
        curve.knots().to_vec(),
        curve.weights(),
    )
}

type CenteredHomog = (HomogCurve, Option<Vec<f64>>, f64, ChunkMetric);

fn curve_to_centered_homog(curve: &NurbsCurve) -> Result<CenteredHomog, NurbsError> {
    match curve.weights() {
        Some(weights) => {
            let dim = curve.dim();
            let (shifted, origin, max_radius) = center_points(curve.ctrlpts(), dim);
            let w_scale = geometric_weight_scale(weights)?;
            let mut pw = vec![0.0_f64; curve.num_ctrlpts() * (dim + 1)];
            lift_strided_scaled(&shifted, weights, dim, None, w_scale, &mut pw)?;
            let w_min = weights
                .iter()
                .map(|&w| w / w_scale)
                .fold(f64::INFINITY, f64::min);
            let hc = HomogCurve {
                degree: curve.degree(),
                dim,
                rational: true,
                pw,
                knots: curve.knots().to_vec(),
            };
            let metric = ChunkMetric {
                chunk_len: dim + 1,
                rational: true,
                global_w_min: w_min,
                global_max_p: max_radius,
            };
            Ok((hc, Some(origin), w_scale, metric))
        }
        None => {
            let hc = HomogCurve::from_euclidean(
                curve.degree(),
                curve.dim(),
                curve.ctrlpts(),
                curve.knots().to_vec(),
                None,
            )?;
            Ok((hc, None, 1.0, ChunkMetric::from_curve(curve)))
        }
    }
}

fn curve_from_centered_homog(
    hc: &HomogCurve,
    origin: Option<&[f64]>,
    w_scale: f64,
) -> Result<NurbsCurve, NurbsError> {
    let (mut ctrlpts, mut weights) = hc.to_euclidean()?;
    if let Some(orig) = origin {
        unshift_points(&mut ctrlpts, hc.dim, orig);
    }
    if let Some(ref mut ws) = weights {
        if w_scale != 1.0
            && w_scale.is_finite()
            && w_scale > 0.0
            && ws.iter().all(|&w| {
                let r = w * w_scale;
                r.is_finite() && r > 0.0
            })
        {
            for w in ws.iter_mut() {
                *w *= w_scale;
            }
        }
    }
    NurbsCurve::new(hc.degree, hc.dim, ctrlpts, hc.knots.clone(), weights)
}

impl NurbsCurve {
    pub fn is_periodic(&self, tol: f64) -> bool {
        let p = self.degree();
        let num_ctrlpts = self.num_ctrlpts();
        if num_ctrlpts < 2 * p || !is_periodic_knots(self.knots(), p, tol) {
            return false;
        }
        let dim = self.dim();
        let ctrlpts = self.ctrlpts();
        let wrap_start = num_ctrlpts - p;
        for j in 0..p {
            let a = &ctrlpts[j * dim..(j + 1) * dim];
            let b = &ctrlpts[(wrap_start + j) * dim..(wrap_start + j + 1) * dim];
            if safe_dist(a, b) > tol {
                return false;
            }
        }
        if let Some(w) = self.weights() {
            for j in 0..p {
                if (w[j] - w[wrap_start + j]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    pub fn insert_knot(&self, u: f64, times: usize) -> Result<NurbsCurve, NurbsError> {
        let (u_min, u_max) = self.domain();
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(NurbsError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
        if times == 0 || (self.is_clamped() && (u == u_min || u == u_max)) {
            return Ok(self.clone());
        }
        let (hc, origin, w_scale, _metric) = curve_to_centered_homog(self)?;
        let (pw, knots) = insert_knot_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, u, times)?;
        curve_from_centered_homog(
            &HomogCurve {
                degree: hc.degree,
                dim: hc.dim,
                rational: hc.rational,
                pw,
                knots,
            },
            origin.as_deref(),
            w_scale,
        )
    }

    pub fn eval_corner_cut(&self, u: f64) -> Result<Vec<f64>, NurbsError> {
        let (hc, origin, _w_scale, _metric) = curve_to_centered_homog(self)?;
        let pt_w = eval_corner_cut_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, u)?;
        if !hc.rational {
            return Ok(pt_w);
        }
        let mut pt = vec![0.0_f64; hc.dim];
        let mut w = [0.0_f64; 1];
        project_strided(&pt_w, hc.dim, &mut pt, &mut w)?;
        if let Some(orig) = origin {
            for d in 0..hc.dim {
                pt[d] += orig[d];
            }
        }
        Ok(pt)
    }

    pub fn refine_knots(&self, new_knots: &[f64]) -> Result<NurbsCurve, NurbsError> {
        if new_knots.is_empty() {
            return Ok(self.clone());
        }
        let (hc, origin, w_scale, _metric) = curve_to_centered_homog(self)?;
        let (pw, knots) = refine_knots_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, new_knots)?;
        curve_from_centered_homog(
            &HomogCurve {
                degree: hc.degree,
                dim: hc.dim,
                rational: hc.rational,
                pw,
                knots,
            },
            origin.as_deref(),
            w_scale,
        )
    }

    pub fn split(&self, u: f64) -> Result<(NurbsCurve, NurbsCurve), NurbsError> {
        let (u_min, u_max) = self.domain();
        if !u.is_finite() || u <= u_min || u >= u_max {
            return Err(NurbsError::InvalidRange {
                reason: "split parameter must lie strictly inside the curve domain",
            });
        }
        let p = self.degree();
        let n = self.num_ctrlpts() - 1;
        let (k, s) = find_span_mult(n, p, u, self.knots())?;
        let r = p.saturating_sub(s);

        let (hc, origin, w_scale, _metric) = curve_to_centered_homog(self)?;
        let ncomp = hc.ncomp();
        let (ins_pw, ins_knots) = insert_knot_kernel(&hc.pw, ncomp, &hc.knots, p, u, r)?;

        let k_new = k + r;
        let split_cp = k_new - p;

        let left_pw = ins_pw[..(split_cp + 1) * ncomp].to_vec();
        let mut left_knots = Vec::with_capacity(k_new + 2);
        left_knots.extend_from_slice(&ins_knots[..=k_new]);
        left_knots.push(u);

        let right_pw = ins_pw[(split_cp * ncomp)..].to_vec();
        let mut right_knots = Vec::with_capacity(ins_knots.len() - (k_new - p + 1) + 1);
        right_knots.push(u);
        right_knots.extend_from_slice(&ins_knots[(k_new - p + 1)..]);

        let left = curve_from_centered_homog(
            &HomogCurve {
                degree: p,
                dim: hc.dim,
                rational: hc.rational,
                pw: left_pw,
                knots: left_knots,
            },
            origin.as_deref(),
            w_scale,
        )?;
        let right = curve_from_centered_homog(
            &HomogCurve {
                degree: p,
                dim: hc.dim,
                rational: hc.rational,
                pw: right_pw,
                knots: right_knots,
            },
            origin.as_deref(),
            w_scale,
        )?;
        Ok((left, right))
    }

    pub fn decompose_bezier(&self) -> Result<Vec<NurbsCurve>, NurbsError> {
        let (hc, origin, w_scale, _metric) = curve_to_centered_homog(self)?;
        let p = hc.degree;
        let segments = decompose_bezier_kernel(&hc.pw, hc.ncomp(), &hc.knots, p)?;
        let mut curves = Vec::with_capacity(segments.len());
        for seg in segments {
            let mut knots = Vec::with_capacity(2 * (p + 1));
            knots.extend(std::iter::repeat_n(seg.u0, p + 1));
            knots.extend(std::iter::repeat_n(seg.u1, p + 1));
            curves.push(curve_from_centered_homog(
                &HomogCurve {
                    degree: p,
                    dim: hc.dim,
                    rational: hc.rational,
                    pw: seg.pw,
                    knots,
                },
                origin.as_deref(),
                w_scale,
            )?);
        }
        Ok(curves)
    }

    pub fn clamp(&self) -> Result<NurbsCurve, NurbsError> {
        if self.is_clamped() {
            return Ok(self.clone());
        }
        let (hc, origin, w_scale, _metric) = curve_to_centered_homog(self)?;
        let (pw, knots) = clamp_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree)?;
        curve_from_centered_homog(
            &HomogCurve {
                degree: hc.degree,
                dim: hc.dim,
                rational: hc.rational,
                pw,
                knots,
            },
            origin.as_deref(),
            w_scale,
        )
    }

    pub fn unclamp(&self) -> Result<NurbsCurve, NurbsError> {
        let (hc, origin, w_scale, _metric) = curve_to_centered_homog(self)?;
        let (pw, knots) = unclamp_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree)?;
        curve_from_centered_homog(
            &HomogCurve {
                degree: hc.degree,
                dim: hc.dim,
                rational: hc.rational,
                pw,
                knots,
            },
            origin.as_deref(),
            w_scale,
        )
    }

    pub fn reverse(&self) -> Result<NurbsCurve, NurbsError> {
        let (rev_ctrlpts, rev_knots) =
            reverse_kernel(self.ctrlpts(), self.dim(), self.knots(), self.degree())?;
        let rev_weights = self.weights().map(|w| w.iter().rev().copied().collect());
        NurbsCurve::new(
            self.degree(),
            self.dim(),
            rev_ctrlpts,
            rev_knots,
            rev_weights,
        )
    }

    pub fn transform_affine(
        &self,
        matrix: &[f64],
        translation: &[f64],
    ) -> Result<NurbsCurve, NurbsError> {
        let dim = self.dim();
        if matrix.len() != dim * dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim * dim,
                actual: matrix.len(),
            });
        }
        if translation.len() != dim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: dim,
                actual: translation.len(),
            });
        }
        for (idx, &v) in matrix.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "affine_matrix",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in translation.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "translation",
                    index: idx,
                    value: v,
                });
            }
        }

        let num_ctrlpts = self.num_ctrlpts();
        let src = self.ctrlpts();
        let mut out_ctrlpts = vec![0.0_f64; src.len()];
        for i in 0..num_ctrlpts {
            let p_in = &src[i * dim..(i + 1) * dim];
            let p_out = &mut out_ctrlpts[i * dim..(i + 1) * dim];
            for r in 0..dim {
                let row = &matrix[r * dim..(r + 1) * dim];
                let mut acc = translation[r];
                for c in 0..dim {
                    acc += row[c] * p_in[c];
                }
                p_out[r] = acc;
            }
        }

        NurbsCurve::new(
            self.degree(),
            dim,
            out_ctrlpts,
            self.knots().to_vec(),
            self.weights().map(|w| w.to_vec()),
        )
    }

    pub fn transform_projective(&self, matrix: &[f64]) -> Result<NurbsCurve, NurbsError> {
        let dim = self.dim();
        let hdim = dim + 1;
        if matrix.len() != hdim * hdim {
            return Err(NurbsError::OutputBufferMismatch {
                expected: hdim * hdim,
                actual: matrix.len(),
            });
        }
        for (idx, &v) in matrix.iter().enumerate() {
            if !v.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context: "projective_matrix",
                    index: idx,
                    value: v,
                });
            }
        }

        let num_ctrlpts = self.num_ctrlpts();
        let mut pw_in = vec![0.0_f64; num_ctrlpts * hdim];
        match self.weights() {
            Some(w) => {
                let w_scale = local_weight_scale(w);
                lift_strided_scaled(self.ctrlpts(), w, dim, None, w_scale, &mut pw_in)?;
            }
            None => {
                let ones = vec![1.0_f64; num_ctrlpts];
                lift_strided_scaled(self.ctrlpts(), &ones, dim, None, 1.0, &mut pw_in)?;
            }
        }

        let mut pw_out = vec![0.0_f64; num_ctrlpts * hdim];
        for i in 0..num_ctrlpts {
            let v_in = &pw_in[i * hdim..(i + 1) * hdim];
            let v_out = &mut pw_out[i * hdim..(i + 1) * hdim];
            for r in 0..hdim {
                let row = &matrix[r * hdim..(r + 1) * hdim];
                let mut acc = 0.0;
                for c in 0..hdim {
                    acc += row[c] * v_in[c];
                }
                v_out[r] = acc;
            }
        }

        let mut out_ctrlpts = vec![0.0_f64; num_ctrlpts * dim];
        let mut out_weights = vec![0.0_f64; num_ctrlpts];
        project_strided(&pw_out, dim, &mut out_ctrlpts, &mut out_weights)?;

        let w0 = out_weights[0];
        let all_equal = out_weights
            .iter()
            .all(|&w| (w - w0).abs() <= 1e-14 * w0.abs());
        let weights_opt = if all_equal && !self.is_rational() {
            None
        } else {
            Some(out_weights)
        };

        NurbsCurve::new(
            self.degree(),
            dim,
            out_ctrlpts,
            self.knots().to_vec(),
            weights_opt,
        )
    }

    pub fn reparameterize_linear(&self, s_min: f64, s_max: f64) -> Result<NurbsCurve, NurbsError> {
        if !s_min.is_finite() || !s_max.is_finite() || s_min >= s_max {
            return Err(NurbsError::DegenerateDomain {
                start: s_min,
                end: s_max,
            });
        }
        let (u_min, u_max) = self.domain();
        let u_span = u_max - u_min;
        let s_span = s_max - s_min;
        let u_finite = u_span.is_finite();
        let s_finite = s_span.is_finite();
        let u_half_span = 0.5 * u_max - 0.5 * u_min;
        let mut new_knots: Vec<f64> = self
            .knots()
            .iter()
            .map(|&u| {
                let t = if u_finite {
                    let du = u - u_min;
                    if du.is_finite() {
                        du / u_span
                    } else {
                        (0.5 * u - 0.5 * u_min) / u_half_span
                    }
                } else {
                    (0.5 * u - 0.5 * u_min) / u_half_span
                };
                if s_finite {
                    s_min + t * s_span
                } else {
                    (1.0 - t) * s_min + t * s_max
                }
            })
            .collect();
        let p = self.degree();
        let num_ctrlpts = self.num_ctrlpts();
        if is_clamped(self.knots(), p) {
            for k in &mut new_knots[..=p] {
                *k = s_min;
            }
            for k in &mut new_knots[num_ctrlpts..] {
                *k = s_max;
            }
        } else {
            new_knots[p] = s_min;
            new_knots[num_ctrlpts] = s_max;
        }
        NurbsCurve::new(
            p,
            self.dim(),
            self.ctrlpts().to_vec(),
            new_knots,
            self.weights().map(|w| w.to_vec()),
        )
    }

    pub fn reparameterize_mobius(
        &self,
        alpha: f64,
        beta: f64,
        gamma: f64,
        delta: f64,
    ) -> Result<NurbsCurve, NurbsError> {
        if !alpha.is_finite() || !beta.is_finite() || !gamma.is_finite() || !delta.is_finite() {
            return Err(NurbsError::InvalidParameters {
                reason: "Mobius coefficients must be finite",
            });
        }
        let det = alpha * delta - beta * gamma;
        if !det.is_finite() || det <= 0.0 {
            return Err(NurbsError::InvalidParameters {
                reason: "Mobius transform requires alpha * delta - beta * gamma > 0",
            });
        }

        let knots = self.knots();
        let first_denom = -gamma * knots[0] + alpha;
        if !first_denom.is_finite() || first_denom == 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "Mobius transform has a pole at a knot value",
            });
        }
        let sign = if first_denom < 0.0 { -1.0 } else { 1.0 };
        let a = alpha * sign;
        let b = beta * sign;
        let g = gamma * sign;
        let d = delta * sign;

        let mut new_knots = Vec::with_capacity(knots.len());
        for &u in knots {
            let denom = -g * u + a;
            if !denom.is_finite() || denom <= 0.0 {
                return Err(NurbsError::InvalidRange {
                    reason: "Mobius transform has a pole inside the knot span",
                });
            }
            let s = (d * u - b) / denom;
            if !s.is_finite() {
                return Err(NurbsError::InvalidRange {
                    reason: "Mobius knot mapping produced a non-finite knot",
                });
            }
            new_knots.push(s);
        }

        let p = self.degree();
        let num_ctrlpts = self.num_ctrlpts();
        let mut log_scales = Vec::with_capacity(num_ctrlpts);
        for i in 0..num_ctrlpts {
            let mut log_prod = 0.0_f64;
            for k in 1..=p {
                let factor = g * new_knots[i + k] + d;
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(NurbsError::InvalidRange {
                        reason: "Mobius transform has a pole in the target parameter domain",
                    });
                }
                log_prod += factor.ln();
            }
            log_scales.push(log_prod);
        }

        let mut log_min = f64::INFINITY;
        let mut log_max = f64::NEG_INFINITY;
        for &ls in &log_scales {
            if ls < log_min {
                log_min = ls;
            }
            if ls > log_max {
                log_max = ls;
            }
        }
        let log_anchor = 0.5 * (log_min + log_max);
        let mut new_weights = Vec::with_capacity(num_ctrlpts);
        for (i, &log_s) in log_scales.iter().enumerate() {
            let base_w = self.weights().map_or(1.0, |w| w[i]);
            let w_i = base_w * (log_s - log_anchor).exp();
            if !w_i.is_finite() || w_i <= 0.0 {
                return Err(NurbsError::NonPositiveWeight {
                    index: i,
                    weight: w_i,
                });
            }
            new_weights.push(w_i);
        }

        let weights_opt = if g == 0.0 && !self.is_rational() {
            None
        } else {
            Some(new_weights)
        };

        NurbsCurve::new(
            p,
            self.dim(),
            self.ctrlpts().to_vec(),
            new_knots,
            weights_opt,
        )
    }

    pub fn remove_knot(
        &self,
        u: f64,
        num: usize,
        tol: f64,
    ) -> Result<(NurbsCurve, usize), NurbsError> {
        if !u.is_finite() {
            return Err(NurbsError::NonFiniteValue {
                context: "u",
                index: 0,
                value: u,
            });
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "knot removal tolerance must be finite and non-negative",
            });
        }
        let (u_min, u_max) = self.domain();
        if num == 0 || u <= u_min || u >= u_max {
            return Ok((self.clone(), 0));
        }

        let p = self.degree();
        let n = self.num_ctrlpts() - 1;
        let (r, s) = find_span_mult(n, p, u, self.knots())?;
        if s == 0 || self.knots()[r] != u {
            return Ok((self.clone(), 0));
        }

        let (hc, origin, w_scale, metric) = curve_to_centered_homog(self)?;
        let (pw, knots, removed) =
            remove_knot_kernel(&hc.pw, hc.ncomp(), &hc.knots, p, r, s, num, tol, metric)?;
        if removed == 0 {
            return Ok((self.clone(), 0));
        }
        let curve = curve_from_centered_homog(
            &HomogCurve {
                degree: p,
                dim: hc.dim,
                rational: hc.rational,
                pw,
                knots,
            },
            origin.as_deref(),
            w_scale,
        )?;
        Ok((curve, removed))
    }

    pub fn elevate_degree(&self, times: usize) -> Result<NurbsCurve, NurbsError> {
        if times == 0 {
            if !self.is_clamped() {
                return Err(NurbsError::UnclampedKnots);
            }
            return Ok(self.clone());
        }
        let (hc, origin, w_scale, metric) = curve_to_centered_homog(self)?;
        let (pw, knots) =
            elevate_degree_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, times, metric)?;
        curve_from_centered_homog(
            &HomogCurve {
                degree: hc.degree + times,
                dim: hc.dim,
                rational: hc.rational,
                pw,
                knots,
            },
            origin.as_deref(),
            w_scale,
        )
    }

    pub fn degree_reduce(&self, tol: f64) -> Result<(NurbsCurve, f64), NurbsError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::InvalidRange {
                reason: "degree reduction tolerance must be finite and non-negative",
            });
        }
        let (hc, origin, w_scale, metric) = curve_to_centered_homog(self)?;
        let (pw, knots, max_err) =
            degree_reduce_kernel(&hc.pw, hc.ncomp(), &hc.knots, hc.degree, tol, metric)?;
        let curve = curve_from_centered_homog(
            &HomogCurve {
                degree: hc.degree - 1,
                dim: hc.dim,
                rational: hc.rational,
                pw,
                knots,
            },
            origin.as_deref(),
            w_scale,
        )?;
        Ok((curve, max_err))
    }
}
