use crate::basis::ScaledF64;
use crate::bezier::binomial;
use crate::error::NurbsError;

// Screen the numerator of R' before contracting with controls. A
// stationary rational basis need not be stationary before weighting.
// This only selects precision, never rounds a small tangent to zero.
pub(crate) fn stationary_quotient(value: &[f64], deriv: &[f64], w: f64, dw: f64) -> bool {
    value.iter().zip(deriv).any(|(&b, &db)| {
        let x = db * w;
        let y = b * dw;
        b != 0.0
            && (!x.is_finite()
                || !y.is_finite()
                || (x - y).abs() <= f64::EPSILON.sqrt() * x.abs().max(y.abs()))
    })
}

// A coordinate supported by one control is itself a multiple of a
// rational basis. Its zero neighbors do not enter nonzero range bounds.
pub(crate) fn single_control_axis(local: &[f64], dim: usize) -> bool {
    local.contains(&0.0) && (0..dim).any(|d| single_coordinate(&local[d..], dim))
}

pub(crate) fn single_coordinate(axis: &[f64], dim: usize) -> bool {
    axis.iter().step_by(dim).filter(|&&v| v != 0.0).take(2).count() == 1
}

// Strip a common odd significand before taking denominator powers.
// Every finite positive binary64 weight is an integer times a power
// of two. Dividing by this gcd is exact in scaled representation.
fn common_weight_factor(weights: &[f64]) -> ScaledF64 {
    let mut gcd = 0;
    for &w in weights {
        let bits = w.to_bits();
        let mut mantissa = bits & ((1u64 << 52) - 1);
        if bits >> 52 != 0 {
            mantissa |= 1u64 << 52;
        }
        if mantissa == 0 {
            continue;
        }
        mantissa >>= mantissa.trailing_zeros();
        while mantissa != 0 {
            (gcd, mantissa) = (mantissa, gcd % mantissa);
        }
        if gcd == 1 {
            break;
        }
    }
    ScaledF64::from_f64(gcd.max(1) as f64)
}

/// Exceptional A4.2 path. Divide each weighted basis jet before multiplying
/// by controls. The dominant value basis is recovered by partition of unity
/// for derivatives, avoiding subtraction of two nearly equal quotient terms.
fn scaled_rational_rows(
    mut rows: Vec<ScaledF64>,
    n: usize,
    weights: Option<&[f64]>,
    order: usize,
) -> Vec<ScaledF64> {
    use ScaledF64 as S;
    if let Some(w) = weights.filter(|w| w.iter().any(|&v| v != w[0])) {
        let factor = common_weight_factor(w);
        let weights: Vec<_> = w.iter().map(|&x| S::from_f64(x).div(factor)).collect();
        scaled_quotient_rows(&mut rows, &weights, order);
    }
    debug_assert_eq!(rows.len() % n, 0);
    rows
}

fn scaled_quotient_rows(rows: &mut Vec<ScaledF64>, w: &[ScaledF64], order: usize) {
    use ScaledF64 as S;
    let n = w.len();
    let du = rows.len() / n - 1;
    let mut denom = vec![S::ZERO; du + 1];
    for (row, total) in rows.chunks_exact(n).zip(&mut denom) {
        *total = scaled_sum(row.iter().zip(w).map(|(&v, &weight)| v.mul(weight)));
    }
    rows.resize((order + 1) * n, S::ZERO);
    // Fraction-free Leibniz recurrence. Keep P_k = W^(k+1) (B_j/W)^(k)
    // until all orders are formed. A rounded lower quotient can turn
    // exact stationarity into a spurious multiplier of a large control.
    let mut powers = Vec::with_capacity(order + 2);
    powers.push(S::from_f64(1.0));
    for k in 0..=order {
        powers.push(powers[k].mul(denom[0]));
    }
    for k in 1..=order {
        for j in 0..n {
            let pos = k * n + j;
            let leading = rows[pos].mul(powers[k]);
            let terms = (1..=k.min(du)).map(|i| {
                let factor = denom[i].mul(powers[i - 1]).mul(S::from_f64(binomial(k, i)));
                S::ZERO.sub(factor.mul(rows[(k - i) * n + j]))
            });
            rows[pos] = scaled_sum(std::iter::once(leading).chain(terms));
        }
    }
    // Factor w_j out of every order so its rounding cannot perturb
    // cancellation. Restore the dominant column via partition of unity.
    let mut pivot = 0;
    for (k, (row, &power)) in rows.chunks_exact_mut(n).zip(&powers[1..]).enumerate() {
        for (v, &weight) in row.iter_mut().zip(w) {
            *v = v.mul(weight);
        }
        if k == 0 {
            pivot = largest_scaled(row);
        } else {
            row[pivot] = S::ZERO;
            row[pivot] = S::ZERO.sub(scaled_sum(row.iter().copied()));
        }
        for v in row {
            *v = v.div(power);
        }
    }
}

/// Keep the quotient on the exact input grid when an individually
/// stationary coefficient can dominate the error of a contraction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn curve_shape_rows(
    first: usize,
    knots: &[f64],
    t: f64,
    n: usize,
    order: usize,
    weights: Option<&[f64]>,
    controls: &[f64],
    dim: usize,
) -> Vec<ScaledF64> {
    let p = n - 1;
    let (max, min) = cp_scale_bounds(controls);
    if let Some(w) = weights.filter(|w| {
        p > 1
            && order > 0
            && w.iter().any(|&x| x != w[0])
            && (order > p || min < f64::EPSILON.sqrt() * max || single_control_axis(controls, dim))
    }) {
        let (rows, unit) = crate::basis::integer_basis_jet(first, p, knots, t, p.min(order));
        return integer_quotient_rows(rows, unit, w, order, None);
    }
    let rows = crate::basis::scaled_basis_jet(first + p, t, knots, p, p.min(order));
    scaled_rational_rows(rows, n, weights, order)
}

/// Bound all remaining physical derivative orders, including their use
/// in the pullback. A zero or subnormal derivative alone proves nothing
/// about the next order.
///
/// Let A be the weighted polynomial basis vector, W = sum A, R = A/W.
/// Choose rho = 2^s so ||A^(i)||_1 / W <= rho^i for every i > 0.
/// Taylor division then gives ||R^(k)||_1 / k! <= (2 rho)^k by induction:
/// the numerator term contributes at most rho^k and the denominator
/// terms contribute at most sum_{i=1..k} rho^i (2 rho)^(k-i).
/// Replacing k! by order^k gives a single geometric bound for the jet.
fn retained_quotient_order(
    rows: &[num_bigint::BigInt],
    n: usize,
    unit: i32,
    denominator_bits: u64,
    order: usize,
) -> usize {
    use num_bigint::BigUint;
    if order == 0 {
        return 0;
    }
    let mut s = i64::MIN;
    for (i, row) in rows.chunks_exact(n).enumerate().skip(1) {
        let norm: BigUint = row.iter().map(|v| v.magnitude()).sum();
        if norm.bits() == 0 {
            continue;
        }
        // norm < 2^bits, W >= 2^(bits(W)-1). Each derivative
        // restores one inverse grid unit. Round the exponent upward.
        let e = norm.bits() as i64 + 1 - denominator_bits as i64;
        let ceil = -(-e).div_euclid(i as i64);
        s = s.max(ceil - i64::from(unit));
    }
    if s == i64::MIN {
        return 0;
    }
    let decay = -(s + 1 + i64::from(order.next_power_of_two().ilog2()));
    if decay <= 0 {
        return order;
    }

    // The largest amplification is the weight adjoint of order k:
    // dC/dw_j = R_j (P_j - C) / w_j. Leibniz costs at most k+2
    // copies of the same majorant, times the largest control and
    // cotangent (<2^1024 each), and inverse weight (<=2^1074).
    // A sample contains fewer than 2^usize::BITS cotangent entries.
    // Keep even the half-minimum-subnormal boundary (2^-1075).
    let guard = 1075 + 2 * 1024 + 1074 + i64::from(usize::BITS)
        + i64::from((order + 2).next_power_of_two().ilog2());
    order.min((guard / decay) as usize)
}

/// At a binary64 midpoint a parameter perturbation can be smaller
/// than both retained significands. Contract on the original grids
/// and compare twice the exact remainder with the denominator.
pub(crate) fn round_curve_midpoints(
    rows: Vec<num_bigint::BigInt>,
    unit: i32,
    weights: &[f64],
    controls: &[f64],
    indices: &[usize],
    out: &mut [f64],
) {
    use num_bigint::{BigInt, Sign};
    use num_integer::Integer;
    let dim = controls.len() / weights.len();
    let (cp, cp_unit) = crate::basis::integer_grid(controls.iter().copied());
    let last = indices[indices.len() - 1] / dim;
    let mut pending = indices.iter().copied().peekable();
    let mut round = |k: usize, row: &[BigInt], power: &BigInt, affine: Option<(&BigInt, &BigInt)>| {
        while let Some(index) = pending.next_if(|i| *i / dim == k || affine.is_some()) {
            let target = index / dim;
            let d = index % dim;
            let mut dot: BigInt = row
                .iter()
                .zip(cp[d..].iter().step_by(dim))
                .map(|(a, b)| a * b)
                .sum();
            // Once W is affine and k reaches the degree, contract
            // first. Advance only requested components by
            // (target!/k!) (-W'/W)^(target-k) in grid units.
            let mut divisor = power.clone();
            if let Some((slope, value)) = affine.filter(|_| target > k) {
                let gcd = slope.gcd(value);
                let steps = (target - k) as u32;
                dot *= (-slope / &gcd).pow(steps);
                dot *= (k + 1..=target).map(BigInt::from).product::<BigInt>();
                divisor *= (value / gcd).pow(steps);
            }
            let shift = 1074 + cp_unit - unit * target as i32;
            let num = dot.magnitude() << shift.max(0) as usize;
            let den = divisor.magnitude() << (-shift).max(0) as usize;
            let (q, rem) = num.div_rem(&den);
            let twice = rem << 1usize;
            let up = twice > den || (twice == den && q.is_odd());
            let sign = if dot.sign() == Sign::Minus { -1.0 } else { 1.0 };
            if let Ok(bits) = u64::try_from(q) {
                if bits < 1 << 52 {
                    out[index] = sign * f64::from_bits(bits + u64::from(up));
                }
            }
        }
    };
    integer_quotient_rows(rows, unit, weights, last, Some(&mut round));
}

type ExactRowVisitor<'a> = dyn FnMut(
    usize,
    &[num_bigint::BigInt],
    &num_bigint::BigInt,
    Option<(&num_bigint::BigInt, &num_bigint::BigInt)>,
) + 'a;

/// For weighted A_j and W=sum A_j, store W^(k+1) (A_j/W)^(k).
/// The common denominator of the basis and the weight unit cancel.
pub(crate) fn integer_quotient_rows(
    mut rows: Vec<num_bigint::BigInt>,
    unit: i32,
    weights: &[f64],
    order: usize,
    mut visit: Option<&mut ExactRowVisitor<'_>>,
) -> Vec<ScaledF64> {
    use num_bigint::BigInt;
    use ScaledF64 as S;
    let n = weights.len();
    let (w, _) = crate::basis::integer_grid(weights.iter().copied());
    for (j, a) in rows.iter_mut().enumerate() {
        *a *= &w[j % n];
    }
    let denom: Vec<BigInt> = rows.chunks_exact(n).map(|r| r.iter().sum()).collect();
    let order = retained_quotient_order(&rows, n, unit, denom[0].bits(), order);
    let du = (denom.len() - 1).min(order);
    let mut powers = vec![BigInt::from(1)];
    for i in 0..du {
        powers.push(&powers[i] * &denom[0]);
    }
    let mut power = BigInt::from(1);
    let mut out = if visit.is_some() {
        Vec::new()
    } else {
        Vec::with_capacity(n * (order + 1))
    };
    // Only the last du numerator rows are needed by Leibniz's rule.
    let mut history = vec![BigInt::ZERO; (du + 1) * n];
    // Once the numerator is exhausted, an exactly affine denominator
    // leaves a single product, with no further subtractive cancellation.
    let affine = order > du && denom.iter().skip(2).all(|d| d == &BigInt::ZERO);
    let exact_end = if affine { du } else { order };
    for k in 0..=exact_end {
        let pos = (k % (du + 1)) * n;
        for j in 0..n {
            history[pos + j] = if k <= du {
                &rows[k * n + j] * &power
            } else {
                BigInt::ZERO
            };
        }
        let mut choose = BigInt::from(1);
        for i in 1..=du.min(k) {
            choose = choose * (k + 1 - i) / i;
            let coeff = &choose * &denom[i] * &powers[i - 1];
            let prev = ((k - i) % (du + 1)) * n;
            for j in 0..n {
                let term = &coeff * &history[prev + j];
                history[pos + j] -= term;
            }
        }
        power *= &denom[0];
        if let Some(f) = visit.as_mut() {
            let tail = (affine && k == du).then(|| (&denom[1], &denom[0]));
            f(k, &history[pos..pos + n], &power, tail);
            continue;
        }
        let scale = S::from_integer(&power, 0);
        out.extend(
            history[pos..pos + n]
                .iter()
                .map(|v| S::from_integer(v, -unit * k as i32).div(scale)),
        );
    }
    if visit.is_none() && affine && denom[1] != BigInt::ZERO {
        let ratio = S::from_integer(&(-&denom[1]), -unit).div(S::from_integer(&denom[0], 0));
        for k in du + 1..=order {
            let factor = ratio.mul(S::from_f64(k as f64));
            for j in 0..n {
                out.push(out[(k - 1) * n + j].mul(factor));
            }
        }
    }
    out
}

/// Keep a lost low-order contribution when large terms cancel later.
pub(crate) fn scaled_sum(values: impl Iterator<Item = ScaledF64>) -> ScaledF64 {
    let mut sum = ScaledF64::ZERO;
    let mut correction = ScaledF64::ZERO;
    for x in values {
        let next = sum.add(x);
        let error = if x.larger_abs(sum) {
            x.sub(next).add(sum)
        } else {
            sum.sub(next).add(x)
        };
        correction = correction.add(error);
        sum = next;
    }
    sum.add(correction)
}

/// Contract one component with an origin selected for this derivative.
pub(crate) fn scaled_component(
    row: &[ScaledF64],
    controls: &[f64],
    dim: usize,
    d: usize,
    origin: ScaledF64,
) -> ScaledF64 {
    scaled_sum(row.iter().enumerate().map(|(j, &nd)| {
        let x = ScaledF64::from_f64(controls[j * dim + d]);
        nd.mul(x.sub(origin))
    }))
}

pub(crate) fn scaled_curve_jet(
    rows: Vec<ScaledF64>,
    controls: &[f64],
    dim: usize,
    out: &mut [f64],
    context: &'static str,
    scale_h: f64,
) -> Result<Vec<usize>, NurbsError> {
    use ScaledF64 as S;
    let n = controls.len() / dim;

    let mut midpoints = Vec::new();
    let scale = S::from_f64(scale_h);
    let mut power = S::from_f64(1.0);
    out.fill(0.0);
    for (k, row) in rows.chunks_exact(n).enumerate() {
        if k > 0 && scale_h != 1.0 {
            power = power.mul(scale);
        }
        let anchor = largest_scaled(row);
        for d in 0..dim {
            let origin = if k == 0 {
                S::ZERO
            } else {
                S::from_f64(controls[anchor * dim + d])
            };
            let sum = scaled_component(row, controls, dim, d, origin);
            let index = k * dim + d;
            let sum = if scale_h == 1.0 { sum } else { sum.mul(power) };
            if scale_h == 1.0 && sum.subnormal_midpoint() {
                midpoints.push(index);
            }
            let value = sum.to_f64();
            if !value.is_finite() {
                return Err(NurbsError::NonFiniteValue {
                    context,
                    index,
                    value,
                });
            }
            out[index] = value;
        }
    }
    Ok(midpoints)
}

pub(crate) fn largest_scaled(row: &[ScaledF64]) -> usize {
    let mut best = 0;
    for j in 1..row.len() {
        if row[j].larger_abs(row[best]) {
            best = j;
        }
    }
    best
}

#[derive(Debug, Clone, PartialEq)]
pub struct HomogCurve {
    pub degree: usize,
    pub dim: usize,
    pub rational: bool,
    pub pw: Vec<f64>,
    pub knots: Vec<f64>,
}

impl HomogCurve {
    #[inline]
    pub fn ncomp(&self) -> usize {
        self.dim + usize::from(self.rational)
    }

    #[inline]
    pub fn num_ctrlpts(&self) -> usize {
        self.pw.len() / self.ncomp()
    }

    pub fn from_euclidean(
        degree: usize,
        dim: usize,
        ctrlpts: &[f64],
        knots: Vec<f64>,
        weights: Option<&[f64]>,
    ) -> Result<Self, NurbsError> {
        if dim == 0 {
            return Err(NurbsError::InvalidDimension { dim });
        }
        if ctrlpts.is_empty() {
            return Err(NurbsError::EmptyControlPoints);
        }
        if ctrlpts.len() % dim != 0 {
            return Err(NurbsError::ControlPointsShapeMismatch {
                dim,
                actual: ctrlpts.len(),
            });
        }
        let n_pts = ctrlpts.len() / dim;
        match weights {
            Some(w) => {
                let mut pw = vec![0.0_f64; n_pts * (dim + 1)];
                lift_strided(ctrlpts, w, dim, &mut pw)?;
                Ok(Self {
                    degree,
                    dim,
                    rational: true,
                    pw,
                    knots,
                })
            }
            None => Ok(Self {
                degree,
                dim,
                rational: false,
                pw: ctrlpts.to_vec(),
                knots,
            }),
        }
    }

    pub fn to_euclidean(&self) -> Result<(Vec<f64>, Option<Vec<f64>>), NurbsError> {
        if !self.rational {
            return Ok((self.pw.clone(), None));
        }
        let n_pts = self.num_ctrlpts();
        let mut ctrlpts = vec![0.0_f64; n_pts * self.dim];
        let mut weights = vec![0.0_f64; n_pts];
        project_strided(&self.pw, self.dim, &mut ctrlpts, &mut weights)?;
        Ok((ctrlpts, Some(weights)))
    }
}

#[inline]
pub(crate) fn exact_pow2(exp: i32) -> f64 {
    let e = exp.clamp(-1074, 1023);
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << ((e + 1074) as u32))
    }
}

#[inline]
pub(crate) fn binary_exp(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased != 0 {
        biased - 1023
    } else {
        let mant = bits & ((1_u64 << 52) - 1);
        -1022 - (mant.leading_zeros() as i32 - 11)
    }
}

#[inline]
pub(crate) fn pow2_weight_scale(w_min: f64, w_max: f64) -> f64 {
    if w_min >= 1e-30 && w_max <= 1e30 {
        return 1.0;
    }
    if w_min <= 0.0 || !w_max.is_finite() {
        return 1.0;
    }
    let e_min = binary_exp(w_min);
    let e_max = binary_exp(w_max);
    let e_mid = (e_min + e_max) / 2;
    exact_pow2(e_mid)
}

#[inline]
pub(crate) fn pow2_max_scale(w_max: f64) -> f64 {
    if w_max <= 0.0 || !w_max.is_finite() {
        return 1.0;
    }
    exact_pow2(binary_exp(w_max))
}

#[inline]
pub(crate) fn pow2_ceil_scale(w_max: f64) -> (f64, bool, i32) {
    if w_max <= 0.0 || !w_max.is_finite() {
        return (1.0, false, 0);
    }
    let e = binary_exp(w_max);
    let s = exact_pow2(e);
    if w_max > s {
        if e < 1023 {
            (exact_pow2(e + 1), false, e + 1)
        } else {
            (s, true, e + 1)
        }
    } else {
        (s, false, e)
    }
}

#[cfg(feature = "diff")]
#[inline]
pub(crate) fn scale_pow2(mut val: f64, mut exp2: i32) -> f64 {
    if val == 0.0 || exp2 == 0 || !val.is_finite() {
        return val;
    }
    while exp2 > 0 {
        let step = exp2.min(1023);
        val *= exact_pow2(step);
        exp2 -= step;
        if !val.is_finite() {
            return val;
        }
    }
    while exp2 < 0 {
        let step = exp2.max(-1022);
        val *= exact_pow2(step);
        exp2 -= step;
        if val == 0.0 {
            return 0.0;
        }
    }
    val
}

#[cfg(feature = "diff")]
#[inline]
pub(crate) fn scale_pow2_i64(val: f64, exp2: i64) -> f64 {
    if val == 0.0 || exp2 == 0 || !val.is_finite() {
        return val;
    }
    if exp2 > 2200 {
        return if val.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if exp2 < -2200 {
        return 0.0;
    }
    scale_pow2(val, exp2 as i32)
}

#[cfg(feature = "diff")]
#[inline]
pub(crate) fn div_pow_k_pow2(val: f64, h: f64, k: usize, exp2: i64) -> f64 {
    if val == 0.0 || !val.is_finite() {
        return val;
    }
    if h == 1.0 || k == 0 {
        return scale_pow2_i64(val, exp2);
    }
    let v_exp = binary_exp(val.abs()) as i64;
    let mut acc = scale_pow2_i64(val, -v_exp);
    let h_exp = binary_exp(h) as i64;
    let h_mant = scale_pow2_i64(h, -h_exp);
    let mut total_exp = v_exp + exp2 - (k as i64) * h_exp;
    for _ in 0..k {
        acc /= h_mant;
        let ae = binary_exp(acc.abs());
        if ae.abs() > 256 {
            acc = scale_pow2_i64(acc, -(ae as i64));
            total_exp += ae as i64;
        }
    }
    scale_pow2_i64(acc, total_exp)
}

#[inline]
pub(crate) fn cp_scale_bounds(ctrlpts: &[f64]) -> (f64, f64) {
    let mut max_abs = 0.0_f64;
    let mut min_nz = f64::INFINITY;
    for &v in ctrlpts {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        if a > 0.0 && a < min_nz {
            min_nz = a;
        }
    }
    (max_abs, min_nz)
}

#[inline]
pub(crate) fn cp_needs_weight_norm(max_abs: f64, min_nz: f64) -> bool {
    max_abs > 1e100 || (min_nz.is_finite() && min_nz < 1e-200)
}

#[inline]
pub(crate) fn geometric_weight_scale(weights: &[f64]) -> Result<f64, NurbsError> {
    if weights.is_empty() {
        return Ok(1.0);
    }
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w <= 0.0 {
            return Err(NurbsError::NonPositiveWeight {
                index: i,
                weight: w,
            });
        }
        if w < w_min {
            w_min = w;
        }
        if w > w_max {
            w_max = w;
        }
    }
    Ok(pow2_weight_scale(w_min, w_max))
}

#[inline]
pub(crate) fn local_weight_scale(weights: &[f64]) -> f64 {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for &w in weights {
        if w < w_min {
            w_min = w;
        }
        if w > w_max {
            w_max = w;
        }
    }
    pow2_weight_scale(w_min, w_max)
}

pub(crate) fn lift_strided_scaled(
    ctrlpts: &[f64],
    weights: &[f64],
    dim: usize,
    center: Option<&[f64]>,
    w_scale: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    if ctrlpts.len() % dim != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim,
            actual: ctrlpts.len(),
        });
    }
    let n_pts = ctrlpts.len() / dim;
    if weights.len() != n_pts {
        return Err(NurbsError::InvalidWeightsLength {
            expected: n_pts,
            actual: weights.len(),
        });
    }
    let ncomp = dim + 1;
    let expected_out = n_pts * ncomp;
    if out.len() != expected_out {
        return Err(NurbsError::OutputBufferMismatch {
            expected: expected_out,
            actual: out.len(),
        });
    }
    let scale = if w_scale.is_finite() && w_scale > 0.0 {
        w_scale
    } else {
        1.0
    };
    for (i, &w_raw) in weights.iter().enumerate() {
        if !w_raw.is_finite() || w_raw <= 0.0 {
            return Err(NurbsError::NonPositiveWeight {
                index: i,
                weight: w_raw,
            });
        }
        let w = w_raw / scale;
        let src = i * dim;
        let dst = i * ncomp;
        if let Some(c) = center {
            for d in 0..dim {
                out[dst + d] = (ctrlpts[src + d] - c[d]) * w;
            }
        } else {
            for d in 0..dim {
                out[dst + d] = ctrlpts[src + d] * w;
            }
        }
        out[dst + dim] = w;
    }
    Ok(())
}

pub fn lift_strided(
    ctrlpts: &[f64],
    weights: &[f64],
    dim: usize,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    lift_strided_scaled(ctrlpts, weights, dim, None, 1.0, out)
}

pub fn project_strided(
    pw: &[f64],
    dim: usize,
    ctrlpts_out: &mut [f64],
    weights_out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    let ncomp = dim + 1;
    if pw.len() % ncomp != 0 {
        return Err(NurbsError::ControlPointsShapeMismatch {
            dim: ncomp,
            actual: pw.len(),
        });
    }
    let n_pts = pw.len() / ncomp;
    if ctrlpts_out.len() != n_pts * dim {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n_pts * dim,
            actual: ctrlpts_out.len(),
        });
    }
    if weights_out.len() != n_pts {
        return Err(NurbsError::OutputBufferMismatch {
            expected: n_pts,
            actual: weights_out.len(),
        });
    }

    for (i, w_slot) in weights_out.iter_mut().enumerate() {
        let src = i * ncomp;
        let w = pw[src + dim];
        if !w.is_finite() || w <= 0.0 {
            return Err(NurbsError::NonPositiveWeight {
                index: i,
                weight: w,
            });
        }
        let inv_w = 1.0 / w;
        let dst = i * dim;
        if inv_w.is_finite() {
            for d in 0..dim {
                ctrlpts_out[dst + d] = pw[src + d] * inv_w;
            }
        } else {
            for d in 0..dim {
                ctrlpts_out[dst + d] = pw[src + d] / w;
            }
        }
        *w_slot = w;
    }
    Ok(())
}

const PASCAL: [[f64; 5]; 5] = [
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0, 0.0],
    [1.0, 2.0, 1.0, 0.0, 0.0],
    [1.0, 3.0, 3.0, 1.0, 0.0],
    [1.0, 4.0, 6.0, 4.0, 1.0],
];

#[inline(always)]
fn rat_deriv_quotient_1d_fixed<const D: usize, const R: usize>(
    ad_flat: &[f64],
    wd: &[f64],
    inv_w0: f64,
    out: &mut [f64],
) {
    for (k, pascal_row) in PASCAL.iter().enumerate().take(R) {
        let row_k = k * D;
        let mut acc: [f64; D] = std::array::from_fn(|d| ad_flat[row_k + d]);
        for (i_m1, &wi) in wd[1..=k].iter().enumerate() {
            if wi == 0.0 {
                continue;
            }
            let i = i_m1 + 1;
            let coeff = pascal_row[i] * wi;
            let prev = (k - i) * D;
            for d in 0..D {
                let p = out[prev + d];
                if p != 0.0 {
                    acc[d] -= coeff * p;
                }
            }
        }
        for d in 0..D {
            out[row_k + d] = acc[d] * inv_w0;
        }
    }
}

#[inline(always)]
fn rat_deriv_quotient_2d_fixed<const D: usize, const NU: usize, const NV: usize>(
    ad_flat: &[f64],
    wd_flat: &[f64],
    inv_w00: f64,
    out: &mut [f64],
) {
    for (k, pascal_k) in PASCAL.iter().enumerate().take(NU) {
        for (l, pascal_l) in PASCAL.iter().enumerate().take(NV) {
            let dst = (k * NV + l) * D;
            let mut acc: [f64; D] = std::array::from_fn(|d| ad_flat[dst + d]);
            for (j_m1, &w0j) in wd_flat[1..=l].iter().enumerate() {
                let j = j_m1 + 1;
                let coeff = pascal_l[j] * w0j;
                let prev = (k * NV + (l - j)) * D;
                for d in 0..D {
                    acc[d] -= coeff * out[prev + d];
                }
            }
            for i in 1..=k {
                let c_ki = pascal_k[i];
                let coeff0 = c_ki * wd_flat[i * NV];
                let prev0 = ((k - i) * NV + l) * D;
                for d in 0..D {
                    acc[d] -= coeff0 * out[prev0 + d];
                }
                for j in 1..=l {
                    let coeff = c_ki * pascal_l[j] * wd_flat[i * NV + j];
                    let prev = ((k - i) * NV + (l - j)) * D;
                    for d in 0..D {
                        acc[d] -= coeff * out[prev + d];
                    }
                }
            }
            for d in 0..D {
                out[dst + d] = acc[d] * inv_w00;
            }
        }
    }
}

#[inline]
pub(crate) fn rat_deriv_quotient_1d_unchecked(
    ad_flat: &[f64],
    wd: &[f64],
    dim: usize,
    order: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    let w0 = wd[0];
    if !w0.is_finite() || w0 == 0.0 {
        return Err(NurbsError::ZeroRationalDenominator { u });
    }
    let inv_w0 = 1.0 / w0;
    if !inv_w0.is_finite() {
        for k in 0..=order {
            let row_k = k * dim;
            out[row_k..row_k + dim].copy_from_slice(&ad_flat[row_k..row_k + dim]);
            for (i_m1, &wi) in wd[1..=k].iter().enumerate() {
                if wi == 0.0 {
                    continue;
                }
                let i = i_m1 + 1;
                let coeff = binomial(k, i) * wi;
                let row_prev = (k - i) * dim;
                for d in 0..dim {
                    out[row_k + d] -= coeff * out[row_prev + d];
                }
            }
            for d in 0..dim {
                out[row_k + d] /= w0;
            }
        }
        return Ok(());
    }

    match (dim, order) {
        (3, 0) => rat_deriv_quotient_1d_fixed::<3, 1>(ad_flat, wd, inv_w0, out),
        (3, 1) => rat_deriv_quotient_1d_fixed::<3, 2>(ad_flat, wd, inv_w0, out),
        (3, 2) => rat_deriv_quotient_1d_fixed::<3, 3>(ad_flat, wd, inv_w0, out),
        (3, 3) => rat_deriv_quotient_1d_fixed::<3, 4>(ad_flat, wd, inv_w0, out),
        (2, 0) => rat_deriv_quotient_1d_fixed::<2, 1>(ad_flat, wd, inv_w0, out),
        (2, 1) => rat_deriv_quotient_1d_fixed::<2, 2>(ad_flat, wd, inv_w0, out),
        (2, 2) => rat_deriv_quotient_1d_fixed::<2, 3>(ad_flat, wd, inv_w0, out),
        (2, 3) => rat_deriv_quotient_1d_fixed::<2, 4>(ad_flat, wd, inv_w0, out),
        _ => {
            for k in 0..=order {
                let row_k = k * dim;
                out[row_k..row_k + dim].copy_from_slice(&ad_flat[row_k..row_k + dim]);
                for (i_m1, &wi) in wd[1..=k].iter().enumerate() {
                    if wi == 0.0 {
                        continue;
                    }
                    let i = i_m1 + 1;
                    let coeff = binomial(k, i) * wi;
                    let row_prev = (k - i) * dim;
                    for d in 0..dim {
                        out[row_k + d] -= coeff * out[row_prev + d];
                    }
                }
                for d in 0..dim {
                    out[row_k + d] *= inv_w0;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[inline]
pub fn rat_deriv_quotient_1d(
    ad_flat: &[f64],
    wd: &[f64],
    dim: usize,
    order: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    let rows = order + 1;
    let expected = rows * dim;
    if ad_flat.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: ad_flat.len(),
        });
    }
    if wd.len() != rows {
        return Err(NurbsError::OutputBufferMismatch {
            expected: rows,
            actual: wd.len(),
        });
    }
    if out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: out.len(),
        });
    }
    rat_deriv_quotient_1d_unchecked(ad_flat, wd, dim, order, u, out)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rat_deriv_quotient_2d_unchecked(
    ad_flat: &[f64],
    wd_flat: &[f64],
    dim: usize,
    d_u: usize,
    d_v: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    let w00 = wd_flat[0];
    if !w00.is_finite() || w00 == 0.0 {
        return Err(NurbsError::ZeroRationalDenominator { u });
    }
    let inv_w00 = 1.0 / w00;
    if !inv_w00.is_finite() {
        let nv = d_v + 1;
        for k in 0..=d_u {
            for l in 0..=d_v {
                let dst = (k * nv + l) * dim;
                out[dst..dst + dim].copy_from_slice(&ad_flat[dst..dst + dim]);
                for (j_m1, &w0j) in wd_flat[1..=l].iter().enumerate() {
                    if w0j == 0.0 {
                        continue;
                    }
                    let j = j_m1 + 1;
                    let coeff = binomial(l, j) * w0j;
                    let prev = (k * nv + (l - j)) * dim;
                    for d in 0..dim {
                        out[dst + d] -= coeff * out[prev + d];
                    }
                }
                for i in 1..=k {
                    let c_ki = binomial(k, i);
                    let wi0 = wd_flat[i * nv];
                    if wi0 != 0.0 {
                        let coeff = c_ki * wi0;
                        let prev = ((k - i) * nv + l) * dim;
                        for d in 0..dim {
                            out[dst + d] -= coeff * out[prev + d];
                        }
                    }
                    for j in 1..=l {
                        let wij = wd_flat[i * nv + j];
                        if wij == 0.0 {
                            continue;
                        }
                        let coeff = c_ki * binomial(l, j) * wij;
                        let prev = ((k - i) * nv + (l - j)) * dim;
                        for d in 0..dim {
                            out[dst + d] -= coeff * out[prev + d];
                        }
                    }
                }
                for d in 0..dim {
                    out[dst + d] /= w00;
                }
            }
        }
        return Ok(());
    }

    match (dim, d_u, d_v) {
        (3, 0, 0) => rat_deriv_quotient_2d_fixed::<3, 1, 1>(ad_flat, wd_flat, inv_w00, out),
        (3, 1, 1) => rat_deriv_quotient_2d_fixed::<3, 2, 2>(ad_flat, wd_flat, inv_w00, out),
        (3, 2, 2) => rat_deriv_quotient_2d_fixed::<3, 3, 3>(ad_flat, wd_flat, inv_w00, out),
        (2, 0, 0) => rat_deriv_quotient_2d_fixed::<2, 1, 1>(ad_flat, wd_flat, inv_w00, out),
        (2, 1, 1) => rat_deriv_quotient_2d_fixed::<2, 2, 2>(ad_flat, wd_flat, inv_w00, out),
        (2, 2, 2) => rat_deriv_quotient_2d_fixed::<2, 3, 3>(ad_flat, wd_flat, inv_w00, out),
        _ => {
            let nv = d_v + 1;
            for k in 0..=d_u {
                for l in 0..=d_v {
                    let dst = (k * nv + l) * dim;
                    out[dst..dst + dim].copy_from_slice(&ad_flat[dst..dst + dim]);

                    for (j_m1, &w0j) in wd_flat[1..=l].iter().enumerate() {
                        if w0j == 0.0 {
                            continue;
                        }
                        let j = j_m1 + 1;
                        let coeff = binomial(l, j) * w0j;
                        let prev = (k * nv + (l - j)) * dim;
                        for d in 0..dim {
                            out[dst + d] -= coeff * out[prev + d];
                        }
                    }

                    for i in 1..=k {
                        let c_ki = binomial(k, i);
                        let wi0 = wd_flat[i * nv];
                        if wi0 != 0.0 {
                            let coeff = c_ki * wi0;
                            let prev = ((k - i) * nv + l) * dim;
                            for d in 0..dim {
                                out[dst + d] -= coeff * out[prev + d];
                            }
                        }
                        for j in 1..=l {
                            let wij = wd_flat[i * nv + j];
                            if wij == 0.0 {
                                continue;
                            }
                            let coeff = c_ki * binomial(l, j) * wij;
                            let prev = ((k - i) * nv + (l - j)) * dim;
                            for d in 0..dim {
                                out[dst + d] -= coeff * out[prev + d];
                            }
                        }
                    }

                    for d in 0..dim {
                        out[dst + d] *= inv_w00;
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rat_deriv_quotient_2d(
    ad_flat: &[f64],
    wd_flat: &[f64],
    dim: usize,
    d_u: usize,
    d_v: usize,
    u: f64,
    out: &mut [f64],
) -> Result<(), NurbsError> {
    if dim == 0 {
        return Err(NurbsError::InvalidDimension { dim });
    }
    let nu = d_u + 1;
    let nv = d_v + 1;
    let grid_len = nu * nv;
    let expected = grid_len * dim;
    if ad_flat.len() != expected || out.len() != expected {
        return Err(NurbsError::OutputBufferMismatch {
            expected,
            actual: if ad_flat.len() != expected {
                ad_flat.len()
            } else {
                out.len()
            },
        });
    }
    if wd_flat.len() != grid_len {
        return Err(NurbsError::OutputBufferMismatch {
            expected: grid_len,
            actual: wd_flat.len(),
        });
    }
    rat_deriv_quotient_2d_unchecked(ad_flat, wd_flat, dim, d_u, d_v, u, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_midpoint_replay_visits_only_polynomial_rows() {
        let knots = [0., 0., 0., 1., 1., 1.];
        let (rows, unit) = crate::basis::integer_basis_jet(0, 2, &knots, 0.375, 2);
        let mut seen = Vec::new();
        integer_quotient_rows(
            rows,
            unit,
            &[1., 1.25, 1.5],
            256,
            Some(&mut |k, _, _, tail| seen.push((k, tail.is_some()))),
        );
        assert_eq!(seen, [(0, false), (1, false), (2, true)]);
    }

    #[test]
    fn exact_jet_stops_only_after_a_uniform_tail_bound() {
        // The retained work on an enormous domain must be independent
        // of the requested tail length. Avoid a wall-clock assertion.
        let w = [1., 2., 4.];
        let jet = |width: f64, order| {
            let knots = [0., 0., 0., width, width, width];
            let (rows, unit) = crate::basis::integer_basis_jet(0, 2, &knots, width / 2., 2);
            integer_quotient_rows(rows, unit, &w, order, None)
        };
        let wide = jet(2.0_f64.powi(700), 128);
        assert!(wide.len() <= 3 * 10);
        // R_2'' is exactly zero here, but the third derivative is not.
        let ordinary = jet(1., 128);
        assert_eq!(ordinary.len(), 3 * 129);
        assert_eq!(ordinary[8].to_f64(), 0.);
        assert_ne!(ordinary[11].to_f64(), 0.);
    }

    #[test]
    fn test_lift_and_project_roundtrip_and_nonpositive_weight() {
        let pts = [1.0, 2.0, 3.0, -4.0, 5.0, 6.0];
        let w = [0.5, 2.5];
        let mut pw = [0.0; 8];
        lift_strided(&pts, &w, 3, &mut pw).unwrap();
        assert_eq!(pw, [0.5, 1.0, 1.5, 0.5, -10.0, 12.5, 15.0, 2.5]);

        let mut pts_back = [0.0; 6];
        let mut w_back = [0.0; 2];
        project_strided(&pw, 3, &mut pts_back, &mut w_back).unwrap();
        for i in 0..6 {
            assert!((pts_back[i] - pts[i]).abs() < 1e-15);
        }
        assert_eq!(w_back, w);

        let bad_pw = [1.0, 2.0, 0.0];
        let mut out_p = [0.0; 2];
        let mut out_w = [0.0; 1];
        assert!(matches!(
            project_strided(&bad_pw, 2, &mut out_p, &mut out_w),
            Err(NurbsError::NonPositiveWeight { index: 0, .. })
        ));
    }

    #[test]
    fn test_rat_deriv_quotient_1d_exact_rational_function() {
        let ad = [1.25, 1.0, 2.0, 0.0, 0.0];
        let wd = [2.0, 2.0, 0.0, 0.0, 0.0];
        let mut out = [0.0; 5];
        rat_deriv_quotient_1d(&ad, &wd, 1, 4, 0.5, &mut out).unwrap();

        assert!((out[0] - 0.625).abs() < 1e-14);
        assert!((out[1] - (-0.125)).abs() < 1e-14);
        assert!((out[2] - 1.25).abs() < 1e-14);
        assert!((out[3] - (-3.75)).abs() < 1e-14);
        assert!((out[4] - 15.0).abs() < 1e-14);
    }

    #[test]
    fn test_rat_deriv_quotient_2d_matches_finite_differences() {
        let eval_s = |u: f64, v: f64| (u + v + u * v) / (1.0 + 0.5 * u + 0.3 * v + 0.2 * u * v);
        let (u0, v0) = (0.4, 0.7);

        let a_grid = [
            u0 + v0 + u0 * v0,
            1.0 + u0,
            0.0,
            1.0 + v0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let w_grid = [
            1.0 + 0.5 * u0 + 0.3 * v0 + 0.2 * u0 * v0,
            0.3 + 0.2 * u0,
            0.0,
            0.5 + 0.2 * v0,
            0.2,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let mut out = [0.0; 9];
        rat_deriv_quotient_2d(&a_grid, &w_grid, 1, 2, 2, u0, &mut out).unwrap();

        let h = 1e-4;
        let s00 = eval_s(u0, v0);
        let su = (eval_s(u0 + h, v0) - eval_s(u0 - h, v0)) / (2.0 * h);
        let sv = (eval_s(u0, v0 + h) - eval_s(u0, v0 - h)) / (2.0 * h);
        let suv = (eval_s(u0 + h, v0 + h) - eval_s(u0 + h, v0 - h) - eval_s(u0 - h, v0 + h)
            + eval_s(u0 - h, v0 - h))
            / (4.0 * h * h);
        let suu = (eval_s(u0 + h, v0) - 2.0 * s00 + eval_s(u0 - h, v0)) / (h * h);
        let svv = (eval_s(u0, v0 + h) - 2.0 * s00 + eval_s(u0, v0 - h)) / (h * h);

        let exact_w = w_grid[0];
        let exact_su = (a_grid[3] - w_grid[3] * s00) / exact_w;
        let exact_sv = (a_grid[1] - w_grid[1] * s00) / exact_w;
        let exact_suv =
            (a_grid[4] - w_grid[1] * exact_su - w_grid[3] * exact_sv - w_grid[4] * s00) / exact_w;

        assert!((out[0] - s00).abs() < 1e-14);
        assert!((out[1] - exact_sv).abs() < 1e-14);
        assert!((out[3] - exact_su).abs() < 1e-14);
        assert!((out[4] - exact_suv).abs() < 1e-14);
        assert!((out[1] - sv).abs() < 1e-8);
        assert!((out[3] - su).abs() < 1e-8);
        assert!((out[4] - suv).abs() < 1e-7);
        assert!((out[6] - suu).abs() < 1e-6);
        assert!((out[2] - svv).abs() < 1e-6);
    }
}
