use crate::error::BasisError;

#[cfg(feature = "exact-recovery")]
type RecoveryError = core::convert::Infallible;
#[cfg(not(feature = "exact-recovery"))]
type RecoveryError = BasisError;

fn recovery_error(error: RecoveryError) -> BasisError {
    #[cfg(feature = "exact-recovery")]
    match error {}
    #[cfg(not(feature = "exact-recovery"))]
    error
}

#[cfg(not(feature = "exact-recovery"))]
const EXACT_REQUIRED: BasisError = BasisError::InvalidRange {
    reason: "exact-recovery required",
};

const STACK_DEGREE_LIMIT: usize = 16;
const MAX_LOCAL_KNOT: f64 = 1e300;
pub const MAX_DERIV_ORDER: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Left,
    Right,
}

pub fn find_span(n: usize, degree: usize, u: f64, knots: &[f64]) -> Result<usize, BasisError> {
    let min_len = n
        .checked_add(degree)
        .and_then(|v| v.checked_add(2))
        .ok_or(SIZE_OVERFLOW)?;
    if knots.len() < min_len {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: min_len,
            actual: knots.len(),
        });
    }

    let u_min = knots[degree];
    let u_max = knots[n + 1];
    if !u_min.is_finite() || !u_max.is_finite() || u_min >= u_max {
        return Err(BasisError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }
    if !u.is_finite() || u < u_min || u > u_max {
        return Err(BasisError::ParameterOutOfDomain {
            u,
            start: u_min,
            end: u_max,
        });
    }

    if u == u_max {
        let mut span = n;
        while span > degree && knots[span] == u_max {
            span -= 1;
        }
        return Ok(span);
    }

    let mut low = degree;
    let mut high = n + 1;
    while low < high {
        let mid = low + (high - low) / 2;
        if !knots[mid].is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "knots",
                index: mid,
                value: knots[mid],
            });
        }
        if !knots[mid + 1].is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "knots",
                index: mid + 1,
                value: knots[mid + 1],
            });
        }
        if knots[mid] > knots[mid + 1] {
            return Err(BasisError::NonMonotonicKnotVector {
                index: mid,
                prev: knots[mid],
                next: knots[mid + 1],
            });
        }
        if u < knots[mid] {
            high = mid;
        } else if u >= knots[mid + 1] {
            low = mid + 1;
        } else {
            return Ok(mid);
        }
    }

    let idx = low.min(knots.len().saturating_sub(2));
    Err(BasisError::NonMonotonicKnotVector {
        index: idx,
        prev: knots[idx],
        next: knots[idx + 1],
    })
}

#[inline]
#[doc(hidden)]
pub fn find_span_unchecked(n: usize, degree: usize, u: f64, knots: &[f64]) -> usize {
    let u_max = knots[n + 1];
    if u >= u_max {
        let mut span = n;
        while span > degree && knots[span] == u_max {
            span -= 1;
        }
        return span;
    }

    let mut low = degree;
    let mut high = n + 1;
    while low < high {
        let mid = low + (high - low) / 2;
        if u < knots[mid] {
            high = mid;
        } else if u >= knots[mid + 1] {
            low = mid + 1;
        } else {
            return mid;
        }
    }
    low.min(n)
}

#[inline]
#[doc(hidden)]
pub fn find_span_from_hint(n: usize, degree: usize, u: f64, knots: &[f64], hint: usize) -> usize {
    if hint >= degree && hint <= n {
        if u >= knots[hint] && u < knots[hint + 1] {
            return hint;
        }
        let next = hint + 1;
        if next <= n && u >= knots[next] && u < knots[next + 1] {
            return next;
        }
    }
    find_span_unchecked(n, degree, u, knots)
}

#[inline]
#[doc(hidden)]
pub fn span_recip_len(degree: usize) -> usize {
    degree * (degree + 1) / 2
}

#[inline]
#[doc(hidden)]
pub fn fill_span_reciprocals(span: usize, degree: usize, knots: &[f64], recip: &mut [f64]) -> bool {
    let mut ok = true;
    let mut idx = 0;
    for j in 1..=degree {
        for r in 0..j {
            let d = knots[span + r + 1] - knots[span + r + 1 - j];
            if d == 0.0 {
                recip[idx] = 0.0;
            } else if d.is_finite() {
                let inv = 1.0 / d;
                if inv.is_finite() {
                    recip[idx] = inv;
                } else {
                    recip[idx] = 0.0;
                    ok = false;
                }
            } else {
                recip[idx] = 0.0;
                ok = false;
            }
            idx += 1;
        }
    }
    if !ok && !recip.is_empty() {
        recip[0] = f64::NAN;
    }
    ok
}

#[inline]
fn safe_knot_ratios(u: f64, k_left: f64, k_right: f64) -> (f64, f64) {
    let d = k_right - k_left;
    if d == 0.0 {
        return (0.0, 0.0);
    }
    if d.is_finite() {
        let dl = u - k_left;
        let dr = k_right - u;
        if dl.is_finite() && dr.is_finite() {
            return (dr / d, dl / d);
        }
    }
    let hl = 0.5 * k_left;
    let hr = 0.5 * k_right;
    let hu = 0.5 * u;
    let hd = hr - hl;
    if hd == 0.0 || !hd.is_finite() {
        (0.0, 0.0)
    } else {
        ((hr - hu) / hd, (hu - hl) / hd)
    }
}

#[inline]
fn safe_div_knot_span(num: f64, k_left: f64, k_right: f64) -> f64 {
    let d = k_right - k_left;
    if d == 0.0 {
        return 0.0;
    }
    if d.is_finite() {
        num / d
    } else {
        let hd = 0.5 * k_right - 0.5 * k_left;
        if hd == 0.0 || !hd.is_finite() {
            0.0
        } else {
            (0.5 * num) / hd
        }
    }
}

fn basis_funs_direct(span: usize, u: f64, degree: usize, knots: &[f64], basis: &mut [f64]) {
    basis[0] = 1.0;
    for j in 1..=degree {
        let mut saved = 0.0;
        for r in 0..j {
            let k_left = knots[span + r + 1 - j];
            let k_right = knots[span + r + 1];
            let (wr, wl) = safe_knot_ratios(u, k_left, k_right);
            let old = basis[r];
            basis[r] = saved + old * wr;
            saved = old * wl;
        }
        basis[j] = saved;
    }
}

fn all_basis_funs_direct(span: usize, u: f64, degree: usize, knots: &[f64], out: &mut [f64]) {
    let stride = degree + 1;
    out[0] = 1.0;
    for j in 1..=degree {
        let mut saved = 0.0;
        for r in 0..j {
            let k_left = knots[span + r + 1 - j];
            let k_right = knots[span + r + 1];
            let (wr, wl) = safe_knot_ratios(u, k_left, k_right);
            let old = out[r * stride + (j - 1)];
            out[r * stride + j] = saved + old * wr;
            saved = old * wl;
        }
        out[j * stride + j] = saved;
    }
}

#[allow(clippy::too_many_arguments)]
fn ders_basis_funs_direct(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
    ndu: &mut [f64],
    a: &mut [f64],
) {
    let stride = degree + 1;
    let du = order.min(degree);
    if order > degree {
        ders[(du + 1) * stride..].fill(0.0);
    }

    ndu[0] = 1.0;
    for j in 1..=degree {
        let mut saved = 0.0;
        for r in 0..j {
            let k_left = knots[span + r + 1 - j];
            let k_right = knots[span + r + 1];
            let (wr, wl) = safe_knot_ratios(u, k_left, k_right);
            let old = ndu[r * stride + (j - 1)];
            ndu[r * stride + j] = saved + old * wr;
            saved = old * wl;
        }
        ndu[j * stride + j] = saved;
    }

    for j in 0..=degree {
        ders[j] = ndu[j * stride + degree];
    }
    if du == 0 {
        return;
    }

    for r in 0..=degree {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0] = 1.0;

        for k in 1..=du {
            let mut d = 0.0;
            let rk = r as isize - k as isize;
            let pk = degree as isize - k as isize;
            let pk_u = pk as usize;
            let span_deg = pk_u + 1;
            let fac_k = span_deg as f64;

            if r >= k {
                let rk_u = rk as usize;
                let k_left = knots[span + rk_u + 1 - span_deg];
                let k_right = knots[span + rk_u + 1];
                let val = safe_div_knot_span(a[s1 * stride] * fac_k, k_left, k_right);
                a[s2 * stride] = val;
                d = val * ndu[rk_u * stride + pk_u];
            }

            let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                k - 1
            } else {
                degree - r
            };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let k_left = knots[span + idx + 1 - span_deg];
                let k_right = knots[span + idx + 1];
                let diff = (a[s1 * stride + j] - a[s1 * stride + j - 1]) * fac_k;
                let val = safe_div_knot_span(diff, k_left, k_right);
                a[s2 * stride + j] = val;
                d += val * ndu[idx * stride + pk_u];
            }

            if r <= pk_u {
                let k_left = knots[span + r + 1 - span_deg];
                let k_right = knots[span + r + 1];
                let val = safe_div_knot_span(-a[s1 * stride + k - 1] * fac_k, k_left, k_right);
                a[s2 * stride + k] = val;
                d += val * ndu[r * stride + pk_u];
            }

            ders[k * stride + r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }
}

#[cfg(feature = "diff")]
#[derive(Clone, Copy)]
struct Dual {
    val: f64,
    tan: f64,
}

#[cfg(feature = "diff")]
impl Dual {
    #[inline]
    fn new(val: f64, tan: f64) -> Self {
        Self { val, tan }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            tan: self.tan + rhs.tan,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            tan: self.tan - rhs.tan,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            tan: self.tan * rhs.val + self.val * rhs.tan,
        }
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        if rhs.val == 0.0 {
            return Self { val: 0.0, tan: 0.0 };
        }
        let q = self.val / rhs.val;
        Self {
            val: q,
            tan: (self.tan - q * rhs.tan) / rhs.val,
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            tan: -self.tan,
        }
    }
}

#[cfg(feature = "diff")]
#[inline]
fn dual_knot_at(knots: &[f64], idx: usize, tangent_idx: usize) -> Dual {
    Dual::new(knots[idx], if idx == tangent_idx { 1.0 } else { 0.0 })
}

#[cfg(feature = "diff")]
#[inline]
fn dual_knot_ratios(u: Dual, k_left: Dual, k_right: Dual) -> (Dual, Dual) {
    let d = k_right.sub(k_left);
    if d.val == 0.0 {
        return (Dual::new(0.0, 0.0), Dual::new(0.0, 0.0));
    }
    (k_right.sub(u).div(d), u.sub(k_left).div(d))
}

#[cfg(feature = "diff")]
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn ders_basis_funs_knot_tangent(
    span: usize,
    u: f64,
    du_tangent: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    knot_idx: usize,
    ders_val: &mut [f64],
    ders_tan: &mut [f64],
) {
    let stride = degree + 1;
    let du = order.min(degree);
    if order > degree {
        ders_val[(du + 1) * stride..].fill(0.0);
        ders_tan[(du + 1) * stride..].fill(0.0);
    }

    let u_d = Dual::new(u, du_tangent);
    let mut ndu = vec![Dual::new(0.0, 0.0); stride * stride];
    ndu[0] = Dual::new(1.0, 0.0);
    for j in 1..=degree {
        let mut saved = Dual::new(0.0, 0.0);
        for r in 0..j {
            let k_left = dual_knot_at(knots, span + r + 1 - j, knot_idx);
            let k_right = dual_knot_at(knots, span + r + 1, knot_idx);
            let (wr, wl) = dual_knot_ratios(u_d, k_left, k_right);
            let old = ndu[r * stride + (j - 1)];
            ndu[r * stride + j] = saved.add(old.mul(wr));
            saved = old.mul(wl);
        }
        ndu[j * stride + j] = saved;
    }

    for j in 0..=degree {
        let v = ndu[j * stride + degree];
        ders_val[j] = v.val;
        ders_tan[j] = v.tan;
    }
    if du == 0 {
        return;
    }

    let mut a = vec![Dual::new(0.0, 0.0); 2 * stride];
    for r in 0..=degree {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0] = Dual::new(1.0, 0.0);

        for k in 1..=du {
            let mut d = Dual::new(0.0, 0.0);
            let rk = r as isize - k as isize;
            let pk = degree as isize - k as isize;
            let pk_u = pk as usize;
            let span_deg = pk_u + 1;

            if r >= k {
                let rk_u = rk as usize;
                let k_left = dual_knot_at(knots, span + rk_u + 1 - span_deg, knot_idx);
                let k_right = dual_knot_at(knots, span + rk_u + 1, knot_idx);
                let val = a[s1 * stride].div(k_right.sub(k_left));
                a[s2 * stride] = val;
                d = val.mul(ndu[rk_u * stride + pk_u]);
            }

            let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                k - 1
            } else {
                degree - r
            };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let k_left = dual_knot_at(knots, span + idx + 1 - span_deg, knot_idx);
                let k_right = dual_knot_at(knots, span + idx + 1, knot_idx);
                let diff = a[s1 * stride + j].sub(a[s1 * stride + j - 1]);
                let val = diff.div(k_right.sub(k_left));
                a[s2 * stride + j] = val;
                d = d.add(val.mul(ndu[idx * stride + pk_u]));
            }

            if r <= pk_u {
                let k_left = dual_knot_at(knots, span + r + 1 - span_deg, knot_idx);
                let k_right = dual_knot_at(knots, span + r + 1, knot_idx);
                let val = a[s1 * stride + k - 1].neg().div(k_right.sub(k_left));
                a[s2 * stride + k] = val;
                d = d.add(val.mul(ndu[r * stride + pk_u]));
            }

            ders_val[k * stride + r] = d.val;
            ders_tan[k * stride + r] = d.tan;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    let mut r_fac = degree as f64;
    for k in 1..=du {
        let row_v = &mut ders_val[k * stride..(k + 1) * stride];
        let row_t = &mut ders_tan[k * stride..(k + 1) * stride];
        for (v, t) in row_v.iter_mut().zip(row_t.iter_mut()) {
            *v *= r_fac;
            *t *= r_fac;
        }
        r_fac *= (degree - k) as f64;
    }
}

#[inline(always)]
#[doc(hidden)]
pub fn basis_funs_deg3_with_recip(
    span: usize,
    u: f64,
    knots: &[f64],
    recip: &[f64; 6],
) -> [f64; 4] {
    if recip[0].is_nan() {
        let mut basis = [0.0; 4];
        basis_funs_direct(span, u, 3, knots, &mut basis);
        return basis;
    }
    let l1 = u - knots[span];
    let r1 = knots[span + 1] - u;
    let t0 = recip[0];
    let n0 = r1 * t0;
    let n1 = l1 * t0;

    let l2 = u - knots[span - 1];
    let r2 = knots[span + 2] - u;
    let t10 = n0 * recip[1];
    let m0 = r1 * t10;
    let s1 = l2 * t10;
    let t11 = n1 * recip[2];
    let m1 = s1 + r2 * t11;
    let m2 = l1 * t11;

    let l3 = u - knots[span - 2];
    let r3 = knots[span + 3] - u;
    let t20 = m0 * recip[3];
    let b0 = r1 * t20;
    let s20 = l3 * t20;
    let t21 = m1 * recip[4];
    let b1 = s20 + r2 * t21;
    let s21 = l2 * t21;
    let t22 = m2 * recip[5];
    let b2 = s21 + r3 * t22;
    let b3 = l1 * t22;

    [b0, b1, b2, b3]
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[doc(hidden)]
pub fn basis_funs_with_recip(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    recip: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree > 0 && recip[0].is_nan() {
        basis_funs_direct(span, u, degree, knots, basis);
        return;
    }
    basis[0] = 1.0;
    let mut idx = 0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let temp = basis[r] * recip[idx];
            idx += 1;
            basis[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        basis[j] = saved;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[doc(hidden)]
pub fn basis_funs_cached(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
    recip: &mut [f64],
    cached_span: &mut usize,
) {
    if *cached_span != span {
        fill_span_reciprocals(span, degree, knots, recip);
        *cached_span = span;
    }
    basis_funs_with_recip(span, u, degree, knots, recip, basis, left, right);
}

#[inline]
#[doc(hidden)]
pub fn basis_funs_unchecked(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree <= 3 {
        let mut recip = [0.0; 6];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    } else if degree <= 7 {
        let mut recip = [0.0; 28];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    } else if degree <= STACK_DEGREE_LIMIT {
        let mut recip = [0.0; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    } else {
        let mut recip = vec![0.0; span_recip_len(degree)];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        basis_funs_with_recip(span, u, degree, knots, &recip, basis, left, right);
    }
}

pub fn find_span_side(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
    side: Side,
) -> Result<usize, BasisError> {
    let span = find_span(n, degree, u, knots)?;
    match side {
        Side::Right => Ok(span),
        Side::Left => {
            if u == knots[degree] {
                return Ok(span);
            }
            let mut left_span = span;
            if knots[left_span] == u {
                while left_span > degree && knots[left_span] == u {
                    left_span -= 1;
                }
            }
            Ok(left_span)
        }
    }
}

pub fn find_span_mult(
    n: usize,
    degree: usize,
    u: f64,
    knots: &[f64],
) -> Result<(usize, usize), BasisError> {
    let span = find_span(n, degree, u, knots)?;
    let mult = if knots[span] == u {
        let mut lo = span;
        while lo > 0 && knots[lo - 1] == u {
            lo -= 1;
        }
        let mut hi = span + 1;
        while hi < knots.len() && knots[hi] == u {
            hi += 1;
        }
        hi - lo
    } else if span + 1 < knots.len() && knots[span + 1] == u {
        let mut hi = span + 1;
        while hi < knots.len() && knots[hi] == u {
            hi += 1;
        }
        hi - (span + 1)
    } else {
        0
    };
    Ok((span, mult))
}

const SIZE_OVERFLOW: BasisError = BasisError::InvalidRange {
    reason: "basis dimensions overflow",
};

fn basis_stride(degree: usize) -> Result<usize, BasisError> {
    degree.checked_add(1).ok_or(SIZE_OVERFLOW)
}

fn checked_span_recip_len_with_limit(degree: usize, max_bytes: usize) -> Result<usize, BasisError> {
    let stride = basis_stride(degree)?;
    let len = if degree & 1 == 0 {
        (degree / 2).checked_mul(stride)
    } else {
        degree.checked_mul(stride / 2)
    };
    len.filter(|n| {
        n.checked_mul(size_of::<f64>())
            .is_some_and(|bytes| bytes <= max_bytes)
    })
    .ok_or(SIZE_OVERFLOW)
}

fn checked_span_recip_len(degree: usize) -> Result<usize, BasisError> {
    checked_span_recip_len_with_limit(degree, isize::MAX as usize)
}

fn validate_span(span: usize, degree: usize, knots: &[f64]) -> Result<(), BasisError> {
    if span < degree
        || span
            .checked_add(degree)
            .is_none_or(|end| end >= knots.len())
    {
        return Err(BasisError::InvalidSpan {
            span,
            degree,
            knots_len: knots.len(),
        });
    }
    Ok(())
}

fn derivative_len(degree: usize, order: usize) -> Result<usize, BasisError> {
    order
        .checked_add(1)
        .and_then(|rows| rows.checked_mul(degree.checked_add(1)?))
        .filter(|&len| len <= isize::MAX as usize / size_of::<f64>())
        .ok_or(BasisError::InvalidRange {
            reason: "derivative basis buffer size exceeds addressable memory",
        })
}

/// Writes the active basis values. Each buffer must hold at least `degree + 1` entries.
pub fn basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    basis: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), BasisError> {
    checked_span_recip_len(degree)?;
    let required = basis_stride(degree)?;
    if basis.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: basis.len(),
        });
    }
    if left.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: left.len(),
        });
    }
    if right.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: right.len(),
        });
    }
    validate_span(span, degree, knots)?;

    basis_funs_unchecked(span, u, degree, knots, basis, left, right);

    Ok(())
}

pub fn basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, BasisError> {
    validate_span(span, degree, knots)?;
    checked_span_recip_len(degree)?;
    let len = basis_stride(degree)?;
    let mut basis = vec![0.0; len];
    let mut left = vec![0.0; len];
    let mut right = vec![0.0; len];
    basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
    Ok(basis)
}

/// Writes a square row-major table with basis index as row and degree as column.
/// Both scratch buffers must hold at least `degree + 1` entries.
pub fn all_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    out: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), BasisError> {
    let required_out = derivative_len(degree, degree)?;
    let stride = basis_stride(degree)?;
    if out.len() < required_out {
        return Err(BasisError::OutputBufferMismatch {
            expected: required_out,
            actual: out.len(),
        });
    }
    if left.len() < stride {
        return Err(BasisError::OutputBufferMismatch {
            expected: stride,
            actual: left.len(),
        });
    }
    if right.len() < stride {
        return Err(BasisError::OutputBufferMismatch {
            expected: stride,
            actual: right.len(),
        });
    }
    validate_span(span, degree, knots)?;

    out[..required_out].fill(0.0);
    if degree <= 3 {
        let mut recip = [0.0; 6];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    } else if degree <= 7 {
        let mut recip = [0.0; 28];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    } else if degree <= STACK_DEGREE_LIMIT {
        let mut recip = [0.0; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    } else {
        let mut recip = vec![0.0; span_recip_len(degree)];
        fill_span_reciprocals(span, degree, knots, &mut recip);
        all_basis_funs_with_recip(span, u, degree, knots, &recip, out, left, right);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn all_basis_funs_with_recip(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
    recip: &[f64],
    out: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree > 0 && recip[0].is_nan() {
        all_basis_funs_direct(span, u, degree, knots, out);
        return;
    }
    let stride = degree + 1;
    out[0] = 1.0;

    let mut idx = 0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let temp = out[r * stride + (j - 1)] * recip[idx];
            idx += 1;
            out[r * stride + j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        out[j * stride + j] = saved;
    }
}

pub fn all_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    knots: &[f64],
) -> Result<Vec<f64>, BasisError> {
    validate_span(span, degree, knots)?;
    let stride = basis_stride(degree)?;
    let mut out = vec![0.0; derivative_len(degree, degree)?];
    if degree <= STACK_DEGREE_LIMIT {
        let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
        all_basis_funs_into(span, u, degree, knots, &mut out, &mut left, &mut right)?;
    } else {
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        all_basis_funs_into(span, u, degree, knots, &mut out, &mut left, &mut right)?;
    }
    Ok(out)
}

/// Reusable buffers for one knot vector. Exceptional derivative recovery can allocate.
pub struct BasisWorkspace<'a> {
    knots: &'a [f64],
    degree: usize,
    max_order: usize,
    scratch: DersBasisScratch,
}

impl<'a> BasisWorkspace<'a> {
    pub fn new(knots: &'a [f64], degree: usize) -> Result<Self, BasisError> {
        Self::with_max_order(knots, degree, degree.min(MAX_DERIV_ORDER))
    }

    pub fn with_max_order(
        knots: &'a [f64],
        degree: usize,
        max_order: usize,
    ) -> Result<Self, BasisError> {
        if max_order > MAX_DERIV_ORDER {
            return Err(BasisError::InvalidRange {
                reason: "derivative order exceeds maximum supported order (1024)",
            });
        }
        validate_basis_knots(knots, degree)?;
        checked_span_recip_len(degree)?;
        derivative_len(degree, degree)?;
        for run in knots.chunk_by(|a, b| a == b) {
            if run.len() > degree + 1 {
                return Err(BasisError::KnotMultiplicityTooHigh {
                    knot: run[0],
                    multiplicity: run.len(),
                    max_allowed: degree + 1,
                });
            }
        }
        Ok(Self {
            knots,
            degree,
            max_order,
            scratch: DersBasisScratch::new(degree),
        })
    }

    pub fn basis_funs_into(&mut self, u: f64, out: &mut [f64]) -> Result<usize, BasisError> {
        self.ders_basis_funs_into(u, 0, out)
    }

    /// Returns the active span. Supply exactly `(order + 1) * (degree + 1)` values.
    /// On error, discard the output. The workspace can be reused immediately.
    pub fn ders_basis_funs_into(
        &mut self,
        u: f64,
        order: usize,
        out: &mut [f64],
    ) -> Result<usize, BasisError> {
        if order > self.max_order {
            return Err(BasisError::InvalidRange {
                reason: "derivative order exceeds workspace maximum",
            });
        }
        let expected = derivative_len(self.degree, order)?;
        if out.len() != expected {
            return Err(BasisError::OutputBufferMismatch {
                expected,
                actual: out.len(),
            });
        }
        let n = self.knots.len() - self.degree - 2;
        let span = find_span(n, self.degree, u, self.knots)?;
        scratch::ders_basis_funs_with_scratch(
            span,
            u,
            self.degree,
            order,
            self.knots,
            out,
            &mut self.scratch,
        )
        .map_err(recovery_error)?;
        Ok(span)
    }
}

#[doc(hidden)]
pub struct DersBasisScratch {
    ndu: Vec<f64>,
    a: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
    recip: Vec<f64>,
    local_knots: Vec<f64>,
    cached_span: usize,
}

impl DersBasisScratch {
    #[doc(hidden)]
    pub fn new(degree: usize) -> Self {
        let stride = degree + 1;
        Self {
            ndu: vec![0.0; stride * stride],
            a: vec![0.0; 2 * stride],
            left: vec![0.0; stride],
            right: vec![0.0; stride],
            recip: vec![0.0; span_recip_len(degree)],
            local_knots: vec![0.0; 2 * stride],
            cached_span: usize::MAX,
        }
    }

    #[doc(hidden)]
    pub fn ensure_degree(&mut self, degree: usize) {
        let stride = degree + 1;
        let ndu_len = stride * stride;
        let recip_len = span_recip_len(degree);
        let local_len = 2 * stride;
        if self.ndu.len() < ndu_len || self.local_knots.len() < local_len {
            if self.ndu.len() < ndu_len {
                self.ndu.resize(ndu_len, 0.0);
                self.a.resize(2 * stride, 0.0);
                self.left.resize(stride, 0.0);
                self.right.resize(stride, 0.0);
                self.recip.resize(recip_len, 0.0);
            }
            if self.local_knots.len() < local_len {
                self.local_knots.resize(local_len, 0.0);
            }
            self.cached_span = usize::MAX;
        }
    }

    #[inline]
    #[doc(hidden)]
    pub fn invalidate_cache(&mut self) {
        self.cached_span = usize::MAX;
    }
}

#[inline]
#[doc(hidden)]
pub fn div_pow_k(mut val: f64, h: f64, k: usize) -> f64 {
    if h == 1.0 || val == 0.0 || k == 0 {
        return val;
    }
    for _ in 0..k {
        val /= h;
    }
    val
}

#[inline]
fn high_order_fact_bound(degree: usize, du: usize) -> f64 {
    let mut fact = 1.0_f64;
    for k in 0..du {
        fact *= 2.0 * ((degree - k) as f64);
        if !fact.is_finite() {
            return f64::INFINITY;
        }
    }
    fact
}

#[inline]
#[doc(hidden)]
pub fn needs_ders_rescale(span: usize, degree: usize, order: usize, knots: &[f64]) -> bool {
    let du = order.min(degree);
    if du == 0 {
        return false;
    }
    let h = knots[span + 1] - knots[span];
    if !h.is_finite() || h <= 0.0 {
        return true;
    }
    if du <= 4 {
        !(1e-30..=1e30).contains(&h)
    } else {
        let exp = du.min(i32::MAX as usize) as i32;
        let h_pow = h.powi(exp);
        let inv_h_pow = (1.0 / h).powi(exp);
        if !h_pow.is_normal() || !inv_h_pow.is_finite() {
            return true;
        }
        let fact = high_order_fact_bound(degree, du);
        !(fact * inv_h_pow).is_finite()
    }
}

#[inline]
fn rescale_offset(val: f64, origin: f64, scale_h: f64) -> f64 {
    let diff = val - origin;
    let scaled = if diff.is_finite() {
        diff / scale_h
    } else {
        let half_diff = 0.5 * val - 0.5 * origin;
        let half_scale = 0.5 * scale_h;
        if half_scale > 0.0 {
            half_diff / half_scale
        } else if half_diff > 0.0 {
            MAX_LOCAL_KNOT
        } else {
            -MAX_LOCAL_KNOT
        }
    };
    scaled.clamp(-MAX_LOCAL_KNOT, MAX_LOCAL_KNOT)
}

#[inline]
fn fill_derivative_reciprocals(span: usize, degree: usize, knots: &[f64], recip: &mut [f64]) {
    fill_span_reciprocals(span, degree, knots, recip);
    // All denominators contain the active span. Reuse the slow-path
    // sentinel when its reciprocal fits but the factor p/h does not.
    if degree > 0 && (degree as f64 * recip[0]).is_infinite() {
        recip[0] = f64::NAN;
    }
}

#[cfg(not(feature = "exact-recovery"))]
#[doc(hidden)]
pub use scratch::{ders_basis_funs_rescaled_with_scratch, ders_basis_funs_with_scratch};

#[cfg(feature = "exact-recovery")]
#[doc(hidden)]
#[inline]
pub fn ders_basis_funs_with_scratch(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
    scratch: &mut DersBasisScratch,
) {
    match scratch::ders_basis_funs_with_scratch(span, u, degree, order, knots, ders, scratch) {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

#[cfg(feature = "exact-recovery")]
#[doc(hidden)]
#[inline]
pub fn ders_basis_funs_rescaled_with_scratch(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
    scratch: &mut DersBasisScratch,
) -> f64 {
    match scratch::ders_basis_funs_rescaled_with_scratch(
        span, u, degree, order, knots, ders, scratch,
    ) {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

mod scratch {
    use super::*;
    #[inline]
    pub fn ders_basis_funs_with_scratch(
        span: usize,
        u: f64,
        degree: usize,
        order: usize,
        knots: &[f64],
        ders: &mut [f64],
        scratch: &mut DersBasisScratch,
    ) -> Result<(), RecoveryError> {
        let stride = degree + 1;
        let required = (order + 1) * stride;
        let recip_len = span_recip_len(degree);
        if scratch.cached_span != span {
            fill_derivative_reciprocals(span, degree, knots, &mut scratch.recip[..recip_len]);
            scratch.cached_span = span;
        }
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &scratch.recip[..recip_len],
            &mut ders[..required],
            &mut scratch.ndu[..stride * stride],
            &mut scratch.a[..2 * stride],
            &mut scratch.left[..stride],
            &mut scratch.right[..stride],
        )
    }

    #[inline]
    pub fn ders_basis_funs_rescaled_with_scratch(
        span: usize,
        u: f64,
        degree: usize,
        order: usize,
        knots: &[f64],
        ders: &mut [f64],
        scratch: &mut DersBasisScratch,
    ) -> Result<f64, RecoveryError> {
        scratch.ensure_degree(degree);
        if !needs_ders_rescale(span, degree, order, knots) {
            ders_basis_funs_with_scratch(span, u, degree, order, knots, ders, scratch)?;
            return Ok(1.0);
        }
        let u0 = knots[span];
        let h = knots[span + 1] - u0;
        let mut scale_h = if h.is_finite() && h > 0.0 {
            h
        } else {
            0.5 * knots[span + 1] - 0.5 * u0
        };
        if !scale_h.is_finite() || scale_h <= 0.0 {
            ders_basis_funs_with_scratch(span, u, degree, order, knots, ders, scratch)?;
            return Ok(1.0);
        }
        let du = order.min(degree);
        if du > 4 && high_order_fact_bound(degree, du) > 1e150 {
            let p_scale = (2 * degree).next_power_of_two() as f64;
            let shrunk = scale_h / p_scale;
            if shrunk.is_normal() {
                scale_h = shrunk;
            }
        }
        scratch.invalidate_cache();
        let local_len = 2 * degree + 2;
        let base = span - degree;
        for i in 0..local_len {
            scratch.local_knots[i] = rescale_offset(knots[base + i], u0, scale_h);
        }
        let u_loc = rescale_offset(u, u0, scale_h)
            .clamp(scratch.local_knots[degree], scratch.local_knots[degree + 1]);
        let stride = degree + 1;
        let required = (order + 1) * stride;
        let recip_len = span_recip_len(degree);
        fill_derivative_reciprocals(
            degree,
            degree,
            &scratch.local_knots[..local_len],
            &mut scratch.recip[..recip_len],
        );
        ders_basis_funs_kernel_with_recip(
            degree,
            u_loc,
            degree,
            order,
            &scratch.local_knots[..local_len],
            &scratch.recip[..recip_len],
            &mut ders[..required],
            &mut scratch.ndu[..stride * stride],
            &mut scratch.a[..2 * stride],
            &mut scratch.left[..stride],
            &mut scratch.right[..stride],
        )?;
        scratch.invalidate_cache();
        Ok(scale_h)
    }
}

/// Writes `order + 1` rows of `degree + 1` values, starting with order zero.
/// Discard partial output on error.
pub fn ders_basis_funs_into(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    ders: &mut [f64],
) -> Result<(), BasisError> {
    let required = derivative_len(degree, order)?;
    let stride = basis_stride(degree)?;
    if ders.len() < required {
        return Err(BasisError::OutputBufferMismatch {
            expected: required,
            actual: ders.len(),
        });
    }
    validate_span(span, degree, knots)?;

    let table_len = derivative_len(degree, degree)?;
    let recip_len = span_recip_len(degree);
    if degree <= 3 {
        let mut ndu = [0.0; 16];
        let mut a = [0.0; 8];
        let mut left = [0.0; 4];
        let mut right = [0.0; 4];
        let mut recip = [0.0; 6];
        fill_derivative_reciprocals(span, degree, knots, &mut recip[..recip_len]);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip[..recip_len],
            &mut ders[..required],
            &mut ndu[..stride * stride],
            &mut a[..2 * stride],
            &mut left[..stride],
            &mut right[..stride],
        )
        .map_err(recovery_error)?;
    } else if degree <= 7 {
        let mut ndu = [0.0; 64];
        let mut a = [0.0; 16];
        let mut left = [0.0; 8];
        let mut right = [0.0; 8];
        let mut recip = [0.0; 28];
        fill_derivative_reciprocals(span, degree, knots, &mut recip[..recip_len]);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip[..recip_len],
            &mut ders[..required],
            &mut ndu[..stride * stride],
            &mut a[..2 * stride],
            &mut left[..stride],
            &mut right[..stride],
        )
        .map_err(recovery_error)?;
    } else if degree <= STACK_DEGREE_LIMIT {
        let mut ndu = [0.0; (STACK_DEGREE_LIMIT + 1) * (STACK_DEGREE_LIMIT + 1)];
        let mut a = [0.0; 2 * (STACK_DEGREE_LIMIT + 1)];
        let mut left = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut right = [0.0; STACK_DEGREE_LIMIT + 1];
        let mut recip = [0.0; STACK_DEGREE_LIMIT * (STACK_DEGREE_LIMIT + 1) / 2];
        fill_derivative_reciprocals(span, degree, knots, &mut recip[..recip_len]);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip[..recip_len],
            &mut ders[..required],
            &mut ndu[..stride * stride],
            &mut a[..2 * stride],
            &mut left[..stride],
            &mut right[..stride],
        )
        .map_err(recovery_error)?;
    } else {
        let mut ndu = vec![0.0; table_len];
        let mut a = vec![0.0; 2 * stride];
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        let mut recip = vec![0.0; recip_len];
        fill_derivative_reciprocals(span, degree, knots, &mut recip);
        ders_basis_funs_kernel_with_recip(
            span,
            u,
            degree,
            order,
            knots,
            &recip,
            &mut ders[..required],
            &mut ndu,
            &mut a,
            &mut left,
            &mut right,
        )
        .map_err(recovery_error)?;
    }

    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ders_basis_funs_kernel_with_recip(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    recip: &[f64],
    ders: &mut [f64],
    ndu: &mut [f64],
    a: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) -> Result<(), RecoveryError> {
    compute_basis_jet(
        span, u, degree, order, knots, recip, ders, ndu, a, left, right,
    );
    let du = order.min(degree);
    // For orders through four, use the small-span side of the existing
    // rescale guard. All local denominators cover the active span.
    if du >= 2 && recip[0].is_nan() {
        // The scaled recurrence can leave a cancellation residual whose
        // conversion to f64 overflows. At order p the recurrence starts
        // from a single 1 and combines alternating signs without cancellation.
        if degree > 2 {
            recover_higher_derivatives(span, u, knots, degree, du.min(degree - 1), ders)?;
        }
    } else if du >= 2 && (du > 4 || recip[0] > 1e30) {
        recover_higher_derivatives(span, u, knots, degree, du, ders)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn compute_basis_jet(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
    recip: &[f64],
    ders: &mut [f64],
    ndu: &mut [f64],
    a: &mut [f64],
    left: &mut [f64],
    right: &mut [f64],
) {
    if degree > 0 && recip[0].is_nan() {
        // Small basis values and cancellation can leave finite components
        // even when p/h overflows. Round only the completed jet.
        if order > 0 && knots[span] < knots[span + 1] {
            let jet = scaled_basis_jet(span, u, knots, degree, order.min(degree));
            ders[jet.len()..].fill(0.0);
            for (dst, value) in ders.iter_mut().zip(jet) {
                *dst = value.to_f64();
            }
        } else {
            ders_basis_funs_direct(span, u, degree, order, knots, ders, ndu, a);
        }
        return;
    }
    let stride = degree + 1;
    let du = order.min(degree);
    if order > degree {
        ders[(du + 1) * stride..].fill(0.0);
    }

    ndu[0] = 1.0;
    let mut r_idx = 0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let temp = ndu[r * stride + (j - 1)] * recip[r_idx];
            r_idx += 1;
            ndu[r * stride + j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j * stride + j] = saved;
    }

    for j in 0..=degree {
        ders[j] = ndu[j * stride + degree];
    }

    if du == 0 {
        return;
    }

    for r in 0..=degree {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0] = 1.0;

        for k in 1..=du {
            let mut d = 0.0;
            let rk = r as isize - k as isize;
            let pk = degree as isize - k as isize;
            let pk_u = pk as usize;
            let fac_k = (pk_u + 1) as f64;
            let recip_row = (pk_u + 1) * pk_u / 2;

            if r >= k {
                let rk_u = rk as usize;
                let val = a[s1 * stride] * (fac_k * recip[recip_row + rk_u]);
                a[s2 * stride] = val;
                d = val * ndu[rk_u * stride + pk_u];
            }

            let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                k - 1
            } else {
                degree - r
            };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let val = (a[s1 * stride + j] - a[s1 * stride + j - 1])
                    * (fac_k * recip[recip_row + idx]);
                a[s2 * stride + j] = val;
                d += val * ndu[idx * stride + pk_u];
            }

            if r <= pk_u {
                let val = -a[s1 * stride + k - 1] * (fac_k * recip[recip_row + r]);
                a[s2 * stride + k] = val;
                d += val * ndu[r * stride + pk_u];
            }

            ders[k * stride + r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }
}

// Outward-rounded dyadic bounds for the exceptional path only. Each
// endpoint has a binary64 significand and an independent exponent, so a
// true overflow can be certified before forming large common denominators.
#[derive(Clone, Copy)]
struct JetBounds {
    lo: ScaledF64,
    hi: ScaledF64,
}

impl JetBounds {
    fn point(x: f64) -> Self {
        let v = ScaledF64::from_f64(x);
        Self { lo: v, hi: v }
    }

    fn certified(self) -> Option<f64> {
        // Stay conservative at the finite/overflow rounding boundary.
        if self.lo.m > 0. && self.lo.e > 1024 {
            Some(f64::INFINITY)
        } else if self.hi.m < 0. && self.hi.e > 1024 {
            Some(f64::NEG_INFINITY)
        } else if self.lo.m == 0. && self.hi.m == 0. {
            Some(0.)
        } else {
            None
        }
    }

    fn neg(self) -> Self {
        let neg = |x: ScaledF64| ScaledF64 { m: -x.m, ..x };
        Self {
            lo: neg(self.hi),
            hi: neg(self.lo),
        }
    }

    fn outward(m: f64, e: i32, up: bool) -> ScaledF64 {
        if m == 0.0 {
            return ScaledF64::ZERO;
        }
        let mut x = ScaledF64::from_f64(if up { m.next_up() } else { m.next_down() });
        x.e += e;
        x
    }

    fn add(self, other: Self) -> Self {
        // Both inputs have zero low parts. The normalized sum can vanish
        // only on exact cancellation. An omitted tail beyond 110 bits is
        // smaller than one step in either direction.
        let sum = |x: ScaledF64, y, up| {
            let z = x.add(y);
            Self::outward(z.m, z.e, up)
        };
        Self {
            lo: sum(self.lo, other.lo, false),
            hi: sum(self.hi, other.hi, true),
        }
    }

    fn mul(self, b: Self) -> Self {
        // A factor is a positive degree or a difference of point inputs.
        // Such a difference has a fixed sign (equal inputs give exact zero).
        // Outside the selected span, negate both operands for a negative
        // factor so endpoint selection still uses a nonnegative multiplier.
        let (a, b) = if b.hi.m < 0. {
            (self.neg(), b.neg())
        } else {
            (self, b)
        };
        debug_assert!(b.lo.m >= 0.);
        let product = |x: ScaledF64, up| {
            let y = if up == (x.m >= 0.) { b.hi } else { b.lo };
            Self::outward(x.m * y.m, x.e + y.e, up)
        };
        Self {
            lo: product(a.lo, false),
            hi: product(a.hi, true),
        }
    }

    fn div(self, b: Self) -> Self {
        let quotient = |x: ScaledF64, up| {
            let y = if up == (x.m >= 0.) { b.lo } else { b.hi };
            Self::outward(x.m / y.m, x.e - y.e, up)
        };
        Self {
            lo: quotient(self.lo, false),
            hi: quotient(self.hi, true),
        }
    }
}

fn overflow_bounds(first: usize, p: usize, knots: &[f64], u: f64, du: usize) -> Vec<JetBounds> {
    use JetBounds as B;
    let n = p + 1;
    let mut rows = vec![B::point(0.); (du + 1) * n];
    rows[p] = B::point(1.);
    let t = B::point(u);
    for q in 1..=p {
        for k in (0..=du.min(q)).rev() {
            let mut left = B::point(0.);
            for j in p - q + 1..=p {
                let a = B::point(knots[first + j]);
                let b = B::point(knots[first + j + q]);
                let v = rows[k.saturating_sub(1) * n + j].div(b.add(a.neg()));
                let (right, next) = if k == 0 {
                    (v.mul(b.add(t.neg())), v.mul(t.add(a.neg())))
                } else {
                    let d = v.mul(B::point(q as f64));
                    (d.neg(), d)
                };
                rows[k * n + j - 1] = left.add(right);
                left = next;
            }
            rows[k * n + p] = left;
        }
    }
    rows
}

// Compute one derivative on its dependency triangle. Degree q contributes
// only order max(0, q - (p-k)). Combining denominators only inside this
// support avoids LCMs involving unrelated knots or derivative orders.
#[cfg(feature = "exact-recovery")]
fn exact_component(first: usize, p: usize, knots: &[f64], u: f64, col: usize, k: usize) -> f64 {
    use num_bigint::BigInt;
    let (grid, unit) =
        integer_grid(std::iter::once(u).chain(knots[first + 1..=first + 2 * p].iter().copied()));
    let mut row = vec![BigInt::ZERO; p + 1];
    row[p] = 1.into();
    let mut denom = BigInt::from(1);
    for q in 1..=p {
        let lo = (p - q + 1).max(col);
        let hi = p.min(col + p - q + 1);
        let widths: Vec<_> = (lo..=hi).map(|j| &grid[j + q] - &grid[j]).collect();
        // Prefix and suffix products give each denominator's complement
        // without division. A shared width needs just one factor.
        let shared = widths.iter().all(|w| w == &widths[0]);
        let mut prefix = vec![BigInt::from(1)];
        if shared {
            denom *= &widths[0];
        } else {
            for w in &widths {
                prefix.push(prefix.last().unwrap() * w);
            }
            denom *= prefix.pop().unwrap();
        }
        let mut suffix = BigInt::from(1);
        let mut right = BigInt::ZERO;
        for j in (lo..=hi).rev() {
            let v = if shared {
                std::mem::take(&mut row[j])
            } else {
                let v = &row[j] * &prefix[j - lo] * &suffix;
                suffix *= &widths[j - lo];
                v
            };
            let (left, next) = if q <= p - k {
                ((&grid[0] - &grid[j]) * &v, (&grid[j + q] - &grid[0]) * v)
            } else {
                let d = v * q;
                (d.clone(), -d)
            };
            row[j] = left + right;
            right = next;
        }
        row[lo - 1] = right;
    }
    ScaledF64::from_integer(&row[col], -unit * k as i32)
        .div(ScaledF64::from_integer(&denom, 0))
        .to_f64()
}

// Even with finite p/h, later differences can overflow before cancellation.
// Keep the original value and first derivative, including their rounding.
#[cold]
fn recover_higher_derivatives(
    span: usize,
    u: f64,
    knots: &[f64],
    degree: usize,
    du: usize,
    ders: &mut [f64],
) -> Result<(), RecoveryError> {
    let stride = degree + 1;
    if ders[2 * stride..(du + 1) * stride]
        .iter()
        .all(|x| x.is_finite())
    {
        return Ok(());
    }
    let first = span - degree;
    let stencil = &knots[first + 1..=span + degree];
    if !u.is_finite()
        || knots[span] >= knots[span + 1]
        || !stencil.iter().all(|v| v.is_finite())
        || !stencil.windows(2).all(|w| w[0] <= w[1])
    {
        return Ok(());
    }
    let bounds = overflow_bounds(first, degree, knots, u, du);
    for j in 2 * stride..(du + 1) * stride {
        if !ders[j].is_finite() {
            ders[j] = match bounds[j].certified() {
                Some(value) => value,
                #[cfg(feature = "exact-recovery")]
                None => exact_component(first, degree, knots, u, j % stride, j / stride),
                #[cfg(not(feature = "exact-recovery"))]
                None => return Err(EXACT_REQUIRED),
            };
        }
    }
    Ok(())
}

pub fn ders_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
) -> Result<Vec<f64>, BasisError> {
    if order > MAX_DERIV_ORDER {
        return Err(BasisError::InvalidRange {
            reason: "derivative order exceeds maximum supported order (1024)",
        });
    }
    let len = derivative_len(degree, order)?;
    validate_span(span, degree, knots)?;
    let mut ders = vec![0.0; len];
    ders_basis_funs_into(span, u, degree, order, knots, &mut ders)?;
    Ok(ders)
}

fn single_basis_span(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
) -> Result<Option<usize>, BasisError> {
    let expected = degree.checked_add(2).ok_or(SIZE_OVERFLOW)?;
    let max_index =
        knots
            .len()
            .checked_sub(expected)
            .ok_or(BasisError::InvalidKnotVectorLength {
                expected,
                actual: knots.len(),
            })?;
    if i > max_index {
        return Err(BasisError::InvalidBasisIndex {
            index: i,
            max_index,
        });
    }
    if !u.is_finite() {
        return Ok(None);
    }
    let end = knots[max_index + 1];
    let left = knots[degree] < end && (u == end || u == knots[knots.len() - 1]);
    let support = &knots[i..i + expected];
    let split = if left {
        support.partition_point(|&k| k < u)
    } else {
        support.partition_point(|&k| k <= u)
    };
    Ok((1..support.len()).contains(&split).then(|| split - 1))
}

pub fn one_basis_fun(degree: usize, knots: &[f64], i: usize, u: f64) -> Result<f64, BasisError> {
    let span = single_basis_span(degree, knots, i, u)?;
    if i == 0 && u.is_finite() && u == knots[0] {
        return Ok(1.);
    }
    let Some(span) = span else {
        return Ok(0.);
    };
    if degree <= STACK_DEGREE_LIMIT {
        let mut n_buf = [0.0; STACK_DEGREE_LIMIT + 1];
        Ok(one_basis_fun_kernel(
            degree,
            knots,
            i,
            u,
            span,
            &mut n_buf[..=degree],
        ))
    } else {
        let mut n_buf = vec![0.0; degree + 1];
        Ok(one_basis_fun_kernel(degree, knots, i, u, span, &mut n_buf))
    }
}

fn one_basis_fun_kernel(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    span: usize,
    n_buf: &mut [f64],
) -> f64 {
    n_buf[span] = 1.;
    for k in 1..=degree {
        let mut saved = if n_buf[0] == 0.0 {
            0.0
        } else {
            let (_, wl) = safe_knot_ratios(u, knots[i], knots[i + k]);
            n_buf[0] * wl
        };

        for j in 0..=(degree - k) {
            let u_left = knots[i + j + 1];
            let u_right = knots[i + j + k + 1];
            if n_buf[j + 1] == 0.0 {
                n_buf[j] = saved;
                saved = 0.0;
            } else {
                let (wr, wl) = safe_knot_ratios(u, u_left, u_right);
                let val = n_buf[j + 1];
                n_buf[j] = saved + val * wr;
                saved = val * wl;
            }
        }
    }

    n_buf[0]
}

pub fn ders_one_basis_fun(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    order: usize,
) -> Result<Vec<f64>, BasisError> {
    let span = single_basis_span(degree, knots, i, u)?;
    if order > MAX_DERIV_ORDER {
        return Err(BasisError::InvalidRange {
            reason: "derivative order exceeds maximum supported order (1024)",
        });
    }

    let mut ders = vec![0.0; derivative_len(0, order)?];
    let Some(span) = span else {
        return Ok(ders);
    };
    let table_len = derivative_len(degree, degree)?;

    let stride = basis_stride(degree)?;
    if degree <= STACK_DEGREE_LIMIT {
        let mut n_tbl = [0.0; (STACK_DEGREE_LIMIT + 1) * (STACK_DEGREE_LIMIT + 1)];
        let mut nd = [0.0; STACK_DEGREE_LIMIT + 1];
        n_tbl[span * stride] = 1.;
        ders_one_basis_fun_kernel(
            degree,
            knots,
            i,
            u,
            order,
            &mut ders,
            &mut n_tbl[..stride * stride],
            &mut nd[..stride],
        );
    } else {
        let mut n_tbl = vec![0.0; table_len];
        n_tbl[span * stride] = 1.;
        let mut nd = vec![0.0; stride];
        ders_one_basis_fun_kernel(degree, knots, i, u, order, &mut ders, &mut n_tbl, &mut nd);
    }

    if ders.iter().any(|v| !v.is_finite()) {
        let support = &knots[i..=i + degree + 1];
        if support.iter().all(|k| k.is_finite())
            && support.windows(2).all(|pair| pair[0] <= pair[1])
        {
            // Extend the local support so the selected span has a complete
            // stencil even outside the knot vector's global active domain.
            let mut local = vec![support[0]; degree];
            local.extend_from_slice(support);
            local.resize(local.len() + degree, support[degree + 1]);
            let span = degree + span;
            let jet = scaled_basis_jet(span, u, &local, degree, order.min(degree));
            let column = 2 * degree - span;
            let first = span - degree;
            let mut bounds = None;
            for (k, (dst, row)) in ders.iter_mut().zip(jet.chunks_exact(stride)).enumerate() {
                *dst = row[column].to_f64();
                // As in the scaled dense path, order p has no cancellation.
                if (2..degree).contains(&k) && !dst.is_finite() {
                    let intervals = bounds.get_or_insert_with(|| {
                        overflow_bounds(first, degree, &local, u, order.min(degree - 1))
                    });
                    *dst = match intervals[k * stride + column].certified() {
                        Some(value) => value,
                        #[cfg(feature = "exact-recovery")]
                        None => exact_component(first, degree, &local, u, column, k),
                        #[cfg(not(feature = "exact-recovery"))]
                        None => return Err(EXACT_REQUIRED),
                    };
                }
            }
        }
    }
    Ok(ders)
}

#[allow(clippy::too_many_arguments)]
fn ders_one_basis_fun_kernel(
    degree: usize,
    knots: &[f64],
    i: usize,
    u: f64,
    order: usize,
    ders: &mut [f64],
    n_tbl: &mut [f64],
    nd: &mut [f64],
) {
    let stride = degree + 1;

    for k in 1..=degree {
        let mut saved = if n_tbl[k - 1] == 0.0 {
            0.0
        } else {
            let (_, wl) = safe_knot_ratios(u, knots[i], knots[i + k]);
            n_tbl[k - 1] * wl
        };

        for j in 0..=(degree - k) {
            let u_left = knots[i + j + 1];
            let u_right = knots[i + j + k + 1];
            let next_val = n_tbl[(j + 1) * stride + (k - 1)];
            if next_val == 0.0 {
                n_tbl[j * stride + k] = saved;
                saved = 0.0;
            } else {
                let (wr, wl) = safe_knot_ratios(u, u_left, u_right);
                n_tbl[j * stride + k] = saved + next_val * wr;
                saved = next_val * wl;
            }
        }
    }

    ders[0] = n_tbl[degree];

    let du = order.min(degree);
    for k in 1..=du {
        for j in 0..=k {
            nd[j] = n_tbl[j * stride + (degree - k)];
        }

        for jj in 1..=k {
            let mut saved = if nd[0] == 0.0 {
                0.0
            } else {
                safe_div_knot_span(nd[0], knots[i], knots[i + degree - k + jj])
            };
            let factor = (degree - k + jj) as f64;
            for j in 0..=(k - jj) {
                let u_left = knots[i + j + 1];
                let u_right = knots[i + j + degree - k + jj + 1];
                if nd[j + 1] == 0.0 {
                    nd[j] = factor * saved;
                    saved = 0.0;
                } else {
                    let temp = safe_div_knot_span(nd[j + 1], u_left, u_right);
                    nd[j] = factor * (saved - temp);
                    saved = temp;
                }
            }
        }
        ders[k] = nd[0];
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub data: Vec<f64>,
    pub indices: Vec<usize>,
    pub indptr: Vec<usize>,
    pub nrows: usize,
    pub ncols: usize,
}

impl CsrMatrix {
    pub fn as_csr_slices(&self) -> (&[f64], &[usize], &[usize]) {
        (&self.data, &self.indices, &self.indptr)
    }

    pub fn write_csc_into(
        &self,
        values: &mut [f64],
        rows: &mut [usize],
        colptr: &mut [usize],
        cursor: &mut [usize],
    ) -> Result<(), BasisError> {
        let nnz = self.data.len();
        if self.nrows.checked_add(1) != Some(self.indptr.len())
            || self.indptr[0] != 0
            || self.indptr[self.nrows] != nnz
            || self.indptr.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(BasisError::InvalidRange {
                reason: "invalid CSR row pointers",
            });
        }
        if self.indices.len() != nnz {
            return Err(BasisError::InvalidRange {
                reason: "CSR column index count must match data length",
            });
        }
        let colptr_len = self.ncols.checked_add(1).ok_or(BasisError::InvalidRange {
            reason: "column count overflows CSC pointer length",
        })?;
        for (expected, actual) in [
            (nnz, values.len()),
            (nnz, rows.len()),
            (colptr_len, colptr.len()),
            (self.ncols, cursor.len()),
        ] {
            if actual != expected {
                return Err(BasisError::OutputBufferMismatch { expected, actual });
            }
        }
        if self.indices.iter().any(|&col| col >= self.ncols) {
            return Err(BasisError::InvalidRange {
                reason: "CSR column index out of bounds",
            });
        }

        colptr.fill(0);
        for &col in &self.indices {
            colptr[col + 1] += 1;
        }
        for col in 0..self.ncols {
            colptr[col + 1] += colptr[col];
        }
        cursor.copy_from_slice(&colptr[..self.ncols]);
        for (row, bounds) in self.indptr.windows(2).enumerate() {
            for k in bounds[0]..bounds[1] {
                let col = self.indices[k];
                let pos = cursor[col];
                values[pos] = self.data[k];
                rows[pos] = row;
                cursor[col] += 1;
            }
        }
        Ok(())
    }
}

fn validate_basis_knots(knots: &[f64], degree: usize) -> Result<usize, BasisError> {
    let min_knots = basis_stride(degree)?.checked_mul(2).ok_or(SIZE_OVERFLOW)?;
    if knots.len() < min_knots {
        return Err(BasisError::InvalidKnotVectorLength {
            expected: min_knots,
            actual: knots.len(),
        });
    }
    if let Some((index, &value)) = knots.iter().enumerate().find(|(_, k)| !k.is_finite()) {
        return Err(BasisError::NonFiniteValue {
            context: "knots",
            index,
            value,
        });
    }
    for i in 1..knots.len() {
        if knots[i] < knots[i - 1] {
            return Err(BasisError::NonMonotonicKnotVector {
                index: i - 1,
                prev: knots[i - 1],
                next: knots[i],
            });
        }
    }

    let ncols = knots.len() - degree - 1;
    let u_min = knots[degree];
    let u_max = knots[ncols];
    if u_min >= u_max {
        return Err(BasisError::DegenerateDomain {
            start: u_min,
            end: u_max,
        });
    }

    Ok(ncols)
}

pub fn basis_matrix_csr(
    knots: &[f64],
    degree: usize,
    params: &[f64],
    deriv_order: usize,
) -> Result<CsrMatrix, BasisError> {
    let ncols = validate_basis_knots(knots, degree)?;
    let jet_len = derivative_len(degree, deriv_order)?;
    if deriv_order == 0 {
        checked_span_recip_len(degree)?;
    }
    let n = ncols - 1;
    let u_min = knots[degree];
    let u_max = knots[ncols];
    let nrows = params.len();
    let ptr_len = nrows.checked_add(1).ok_or(SIZE_OVERFLOW)?;
    if nrows == 0 {
        return Ok(CsrMatrix {
            data: Vec::new(),
            indices: Vec::new(),
            indptr: vec![0],
            nrows: 0,
            ncols,
        });
    }

    for &u in params {
        if !u.is_finite() || u < u_min || u > u_max {
            return Err(BasisError::ParameterOutOfDomain {
                u,
                start: u_min,
                end: u_max,
            });
        }
    }

    let p1 = basis_stride(degree)?;
    if deriv_order > degree {
        return Ok(CsrMatrix {
            data: Vec::new(),
            indices: Vec::new(),
            indptr: vec![0; ptr_len],
            nrows,
            ncols,
        });
    }

    let nnz = nrows
        .checked_mul(p1)
        .filter(|&len| len <= isize::MAX as usize / size_of::<f64>())
        .ok_or(BasisError::InvalidRange {
            reason: "sparse basis matrix size overflows usize",
        })?;
    let mut data = Vec::with_capacity(nnz);
    let mut indices = Vec::with_capacity(nnz);
    let mut indptr = Vec::with_capacity(ptr_len);
    indptr.push(0);

    let mut hint = degree;
    if deriv_order == 0 {
        let mut basis = vec![0.0_f64; p1];
        let mut left = vec![0.0_f64; p1];
        let mut right = vec![0.0_f64; p1];
        for &u in params {
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            basis_funs_into(span, u, degree, knots, &mut basis, &mut left, &mut right)?;
            let first = span - degree;
            data.extend_from_slice(&basis);
            for j in 0..p1 {
                indices.push(first + j);
            }
            indptr.push(data.len());
        }
    } else {
        derivative_len(degree, degree)?;
        let mut scratch = DersBasisScratch::new(degree);
        let mut ders = vec![0.0_f64; jet_len];
        let row_off = jet_len - p1;
        for &u in params {
            let span = find_span_from_hint(n, degree, u, knots, hint);
            hint = span;
            scratch::ders_basis_funs_with_scratch(
                span,
                u,
                degree,
                deriv_order,
                knots,
                &mut ders,
                &mut scratch,
            )
            .map_err(recovery_error)?;
            let first = span - degree;
            data.extend_from_slice(&ders[row_off..row_off + p1]);
            for j in 0..p1 {
                indices.push(first + j);
            }
            indptr.push(data.len());
        }
    }

    Ok(CsrMatrix {
        data,
        indices,
        indptr,
        nrows,
        ncols,
    })
}

#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct ScaledF64 {
    m: f64,
    lo: f64,
    e: i32,
}

#[allow(clippy::should_implement_trait)]
impl ScaledF64 {
    #[doc(hidden)]
    pub const ZERO: Self = Self {
        lo: 0.0,
        m: 0.0,
        e: 0,
    };

    #[inline]
    #[doc(hidden)]
    pub fn from_f64(x: f64) -> Self {
        if x == 0.0 || !x.is_finite() {
            return Self {
                lo: 0.0,
                m: x,
                e: 0,
            };
        }
        let bits = x.to_bits();
        let sign = bits & (1u64 << 63);
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        if raw_exp == 0 {
            let scaled = x * f64::from_bits((1023u64 + 64) << 52);
            let sb = scaled.to_bits();
            let s_exp = ((sb >> 52) & 0x7ff) as i32;
            let mant = f64::from_bits(sign | (1022u64 << 52) | (sb & 0x000f_ffff_ffff_ffff));
            Self {
                m: mant,
                lo: 0.0,
                e: s_exp - 1022 - 64,
            }
        } else {
            let mant = f64::from_bits(sign | (1022u64 << 52) | (bits & 0x000f_ffff_ffff_ffff));
            Self {
                m: mant,
                lo: 0.0,
                e: raw_exp - 1022,
            }
        }
    }

    // TwoSum retains the low part when adjacent knot differences or
    // derivative terms cancel. A single mantissa loses half the slope
    // at next_down(0.5) for the quadratic middle Bernstein basis.
    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let hi = a + b;
        let v = hi - a;
        (hi, (a - (hi - v)) + (b - v))
    }

    fn normalize(m: f64, lo: f64, e: i32) -> Self {
        let (hi, rem) = Self::two_sum(m, lo);
        let mut s = Self::from_f64(hi);
        if hi != 0.0 {
            if rem != 0.0 {
                s.lo = rem * 2.0_f64.powi(-s.e);
            }
            s.e = e.saturating_add(s.e);
        }
        s
    }

    #[doc(hidden)]
    pub fn add(self, rhs: Self) -> Self {
        if self.m == 0.0 {
            return rhs;
        }
        if rhs.m == 0.0 {
            return self;
        }
        let (a, b) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = a.e - b.e;
        // Two binary64 significands plus guard bits.
        if diff > 110 {
            return a;
        }
        let scale = f64::from_bits(((1023 - diff) as u64) << 52);
        let (hi, err) = Self::two_sum(a.m, b.m * scale);
        Self::normalize(hi, err + (a.lo + b.lo * scale), a.e)
    }

    #[doc(hidden)]
    pub fn larger_abs(self, rhs: Self) -> bool {
        self.m != 0.0
            && (rhs.m == 0.0 || self.e > rhs.e || (self.e == rhs.e && self.m.abs() > rhs.m.abs()))
    }

    #[doc(hidden)]
    pub fn sub(self, rhs: Self) -> Self {
        self.add(Self {
            m: -rhs.m,
            lo: -rhs.lo,
            e: rhs.e,
        })
    }

    #[doc(hidden)]
    pub fn mul(self, rhs: Self) -> Self {
        let hi = self.m * rhs.m;
        let err = self.m.mul_add(rhs.m, -hi) + (self.m * rhs.lo + self.lo * rhs.m);
        Self::normalize(hi, err, self.e.saturating_add(rhs.e))
    }

    #[doc(hidden)]
    pub fn div(self, rhs: Self) -> Self {
        let q = self.m / rhs.m;
        let err = (-q).mul_add(rhs.m, self.m) + (self.lo - q * rhs.lo);
        Self::normalize(q, err / rhs.m, self.e.saturating_sub(rhs.e))
    }

    // The low part may contain only arithmetic noise when the high
    // part is exactly halfway between two subnormal grid points.
    #[doc(hidden)]
    pub fn subnormal_midpoint(self) -> bool {
        (-1074..=-1022).contains(&self.e) && self.subnormal_units().fract().abs() == 0.5
    }

    fn subnormal_units(self) -> f64 {
        self.m * f64::from_bits(((1023 + self.e + 1074) as u64) << 52)
    }

    #[inline]
    #[doc(hidden)]
    pub fn to_f64(self) -> f64 {
        if self.m == 0.0 || !self.m.is_finite() {
            return self.m;
        }
        if self.e > 1024 {
            return if self.m.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if self.e == 1024 {
            return (self.m * 2.0) * f64::from_bits(2046u64 << 52);
        }
        if self.e >= -1021 {
            return self.m * f64::from_bits(((1023 + self.e) as u64) << 52);
        }
        if self.e < -1074 {
            return 0.0_f64.copysign(self.m);
        }
        // Express the normalized high part in exact multiples of 2^-1074.
        // Only at a half-integer can the nonoverlapping low part change
        // rounding. Scaling the high part directly would round twice.
        let units = self.subnormal_units();
        let nearest = if units.fract().abs() == 0.5 && self.lo != 0.0 {
            if self.lo > 0.0 {
                units.ceil()
            } else {
                units.floor()
            }
        } else {
            units.round_ties_even()
        };
        nearest * f64::from_bits(1)
    }
}

/// A positive basis may round to zero before its weight or control is
/// applied. At knots, exclude structural zeros on the selected side.
#[doc(hidden)]
pub fn needs_scaled_basis(span: usize, u: f64, knots: &[f64], row: &[f64]) -> bool {
    let p = row.len() - 1;
    if row[0].is_normal() && row[p].is_normal() {
        return false;
    }
    row.iter().enumerate().any(|(j, &v)| {
        !v.is_finite() || (!v.is_normal() && knots[span - p + j] < u && u < knots[span + j + 1])
    })
}

/// Represent finite binary64 inputs as integer multiples of one binary unit.
/// Removing trailing zeros keeps common engineering coordinates small.
#[doc(hidden)]
#[cfg(feature = "exact-recovery")]
pub fn integer_grid(values: impl Iterator<Item = f64>) -> (Vec<num_bigint::BigInt>, i32) {
    use num_bigint::BigInt;
    let parts: Vec<_> = values
        .map(|x| {
            let bits = x.abs().to_bits();
            let exponent = (bits >> 52) as i32;
            let mut m = bits & ((1u64 << 52) - 1);
            if exponent != 0 {
                m |= 1u64 << 52;
            }
            if m == 0 {
                return (0, 0);
            }
            let shift = m.trailing_zeros();
            let signed = (m >> shift) as i64;
            (
                if x.is_sign_negative() {
                    -signed
                } else {
                    signed
                },
                exponent.max(1) - 1075 + shift as i32,
            )
        })
        .collect();
    let unit = parts
        .iter()
        .filter(|(m, _)| *m != 0)
        .map(|(_, e)| *e)
        .min()
        .unwrap_or(0);
    let grid = parts
        .into_iter()
        .map(|(m, e)| BigInt::from(m) << (e - unit).max(0) as usize)
        .collect();
    (grid, unit)
}

/// A2.3 on an integer parameter grid. Each level has one common
/// denominator (the lcm of its active widths times the previous one).
/// It cancels in the rational quotient. Row k is in grid units.
#[doc(hidden)]
#[cfg(feature = "exact-recovery")]
pub fn integer_basis_jet(
    first: usize,
    p: usize,
    knots: &[f64],
    t: f64,
    du: usize,
) -> (Vec<num_bigint::BigInt>, i32) {
    use num_bigint::BigInt;
    use num_integer::Integer;
    let (grid, unit) =
        integer_grid(std::iter::once(t).chain(knots[first + 1..=first + 2 * p].iter().copied()));
    let n = p + 1;
    let mut rows = vec![BigInt::ZERO; (du + 1) * n];
    rows[p] = 1.into();
    for q in 1..=p {
        let start = p - q;
        let widths: Vec<_> = (start + 1..=p).map(|j| &grid[j + q] - &grid[j]).collect();
        let common = widths.iter().fold(BigInt::from(1), |x, d| x.lcm(d));
        let factors: Vec<_> = widths.iter().map(|d| &common / d).collect();
        for k in (0..=du.min(q)).rev() {
            let mut left = BigInt::ZERO;
            for j in start + 1..=p {
                let v = &rows[k.saturating_sub(1) * n + j] * &factors[j - start - 1];
                let (right, next) = if k == 0 {
                    ((&grid[j + q] - &grid[0]) * &v, (&grid[0] - &grid[j]) * v)
                } else {
                    let d = v * q;
                    (-&d, d)
                };
                rows[k * n + j - 1] = left + right;
                left = next;
            }
            rows[k * n + p] = left;
        }
    }
    (rows, unit)
}

#[cfg(feature = "exact-recovery")]
impl ScaledF64 {
    /// Keep two significands without first converting a large integer to f64.
    #[doc(hidden)]
    pub fn from_integer(x: &num_bigint::BigInt, unit: i32) -> Self {
        let shift = x.bits().saturating_sub(106) as usize;
        let top = u128::try_from(x.magnitude() >> shift).expect("at most 106 bits");
        let hi = (top >> 53) as f64;
        let lo = (top & ((1u128 << 53) - 1)) as f64;
        let sign = if x.sign() == num_bigint::Sign::Minus {
            -1.0
        } else {
            1.0
        };
        Self::normalize(
            sign * hi * 9007199254740992.0,
            sign * lo,
            unit + shift as i32,
        )
    }
}

/// Compute physical derivatives without rounding the intermediate basis
/// to the exponent range of f64. Descending derivative order preserves
/// the previous degree until both adjacent children have consumed it.
#[doc(hidden)]
pub fn scaled_basis_jet(span: usize, u: f64, knots: &[f64], p: usize, du: usize) -> Vec<ScaledF64> {
    use ScaledF64 as S;
    let n = p + 1;
    let mut rows = vec![S::ZERO; (du + 1) * n];
    rows[p] = S::from_f64(1.0);
    let t = S::from_f64(u);
    for q in 1..=p {
        let start = p - q;
        for k in (0..=du.min(q)).rev() {
            let mut left = S::ZERO;
            for j in start + 1..=p {
                let i = span - p + j;
                let a = S::from_f64(knots[i]);
                let b = S::from_f64(knots[i + q]);
                // Every interval includes the selected positive span.
                let v = rows[k.saturating_sub(1) * n + j].div(b.sub(a));
                let (right, next) = if k == 0 {
                    (b.sub(t).mul(v), t.sub(a).mul(v))
                } else {
                    let d = S::from_f64(q as f64).mul(v);
                    (S::ZERO.sub(d), d)
                };
                rows[k * n + j - 1] = left.add(right);
                left = next;
            }
            rows[k * n + p] = left;
        }
    }
    rows
}

fn hodograph_band_scaled(
    knots: &[f64],
    degree: usize,
    order: usize,
    ncols: usize,
    live: &[Vec<bool>],
) -> Result<Vec<f64>, BasisError> {
    let mut prev = Vec::new();
    prev.try_reserve_exact(ncols)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    prev.resize(ncols, ScaledF64::from_f64(1.0));

    for k in 1..=order {
        let prev_width = k;
        let cur_rows = ncols - k;
        let cur_width = k + 1;
        let cur_len = cur_rows
            .checked_mul(cur_width)
            .ok_or(BasisError::InvalidRange {
                reason: "hodograph matrix size overflows usize",
            })?;
        let mut next = Vec::new();
        next.try_reserve_exact(cur_len)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        next.resize(cur_len, ScaledF64::ZERO);

        let tmp = (degree - k + 1) as f64;
        let live_row = &live[k - 1];
        for (i, &is_live) in live_row.iter().enumerate() {
            if !is_live {
                continue;
            }
            let u_lo = knots[i + k];
            let u_hi = knots[i + degree + 1];
            let d = u_hi - u_lo;
            let alpha = if d.is_finite() {
                ScaledF64::from_f64(tmp).div(ScaledF64::from_f64(d))
            } else {
                ScaledF64::from_f64(0.5 * tmp).div(ScaledF64::from_f64(0.5 * u_hi - 0.5 * u_lo))
            };
            let dst_off = i * cur_width;
            let p_lo_off = i * prev_width;
            let p_hi_off = (i + 1) * prev_width;
            for c in 0..cur_width {
                let next_coeff = if c == 0 {
                    ScaledF64::ZERO
                } else {
                    prev[p_hi_off + c - 1]
                };
                let prev_coeff = if c == k {
                    ScaledF64::ZERO
                } else {
                    prev[p_lo_off + c]
                };
                let diff = next_coeff.sub(prev_coeff);
                next[dst_off + c] = alpha.mul(diff);
            }
        }
        prev = next;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(prev.len())
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    for (index, &s) in prev.iter().enumerate() {
        let value = s.to_f64();
        if !value.is_finite() {
            return Err(BasisError::NonFiniteValue {
                context: "hodograph_matrix_csr",
                index,
                value,
            });
        }
        out.push(value);
    }
    Ok(out)
}

pub fn hodograph_matrix_csr(
    knots: &[f64],
    degree: usize,
    order: usize,
) -> Result<CsrMatrix, BasisError> {
    let ncols = validate_basis_knots(knots, degree)?;
    if order > degree {
        return Err(BasisError::InvalidDerivativeOrder {
            order,
            min_order: 0,
            max_order: degree,
        });
    }

    if order == 0 {
        let mut data = Vec::new();
        let mut indices = Vec::new();
        let mut indptr = Vec::new();
        data.try_reserve_exact(ncols)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        indices
            .try_reserve_exact(ncols)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        indptr
            .try_reserve_exact(ncols.checked_add(1).ok_or(SIZE_OVERFLOW)?)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        data.resize(ncols, 1.0);
        indices.extend(0..ncols);
        indptr.extend(0..=ncols);
        return Ok(CsrMatrix {
            data,
            indices,
            indptr,
            nrows: ncols,
            ncols,
        });
    }

    let mut live: Vec<Vec<bool>> = Vec::with_capacity(order);
    for k in 1..=order {
        let cur_rows = ncols - k;
        let mut row = Vec::new();
        row.try_reserve_exact(cur_rows)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        row.resize(cur_rows, false);
        live.push(row);
    }
    let last_rows = ncols - order;
    for i in 0..last_rows {
        live[order - 1][i] = knots[i + degree + 1] > knots[i + order];
    }
    for k in (1..order).rev() {
        let cur_rows = ncols - k;
        let next_rows = ncols - (k + 1);
        for i in 0..cur_rows {
            if knots[i + degree + 1] > knots[i + k] {
                let feeds_right = i < next_rows && live[k][i];
                let feeds_left = i > 0 && live[k][i - 1];
                live[k - 1][i] = feeds_right || feeds_left;
            }
        }
    }

    let mut prev: Vec<f64> = Vec::new();
    prev.try_reserve_exact(ncols)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    prev.resize(ncols, 1.0_f64);

    let mut needs_scaled = false;
    for k in 1..=order {
        let prev_width = k;
        let cur_rows = ncols - k;
        let cur_width = k + 1;
        let cur_len = cur_rows
            .checked_mul(cur_width)
            .ok_or(BasisError::InvalidRange {
                reason: "hodograph matrix size overflows usize",
            })?;
        let mut next: Vec<f64> = Vec::new();
        next.try_reserve_exact(cur_len)
            .map_err(|_| BasisError::InvalidRange {
                reason: "hodograph matrix allocation failed",
            })?;
        next.resize(cur_len, 0.0_f64);

        let tmp = (degree - k + 1) as f64;
        let live_row = &live[k - 1];
        for (i, &is_live) in live_row.iter().enumerate() {
            if !is_live {
                continue;
            }
            let u_lo = knots[i + k];
            let u_hi = knots[i + degree + 1];
            let alpha = safe_div_knot_span(tmp, u_lo, u_hi);
            let alpha_abs = alpha.abs();
            if !(1e-150..=1e150).contains(&alpha_abs) {
                needs_scaled = true;
                break;
            }
            let dst_off = i * cur_width;
            let p_lo_off = i * prev_width;
            let p_hi_off = (i + 1) * prev_width;
            for c in 0..cur_width {
                let next_coeff = if c == 0 { 0.0 } else { prev[p_hi_off + c - 1] };
                let prev_coeff = if c == k { 0.0 } else { prev[p_lo_off + c] };
                let diff = next_coeff - prev_coeff;
                if diff == 0.0 {
                    continue;
                }
                let val = alpha * diff;
                let va = val.abs();
                if !(1e-250..=1e250).contains(&va) {
                    needs_scaled = true;
                    break;
                }
                next[dst_off + c] = val;
            }
            if needs_scaled {
                break;
            }
        }
        if needs_scaled {
            break;
        }
        prev = next;
    }

    let data = if needs_scaled {
        hodograph_band_scaled(knots, degree, order, ncols, &live)?
    } else {
        prev
    };

    let nrows = ncols - order;
    let width = order.checked_add(1).ok_or(SIZE_OVERFLOW)?;
    let nnz = data.len();
    let mut indices = Vec::new();
    let mut indptr = Vec::new();
    indices
        .try_reserve_exact(nnz)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    indptr
        .try_reserve_exact(nrows.checked_add(1).ok_or(SIZE_OVERFLOW)?)
        .map_err(|_| BasisError::InvalidRange {
            reason: "hodograph matrix allocation failed",
        })?;
    indptr.push(0);
    for i in 0..nrows {
        for c in 0..width {
            indices.push(i + c);
        }
        indptr.push(indices.len());
    }

    Ok(CsrMatrix {
        data,
        indices,
        indptr,
        nrows,
        ncols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_csr_and_csc_buffers_are_transactional() {
        let valid = CsrMatrix {
            data: vec![1.],
            indices: vec![0],
            indptr: vec![0, 1],
            nrows: 1,
            ncols: 1,
        };
        let check = |matrix: &CsrMatrix, [nv, nr, np, nc]: [usize; 4]| {
            let mut values = [11.; 2];
            let mut rows = [12; 2];
            let mut pointers = [13; 3];
            let mut cursor = [14; 2];
            assert!(matrix
                .write_csc_into(
                    &mut values[..nv],
                    &mut rows[..nr],
                    &mut pointers[..np],
                    &mut cursor[..nc]
                )
                .is_err());
            assert_eq!(
                (values, rows, pointers, cursor),
                ([11.; 2], [12; 2], [13; 3], [14; 2])
            );
        };
        let sizes = [1, 1, 2, 1];
        for matrix in [
            CsrMatrix {
                indices: vec![],
                ..valid.clone()
            },
            CsrMatrix {
                indptr: vec![],
                ..valid.clone()
            },
            CsrMatrix {
                indptr: vec![1, 1],
                ..valid.clone()
            },
            CsrMatrix {
                nrows: 3,
                indptr: vec![0, 1, 0, 1],
                ..valid.clone()
            },
            CsrMatrix {
                indptr: vec![0, usize::MAX],
                ..valid.clone()
            },
            CsrMatrix {
                indices: vec![1],
                ..valid.clone()
            },
            CsrMatrix {
                nrows: usize::MAX,
                ..valid.clone()
            },
            CsrMatrix {
                ncols: usize::MAX,
                ..valid.clone()
            },
        ] {
            check(&matrix, sizes);
        }
        for j in 0..4 {
            for len in [sizes[j] - 1, sizes[j] + 1] {
                let mut bad = sizes;
                bad[j] = len;
                check(&valid, bad);
            }
        }
    }

    #[test]
    fn reciprocal_table_address_limits() {
        let limit = i32::MAX as usize;
        for degree in [0, 3, 23169] {
            assert_eq!(
                checked_span_recip_len_with_limit(degree, limit),
                Ok(degree * (degree + 1) / 2)
            );
        }
        for degree in [23170, 65536, usize::MAX / 2, usize::MAX] {
            assert!(matches!(
                checked_span_recip_len_with_limit(degree, limit),
                Err(BasisError::InvalidRange { .. })
            ));
        }
    }

    #[test]
    fn reciprocal_table_overflow_preserves_buffers() {
        let degree = usize::MAX / 2;
        let mut basis = [1.; 4];
        let mut left = [2.; 4];
        let mut right = [3.; 4];
        assert!(matches!(
            basis_funs_into(degree, 0.5, degree, &[], &mut basis, &mut left, &mut right),
            Err(BasisError::InvalidRange { .. })
        ));
        assert_eq!(basis, [1.; 4]);
        assert_eq!(left, [2.; 4]);
        assert_eq!(right, [3.; 4]);
    }

    #[test]
    fn checked_basis_extreme_dimensions() {
        let k = &[0., 0., 0., 1., 1., 1.];
        let m = usize::MAX;
        for (s, p) in [(m, 2), (2, m), (m, m)] {
            assert!(find_span(s, p, 0., k).is_err());
            assert!(basis_funs(s, 0., p, k).is_err());
            assert!(
                basis_funs_into(s, 0., p, k, &mut [0.; 3], &mut [0.; 3], &mut [0.; 3]).is_err()
            );
            assert!(all_basis_funs(s, 0., p, k).is_err());
            assert!(
                all_basis_funs_into(s, 0., p, k, &mut [0.; 9], &mut [0.; 3], &mut [0.; 3]).is_err()
            );
            assert!(ders_basis_funs(s, 0., p, 2, k).is_err());
            assert!(ders_basis_funs_into(s, 0., p, 2, k, &mut [0.; 9]).is_err());
            assert!(one_basis_fun(p, k, s, 0.).is_err());
            assert!(ders_one_basis_fun(p, k, s, 0., 2).is_err());
            assert!(crate::validate_knot_vector(k, p, s, true, true).is_err());
            assert!(hodograph_matrix_csr(k, p, s).is_err());
            assert!(basis_matrix_csr(k, p, &[0.], s).is_err());
        }
        assert!(BasisWorkspace::new(k, m).is_err());
        assert!(BasisWorkspace::with_max_order(k, 2, m).is_err());
        let mut workspace = BasisWorkspace::new(k, 2).unwrap();
        assert!(workspace.ders_basis_funs_into(0., m, &mut []).is_err());
        assert!(ders_basis_funs(2, 0., 2, m, k).is_err());
        assert!(ders_basis_funs_into(2, 0., 2, m, k, &mut []).is_err());
        assert!(ders_one_basis_fun(2, k, 2, 0., m).is_err());
    }

    #[test]
    fn right_endpoint_columns() {
        let k = &[0., 0., 0., 1., 1., 1.];
        assert_eq!(ders_one_basis_fun(2, k, 2, 1., 2).unwrap(), [1., 2., 2.]);
        for knots in [
            &[0., 0., 0., 0.2, 0.75, 1., 1., 1.][..],
            &[0., 1., 2., 3., 4., 5., 6., 7.],
            &[-2., -1., 0., 0.1, 1., 1., 2., 4.],
            &[0., 0., 0., 1., 1., 1., 1.],
        ] {
            let n = knots.len() - 4;
            for u in [knots[n + 1], knots[knots.len() - 1]] {
                let mut extended = knots.to_vec();
                if u > knots[n + 1] {
                    extended.extend([u, u]);
                }
                let span = find_span(extended.len() - 4, 2, u, &extended).unwrap();
                let dense = ders_basis_funs(span, u, 2, 3, &extended).unwrap();
                for i in 0..=n {
                    let column = ders_one_basis_fun(2, knots, i, u, 3).unwrap();
                    for (k, &value) in column.iter().enumerate() {
                        let expected = if (span - 2..=span).contains(&i) {
                            dense[k * 3 + i + 2 - span]
                        } else {
                            0.
                        };
                        assert!(
                            (value - expected).abs() <= 1e-13 * expected.abs().max(1.),
                            "{knots:?} i={i} k={k}"
                        );
                    }
                    assert_eq!(one_basis_fun(2, knots, i, u).unwrap(), column[0]);
                }
            }
        }
    }

    #[test]
    fn bernstein_endpoint_derivatives() {
        let mut max_error = 0.0_f64;
        for p in 0..=20 {
            let mut knots = vec![0.; p + 1];
            knots.extend(std::iter::repeat_n(1., p + 1));
            for u in [0., 1.] {
                let dense = ders_basis_funs(p, u, p, p + 1, &knots).unwrap();
                for i in 0..=p {
                    let jet = ders_one_basis_fun(p, &knots, i, u, p + 1).unwrap();
                    assert_eq!(one_basis_fun(p, &knots, i, u).unwrap(), jet[0]);
                    let distance = if u == 0. { i } else { p - i };
                    let mut factorial = 1_u128;
                    let mut choose = 1_u128;
                    for (k, &actual) in jet.iter().enumerate() {
                        if k > 0 {
                            factorial *= (p + 1 - k) as u128;
                        }
                        if k > distance {
                            choose = choose * k as u128 / (k - distance) as u128;
                        }
                        let parity = if u == 0. { k + distance } else { distance };
                        let sign = if parity % 2 == 0 { 1. } else { -1. };
                        let expected = if k < distance {
                            0.
                        } else {
                            sign * (factorial * choose) as f64
                        };
                        let error = (actual - expected).abs() / expected.abs().max(1.);
                        assert!(error <= 1e-14, "p={p} u={u} i={i} k={k} error={error}");
                        assert!(
                            (dense[k * (p + 1) + i] - actual).abs()
                                <= 1e-14 * expected.abs().max(1.)
                        );
                        max_error = max_error.max(error);
                    }
                }
            }
        }
        eprintln!("Bernstein max scaled error {max_error:e}");
    }

    #[test]
    fn negative_knot_factor_reverses_interval_order() {
        let factor = JetBounds {
            lo: ScaledF64::from_f64(-4.),
            hi: ScaledF64::from_f64(-2.),
        };
        for (lo, hi, min, max) in [
            (2., 3., -12., -4.),
            (-3., -2., 4., 12.),
            (-3., 2., -8., 12.),
        ] {
            let product = JetBounds {
                lo: ScaledF64::from_f64(lo),
                hi: ScaledF64::from_f64(hi),
            }
            .mul(factor);
            assert!(product.lo.to_f64() <= min);
            assert!(product.hi.to_f64() >= max);
        }
    }

    #[test]
    fn extrapolated_bernstein_bounds_preserve_signed_factors() {
        // For a cubic on [0, 3x], B'' in units of 6/(3x)^2 is
        // [1-t, 3t-2, 1-3t, t]. Evaluate the same polynomial on both sides.
        for x in [2.0_f64.powi(-540), f64::from_bits(1 << 43)] {
            let h = 3. * x;
            let knots = [0., 0., 0., 0., h, h, h, h];
            for (u, sign) in [(-x, 1.), (h + x, -1.)] {
                let bounds = overflow_bounds(0, 3, &knots, u, 2);
                let jet = ders_basis_funs(3, u, 3, 2, &knots).unwrap();
                for (j, s) in [sign, -sign, sign, -sign].into_iter().enumerate() {
                    let expected = s * f64::INFINITY;
                    assert_eq!(bounds[8 + j].certified(), Some(expected));
                    assert_eq!(jet[8 + j], expected);
                    let b = bounds[8 + j];
                    assert!(!b.lo.larger_abs(b.hi) || s < 0.);
                    assert!(!b.hi.larger_abs(b.lo) || s > 0.);
                }
            }
        }
    }

    #[cfg(feature = "exact-recovery")]
    #[test]
    fn mixed_span_certifies_overflows_and_resolves_uncertain_signs() {
        let x = f64::from_bits(1 << 43);
        let knots: Vec<_> = (1..=25)
            .rev()
            .map(|i| -(i as f64))
            .chain(std::iter::repeat_n(0., 13))
            .chain(std::iter::repeat_n(5. * x, 13))
            .chain((1..=25).map(f64::from))
            .collect();
        let bounds = overflow_bounds(13, 24, &knots, x, 23);
        let jet = ders_basis_funs(37, x, 24, 23, &knots).unwrap();
        // Exact rational Cox-de Boor derivatives. The change of sign
        // pattern at column 21 falls inside an inconclusive interval.
        assert_eq!(bounds[23 * 25 + 21].certified(), None);
        assert_eq!(bounds[23 * 25].certified(), Some(f64::NEG_INFINITY));
        for (i, sign) in b"-+-+-+-+-+-+-+-+-+-+--+-+".iter().enumerate() {
            assert_eq!(
                jet[23 * 25 + i],
                if *sign == b'+' {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            );
        }
        assert_eq!(jet[10 * 25 + 3], f64::NEG_INFINITY);
    }

    #[cfg(feature = "exact-recovery")]
    #[test]
    fn higher_cancellation_when_first_derivative_scale_overflows() {
        // B_4^(4) = 120 (1 - 5u/h) / h^4 for the quintic Bernstein basis.
        let x = f64::from_bits(1 << 43); // 2^-1031
        let h = 5. * x;
        let mut knots = [0.; 12];
        knots[6..].fill(h);
        let mut scratch = DersBasisScratch::new(5);
        for (u, want) in [
            (x.next_down(), f64::INFINITY),
            (x, 0.),
            (x.next_up(), f64::NEG_INFINITY),
        ] {
            let first = ders_basis_funs(5, u, 5, 1, &knots).unwrap();
            for order in [4, 1, 7, 0, 4] {
                let mut jet = vec![f64::NAN; 6 * (order + 1)];
                scratch::ders_basis_funs_with_scratch(
                    5,
                    u,
                    5,
                    order,
                    &knots,
                    &mut jet,
                    &mut scratch,
                )
                .unwrap();
                if order == 0 {
                    assert_eq!(jet, ders_basis_funs(5, u, 5, 0, &knots).unwrap());
                } else {
                    assert_eq!(jet[..12], first[..]);
                }
                if order >= 4 {
                    assert_eq!(jet[28], want);
                }
            }
            assert_eq!(basis_matrix_csr(&knots, 5, &[u], 4).unwrap().data[4], want);
        }
    }

    #[cfg(feature = "exact-recovery")]
    #[test]
    fn higher_derivative_overflow_preserves_cubic_zeros() {
        let x = 2.0_f64.powi(-540);
        let h = 3.0 * x;
        let knots = [0., 0., 0., 0., h, h, h, h];
        let inf = f64::INFINITY;
        // Cubic Bernstein second derivatives, in units of 6/h²:
        // [1-t, 3t-2, 1-3t, t]. Only the zeros fit at these samples.
        let mut scratch = DersBasisScratch::new(3);
        for (u, want) in [
            (x, [inf, -inf, 0., inf]),
            (0., [inf, -inf, inf, 0.]),
            (2. * x, [inf, 0., -inf, inf]),
            (h, [0., inf, -inf, inf]),
            (x.next_down(), [inf, -inf, inf, inf]),
            (x.next_up(), [inf, -inf, -inf, inf]),
        ] {
            let first = ders_basis_funs(3, u, 3, 1, &knots).unwrap();
            assert!(first.iter().all(|v| v.is_finite()));
            for order in [0, 1, 2, 5, 1, 2] {
                let mut jet = vec![f64::NAN; 4 * (order + 1)];
                scratch::ders_basis_funs_with_scratch(
                    3,
                    u,
                    3,
                    order,
                    &knots,
                    &mut jet,
                    &mut scratch,
                )
                .unwrap();
                assert_eq!(jet[..jet.len().min(8)], first[..jet.len().min(8)]);
                if order >= 2 {
                    assert_eq!(jet[8..12], want, "u={u:e}, order={order}");
                    assert!(jet[jet.len().min(16)..].iter().all(|v| *v == 0.));
                }
            }
            assert_eq!(basis_matrix_csr(&knots, 3, &[u], 2).unwrap().data, want);
        }
    }

    #[cfg(feature = "exact-recovery")]
    #[test]
    fn cubic_second_derivative_near_cancellation_is_representable() {
        let x = 2.0_f64.powi(-520);
        let h = 3. * x;
        let knots = [0., 0., 0., 0., h, h, h, h];
        // 6(1-u/x)/h², using the distinct spacings below and above x.
        for (u, expected) in [
            (x.next_down(), (2. / 3.) * 2.0_f64.powi(987)),
            (x.next_up(), -(2. / 3.) * 2.0_f64.powi(988)),
        ] {
            let row = ders_basis_funs(3, u, 3, 2, &knots).unwrap();
            assert_eq!(row[10], expected);
        }
    }

    #[test]
    fn quadratic_derivatives_survive_intermediate_overflow() {
        for shift in [52, 51, 50] {
            let h = f64::from_bits(1 << shift); // 2^-1022, 2^-1023, 2^-1024
            let knots = [0., 0., 0., h, h, h];
            let mid = h * 0.5;
            // Bernstein slopes at t=1/2 are (-1, 0, 1) / h. At the
            // smallest width only the outer slopes exceed binary64.
            let expected = [-1.0 / h, 0., 1.0 / h];
            let csr = basis_matrix_csr(&knots, 2, &[mid], 1).unwrap();
            assert_eq!(csr.data, expected);
            assert_eq!(csr.indices, [0, 1, 2]);
            for order in [1, 2, 3] {
                let jet = ders_basis_funs(2, mid, 2, order, &knots).unwrap();
                assert_eq!(jet[..3], [0.25, 0.5, 0.25]);
                assert_eq!(jet[3..6], expected);
                if order > 2 {
                    assert_eq!(jet[9..], [0.; 3]);
                }
            }
        }
    }

    #[test]
    fn validation_195_stationary_middle_basis_on_subnormal_span() {
        let width = f64::from_bits(1 << 44); // 2^-1030
        let knots = [0.0, 0.0, 0.0, width, width, width];
        let mid = width * 0.5;
        for u in [mid, mid.next_down(), mid.next_up()] {
            let t = u / width;
            // N(u) = 2t(1-t); N'(u) = 4(1/2-t)/width.
            for order in [1, 2] {
                let ders = ders_one_basis_fun(2, &knots, 1, u, order).unwrap();
                assert_eq!(ders[0], 2.0 * t * (1.0 - t));
                assert_eq!(ders[1], (4.0 * (0.5 - t)) / width, "u={u:e}");
                if order == 2 {
                    assert_eq!(ders[2], f64::NEG_INFINITY);
                }
            }
        }
    }

    #[test]
    fn subnormal_midpoints_round_once_with_sign() {
        use ScaledF64 as S;
        let unit = f64::from_bits(1);
        for sign in [-1.0_f64, 1.0] {
            for n in [0.0_f64, 1.0, 2.0, (1_u64 << 52) as f64 - 1.0] {
                let mid = n + 0.5;
                let step = mid * 2.0_f64.powi(-60);
                for (offset, want) in [(-step, n), (0., mid.round_ties_even()), (step, n + 1.)] {
                    let x = S::from_f64(sign * mid).add(S::from_f64(sign * offset));
                    let result = x.mul(S::from_f64(unit)).to_f64();
                    assert_eq!(result.to_bits(), (sign * want * unit).to_bits());
                }
            }
        }
    }

    #[test]
    fn test_find_span_clamped_cubic() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 3, 0.0, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.25, &knots).unwrap(), 3);
        assert_eq!(find_span(4, 3, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 0.75, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 3, 1.0, &knots).unwrap(), 4);

        for &u in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_eq!(
                find_span_unchecked(4, 3, u, &knots),
                find_span(4, 3, u, &knots).unwrap()
            );
        }
    }

    #[test]
    fn test_find_span_repeated_internal_knot_and_side_and_mult() {
        let knots = [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0];
        assert_eq!(find_span(4, 2, 0.0, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.4999, &knots).unwrap(), 2);
        assert_eq!(find_span(4, 2, 0.5, &knots).unwrap(), 4);
        assert_eq!(find_span(4, 2, 1.0, &knots).unwrap(), 4);

        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.0, &knots, Side::Right).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 0.5, &knots, Side::Right).unwrap(), 4);
        assert_eq!(find_span_side(4, 2, 0.25, &knots, Side::Left).unwrap(), 2);
        assert_eq!(find_span_side(4, 2, 1.0, &knots, Side::Left).unwrap(), 4);

        assert_eq!(find_span_mult(4, 2, 0.0, &knots).unwrap(), (2, 3));
        assert_eq!(find_span_mult(4, 2, 0.25, &knots).unwrap(), (2, 0));
        assert_eq!(find_span_mult(4, 2, 0.5, &knots).unwrap(), (4, 2));
        assert_eq!(find_span_mult(4, 2, 1.0, &knots).unwrap(), (4, 3));
    }

    #[test]
    fn test_find_span_out_of_domain() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, -0.01, &knots),
            Err(BasisError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, 1.01, &knots),
            Err(BasisError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::NAN, &knots),
            Err(BasisError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::INFINITY, &knots),
            Err(BasisError::ParameterOutOfDomain { .. })
        ));
        assert!(matches!(
            find_span(2, 2, f64::NEG_INFINITY, &knots),
            Err(BasisError::ParameterOutOfDomain { .. })
        ));
    }

    #[test]
    fn test_find_span_error_paths() {
        let short_knots = [0.0, 0.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 0.5, &short_knots),
            Err(BasisError::InvalidKnotVectorLength {
                expected: 6,
                actual: 4
            })
        ));

        let equal_domain = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 1.0, &equal_domain),
            Err(BasisError::DegenerateDomain { .. })
        ));
        let inverted_domain = [0.0, 0.0, 2.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 1.5, &inverted_domain),
            Err(BasisError::DegenerateDomain { .. })
        ));
        let nan_domain = [0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(2, 2, 0.5, &nan_domain),
            Err(BasisError::DegenerateDomain { .. })
        ));
        let inf_domain = [0.0, 0.0, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY];
        assert!(matches!(
            find_span(2, 2, 0.5, &inf_domain),
            Err(BasisError::DegenerateDomain { .. })
        ));

        let non_monotonic = [0.0, 0.0, 0.0, 0.8, 0.2, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(4, 2, 0.5, &non_monotonic),
            Err(BasisError::NonMonotonicKnotVector { index: 3, .. })
        ));

        let nan_interior = [0.0, 0.0, 0.0, f64::NAN, 1.0, 1.0, 1.0];
        assert!(matches!(
            find_span(3, 2, 0.5, &nan_interior),
            Err(BasisError::NonFiniteValue {
                context: "knots",
                index: 3,
                ..
            })
        ));
    }

    #[test]
    fn test_basis_funs_partition_of_unity_and_exact_values() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let span = find_span(7, 2, 2.5, &knots).unwrap();
        assert_eq!(span, 4);

        let n = basis_funs(span, 2.5, 2, &knots).unwrap();
        assert!((n[0] - 0.125).abs() < 1e-14);
        assert!((n[1] - 0.75).abs() < 1e-14);
        assert!((n[2] - 0.125).abs() < 1e-14);
        let sum: f64 = n.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_basis_funs_degree_zero_and_c0_multiplicity_exact() {
        let knots_p0 = [0.0, 0.5, 1.0];
        let span0 = find_span(1, 0, 0.25, &knots_p0).unwrap();
        assert_eq!(span0, 0);
        let b0 = basis_funs(span0, 0.25, 0, &knots_p0).unwrap();
        assert_eq!(b0, vec![1.0]);

        let knots_c0 = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
        let span = find_span(6, 3, 0.5, &knots_c0).unwrap();
        assert_eq!(span, 6);
        let b = basis_funs(span, 0.5, 3, &knots_c0).unwrap();
        assert_eq!(b, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_basis_funs_high_degree_above_stack_limit() {
        let p = 18;
        let mut knots = vec![0.0; p + 1];
        knots.extend(std::iter::repeat_n(1.0, p + 1));

        let u = 0.5;
        let span = find_span(p, p, u, &knots).unwrap();
        assert_eq!(span, p);
        let b = basis_funs(span, u, p, &knots).unwrap();
        assert_eq!(b.len(), p + 1);
        assert!(b.iter().all(|&v| v >= 0.0));
        let sum: f64 = b.iter().sum();
        assert!((sum - 1.0).abs() < 1e-14);
        let expected_end = 0.5_f64.powi(p as i32);
        assert!((b[0] - expected_end).abs() < 1e-15);
        assert!((b[p] - expected_end).abs() < 1e-15);
    }

    #[test]
    fn oversized_indices_return_errors() {
        let knots = [0., 0., 1., 1.];
        assert!(find_span(usize::MAX, 1, 0., &knots).is_err());
        assert!(basis_funs(usize::MAX, 0., 1, &knots).is_err());
        assert!(all_basis_funs(1, 0., usize::MAX, &knots).is_err());
        assert!(ders_basis_funs_into(1, 0., 1, usize::MAX, &knots, &mut []).is_err());
        assert!(ders_one_basis_fun(usize::MAX, &knots, 0, 0., 1).is_err());
    }

    #[test]
    fn test_basis_funs_validation_errors() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

        assert!(matches!(
            basis_funs(1, 0.5, 2, &knots),
            Err(BasisError::InvalidSpan {
                span: 1,
                degree: 2,
                knots_len: 6
            })
        ));
        assert!(matches!(
            basis_funs(4, 0.5, 2, &knots),
            Err(BasisError::InvalidSpan {
                span: 4,
                degree: 2,
                knots_len: 6
            })
        ));

        let mut ok3 = [0.0; 3];
        let mut short2 = [0.0; 2];
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut short2, &mut ok3, &mut [0.0; 3]),
            Err(BasisError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut ok3, &mut short2, &mut [0.0; 3]),
            Err(BasisError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            basis_funs_into(2, 0.5, 2, &knots, &mut ok3, &mut [0.0; 3], &mut short2),
            Err(BasisError::OutputBufferMismatch {
                expected: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn test_all_basis_funs_matches_basis_funs_per_degree() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let span = find_span(7, p, 2.5, &knots).unwrap();
        let tbl = all_basis_funs(span, 2.5, p, &knots).unwrap();
        let stride = p + 1;

        for j in 0..=p {
            let expected = basis_funs(span, 2.5, j, &knots).unwrap();
            let mut sum = 0.0;
            for r in 0..=j {
                let val = tbl[r * stride + j];
                assert!((val - expected[r]).abs() < 1e-15);
                assert!(val >= 0.0);
                sum += val;
            }
            assert!((sum - 1.0).abs() < 1e-14);
            for r in (j + 1)..=p {
                assert_eq!(tbl[r * stride + j], 0.0);
            }
        }

        let tbl0 = all_basis_funs(0, 0.25, 0, &[0.0, 0.5, 1.0]).unwrap();
        assert_eq!(tbl0, vec![1.0]);
    }

    #[test]
    fn test_ders_basis_funs_example_2_3_and_properties() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let span = find_span(7, 2, 2.5, &knots).unwrap();

        let ders = ders_basis_funs(span, 2.5, 2, 4, &knots).unwrap();
        let stride = 3;

        assert!((ders[0] - 0.125).abs() < 1e-14);
        assert!((ders[1] - 0.75).abs() < 1e-14);
        assert!((ders[2] - 0.125).abs() < 1e-14);

        assert!((ders[stride] - (-0.5)).abs() < 1e-14);
        assert!(ders[stride + 1].abs() < 1e-14);
        assert!((ders[stride + 2] - 0.5).abs() < 1e-14);

        assert!((ders[2 * stride] - 1.0).abs() < 1e-14);
        assert!((ders[2 * stride + 1] - (-2.0)).abs() < 1e-14);
        assert!((ders[2 * stride + 2] - 1.0).abs() < 1e-14);

        let ders_other = ders_basis_funs(span, 2.8, 2, 2, &knots).unwrap();
        for j in 0..3 {
            assert!((ders_other[2 * stride + j] - ders[2 * stride + j]).abs() < 1e-14);
        }

        for k in 3..=4 {
            for j in 0..3 {
                assert_eq!(ders[k * stride + j], 0.0);
            }
        }

        for k in 1..=2 {
            let s: f64 = ders[k * stride..(k + 1) * stride].iter().sum();
            assert!(s.abs() < 1e-14);
        }

        let d0 = ders_basis_funs(span, 2.5, 2, 0, &knots).unwrap();
        let bf = basis_funs(span, 2.5, 2, &knots).unwrap();
        assert_eq!(d0, bf);
    }

    #[cfg(feature = "exact-recovery")]
    #[test]
    fn single_column_recovers_local_cancellation() {
        for x in [2.0_f64.powi(-540), f64::from_bits(1 << 43)] {
            let h = 5. * x;
            // B4'''' = 120 (1 - 5u/h) / h^4 on this local support.
            for (left, right) in [(0, 0), (0, 6), (6, 0)] {
                let mut knots = vec![-1.; left];
                knots.extend([0., 0., h, h, h, h, h]);
                knots.extend(std::iter::repeat_n(1., right));
                for (u, expected) in [
                    (x.next_down(), f64::INFINITY),
                    (x, 0.),
                    (x.next_up(), f64::NEG_INFINITY),
                ] {
                    for order in [4, 7] {
                        let jet = ders_one_basis_fun(5, &knots, left, u, order).unwrap();
                        assert_eq!(jet[4], expected);
                        assert!(jet.iter().skip(6).all(|v| *v == 0.));
                    }
                }
                let end = ders_one_basis_fun(5, &knots, left, h, 4).unwrap();
                if left == 6 && right == 0 {
                    assert_eq!(end[0], 0.);
                    assert_eq!(end[1], -5. / h);
                } else {
                    assert_eq!(end, [0.; 5]);
                }
            }
        }
        let knots = [-1., 0., 1., 2., 3.];
        assert_eq!(ders_one_basis_fun(1, &knots, 2, 2., 1).unwrap(), [1., 1.]);
        assert_eq!(ders_basis_funs(2, 2., 1, 1, &knots).unwrap()[3], 1.);
    }

    #[test]
    fn test_one_basis_fun_and_ders_one_basis_fun_parity() {
        let knots = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0];
        let p = 2;
        let n = knots.len() - p - 2;

        for &u in &[0.0, 0.5, 2.5, 4.0, 4.5] {
            let span = find_span(n, p, u, &knots).unwrap();
            let bf = basis_funs(span, u, p, &knots).unwrap();
            let ders_all = ders_basis_funs(span, u, p, 3, &knots).unwrap();
            let stride = p + 1;

            for i in 0..=n {
                let v = one_basis_fun(p, &knots, i, u).unwrap();
                let dv = ders_one_basis_fun(p, &knots, i, u, 3).unwrap();
                if i + p >= span && i <= span {
                    let j = i + p - span;
                    assert!((v - bf[j]).abs() < 1e-14, "u={u}, i={i}");
                    for k in 0..=3 {
                        assert!(
                            (dv[k] - ders_all[k * stride + j]).abs() < 1e-14,
                            "u={u}, i={i}, k={k}"
                        );
                    }
                } else {
                    assert_eq!(v, 0.0);
                    assert_eq!(dv, vec![0.0; 4]);
                }
            }
        }

        let u_max = knots[knots.len() - 1];
        assert_eq!(one_basis_fun(p, &knots, n, u_max).unwrap(), 1.0);
        assert_eq!(
            ders_one_basis_fun(p, &knots, n, u_max, 2).unwrap(),
            vec![1.0, 2.0, 2.0]
        );

        let extra_end = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(find_span(3, 2, 1.0, &extra_end).unwrap(), 2);
        assert_eq!(find_span_unchecked(3, 2, 1.0, &extra_end), 2);

        let unclamped = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        assert!((one_basis_fun(2, &unclamped, 4, 5.0).unwrap() - 0.5).abs() < 1e-14);
        assert!((one_basis_fun(2, &unclamped, 3, 5.0).unwrap() - 0.5).abs() < 1e-14);
        assert_eq!(one_basis_fun(2, &unclamped, 2, 5.0).unwrap(), 0.0);
        assert_eq!(one_basis_fun(2, &unclamped, 4, 7.0).unwrap(), 0.0);

        assert!(matches!(
            one_basis_fun(p, &knots, n + 1, 2.5),
            Err(BasisError::InvalidBasisIndex { .. })
        ));
        assert!(matches!(
            ders_one_basis_fun(p, &knots, n + 1, 2.5, 2),
            Err(BasisError::InvalidBasisIndex { .. })
        ));
    }

    fn textbook_basis_funs(span: usize, u: f64, degree: usize, knots: &[f64]) -> Vec<f64> {
        let mut basis = vec![0.0; degree + 1];
        let mut left = vec![0.0; degree + 1];
        let mut right = vec![0.0; degree + 1];
        basis[0] = 1.0;
        for j in 1..=degree {
            left[j] = u - knots[span + 1 - j];
            right[j] = knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                let temp = if denom == 0.0 { 0.0 } else { basis[r] / denom };
                basis[r] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            basis[j] = saved;
        }
        basis
    }

    fn textbook_ders_basis_funs(
        span: usize,
        u: f64,
        degree: usize,
        order: usize,
        knots: &[f64],
    ) -> Vec<f64> {
        let stride = degree + 1;
        let du = order.min(degree);
        let mut ders = vec![0.0; (order + 1) * stride];
        let mut ndu = vec![0.0; stride * stride];
        let mut a = vec![0.0; 2 * stride];
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        ndu[0] = 1.0;
        for j in 1..=degree {
            left[j] = u - knots[span + 1 - j];
            right[j] = knots[span + j] - u;
            let mut saved = 0.0;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                ndu[j * stride + r] = denom;
                let temp = if denom == 0.0 {
                    0.0
                } else {
                    ndu[r * stride + (j - 1)] / denom
                };
                ndu[r * stride + j] = saved + right[r + 1] * temp;
                saved = left[j - r] * temp;
            }
            ndu[j * stride + j] = saved;
        }
        for j in 0..=degree {
            ders[j] = ndu[j * stride + degree];
        }
        for r in 0..=degree {
            let mut s1 = 0usize;
            let mut s2 = 1usize;
            a[0] = 1.0;
            for k in 1..=du {
                let mut d = 0.0;
                let rk = r as isize - k as isize;
                let pk = degree as isize - k as isize;
                if r >= k {
                    let rk_u = rk as usize;
                    let pk_u = pk as usize;
                    let denom = ndu[(pk_u + 1) * stride + rk_u];
                    let val = if denom == 0.0 {
                        0.0
                    } else {
                        a[s1 * stride] / denom
                    };
                    a[s2 * stride] = val;
                    d = val * ndu[rk_u * stride + pk_u];
                }
                let j1 = if rk >= -1 { 1usize } else { (-rk) as usize };
                let j2 = if (r as isize - 1) <= pk {
                    k - 1
                } else {
                    degree - r
                };
                for j in j1..=j2 {
                    let idx = (rk + j as isize) as usize;
                    let pk_u = pk as usize;
                    let denom = ndu[(pk_u + 1) * stride + idx];
                    let val = if denom == 0.0 {
                        0.0
                    } else {
                        (a[s1 * stride + j] - a[s1 * stride + j - 1]) / denom
                    };
                    a[s2 * stride + j] = val;
                    d += val * ndu[idx * stride + pk_u];
                }
                if r <= pk as usize {
                    let pk_u = pk as usize;
                    let denom = ndu[(pk_u + 1) * stride + r];
                    let val = if denom == 0.0 {
                        0.0
                    } else {
                        -a[s1 * stride + k - 1] / denom
                    };
                    a[s2 * stride + k] = val;
                    d += val * ndu[r * stride + pk_u];
                }
                ders[k * stride + r] = d;
                std::mem::swap(&mut s1, &mut s2);
            }
        }
        let mut r_fac = degree as f64;
        for k in 1..=du {
            for val in &mut ders[k * stride..(k + 1) * stride] {
                *val *= r_fac;
            }
            r_fac *= (degree - k) as f64;
        }
        ders
    }

    #[test]
    fn test_reciprocal_hoisting_matches_textbook_across_degrees_and_multiplicities() {
        for p in 1..=20 {
            let mut knots = vec![0.0; p + 1];
            knots.push(0.2);
            knots.push(0.45);
            knots.push(0.45);
            knots.extend(std::iter::repeat_n(0.7, p.min(3)));
            knots.push(0.9);
            knots.extend(std::iter::repeat_n(1.0, p + 1));

            let n = knots.len() - p - 2;
            let order = (p + 1).min(4);
            let mut scratch = DersBasisScratch::new(p);
            let mut cached_span = usize::MAX;
            let mut recip = vec![0.0; span_recip_len(p)];
            let mut left = vec![0.0; p + 1];
            let mut right = vec![0.0; p + 1];
            let mut basis_c = vec![0.0; p + 1];
            let mut ders_c = vec![0.0; (order + 1) * (p + 1)];

            for step in 0..=40 {
                let u = step as f64 / 40.0;
                let span = find_span(n, p, u, &knots).unwrap();

                let ref_b = textbook_basis_funs(span, u, p, &knots);
                let got_b = basis_funs(span, u, p, &knots).unwrap();
                basis_funs_cached(
                    span,
                    u,
                    p,
                    &knots,
                    &mut basis_c,
                    &mut left,
                    &mut right,
                    &mut recip,
                    &mut cached_span,
                );
                for j in 0..=p {
                    assert_eq!(got_b[j].to_bits(), basis_c[j].to_bits());
                    assert!(
                        (got_b[j] - ref_b[j]).abs() <= 1e-13,
                        "p={p} u={u} j={j}: {} vs {}",
                        got_b[j],
                        ref_b[j]
                    );
                }

                let ref_d = textbook_ders_basis_funs(span, u, p, order, &knots);
                let got_d = ders_basis_funs(span, u, p, order, &knots).unwrap();
                scratch::ders_basis_funs_with_scratch(
                    span,
                    u,
                    p,
                    order,
                    &knots,
                    &mut ders_c,
                    &mut scratch,
                )
                .unwrap();
                let stride = p + 1;
                for k in 0..=order {
                    let row_ref = &ref_d[k * stride..(k + 1) * stride];
                    let row_got = &got_d[k * stride..(k + 1) * stride];
                    let row_c = &ders_c[k * stride..(k + 1) * stride];
                    let row_scale = row_ref.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
                    for j in 0..stride {
                        assert_eq!(row_got[j].to_bits(), row_c[j].to_bits());
                        assert!(
                            (row_got[j] - row_ref[j]).abs() <= 1e-11 * row_scale,
                            "p={p} u={u} k={k} j={j} scale={row_scale}: {} vs {}",
                            row_got[j],
                            row_ref[j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_offset_domain_sterbenz_accuracy() {
        let base = 1_000_000.0_f64;
        let knots = [
            base,
            base,
            base,
            base,
            base + 0.13,
            base + 0.37,
            base + 0.71,
            base + 1.0,
            base + 1.0,
            base + 1.0,
            base + 1.0,
        ];
        let p = 3;
        let n = knots.len() - p - 2;
        for step in 0..=20 {
            let u = base + step as f64 / 20.0;
            let span = find_span(n, p, u, &knots).unwrap();
            let d = ders_basis_funs(span, u, p, 3, &knots).unwrap();
            let stride = p + 1;
            let sum0: f64 = d[..stride].iter().sum();
            assert!((sum0 - 1.0).abs() < 1e-13, "sum0={sum0}");
            for k in 1..=3 {
                let sumk: f64 = d[k * stride..(k + 1) * stride].iter().sum();
                assert!(sumk.abs() < 1e-9, "k={k} sumk={sumk}");
            }
        }
    }

    #[test]
    fn test_basis_matrix_csr_values_derivatives_and_errors() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let params: Vec<f64> = (0..=10).map(|i| i as f64 / 10.0).collect();

        let csr0 = basis_matrix_csr(&knots, p, &params, 0).unwrap();
        assert_eq!(csr0.nrows, params.len());
        assert_eq!(csr0.ncols, 6);
        assert_eq!(csr0.indptr.len(), params.len() + 1);
        for (row, &u) in params.iter().enumerate() {
            let start = csr0.indptr[row];
            let end = csr0.indptr[row + 1];
            assert_eq!(end - start, p + 1);
            let sum: f64 = csr0.data[start..end].iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "u={u} sum={sum}");
            for w in csr0.indices[start..end].windows(2) {
                assert!(w[0] < w[1]);
            }
        }

        let csr2 = basis_matrix_csr(&knots, p, &params, 2).unwrap();
        for row in 0..params.len() {
            let start = csr2.indptr[row];
            let end = csr2.indptr[row + 1];
            let sum: f64 = csr2.data[start..end].iter().sum();
            assert!(sum.abs() < 1e-12);
        }

        let csr_zero = basis_matrix_csr(&knots, p, &params, 4).unwrap();
        assert!(csr_zero.data.is_empty());
        assert!(csr_zero.indices.is_empty());
        assert_eq!(csr_zero.indptr, vec![0; params.len() + 1]);

        assert!(matches!(
            basis_matrix_csr(&knots, p, &[1.2], 0),
            Err(BasisError::ParameterOutOfDomain { .. })
        ));
    }

    #[test]
    fn test_rescaled_scratch_cache_invalidation_and_extreme_spans() {
        let knots_normal = [0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 7.0, 7.0, 7.0, 7.0];
        let p = 3;
        let stride = p + 1;
        let mut scratch = DersBasisScratch::new(p);
        let mut d_a = [0.0; 12];
        let mut d_b = [0.0; 12];
        let mut d_fresh = [0.0; 12];

        let s_norm = scratch::ders_basis_funs_rescaled_with_scratch(
            p,
            0.4,
            p,
            2,
            &knots_normal,
            &mut d_a,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(s_norm, 1.0);

        let h1 = 1e-160_f64;
        let knots_tiny_a = [
            0.0,
            0.0,
            0.0,
            0.0,
            h1,
            3.0 * h1,
            6.0 * h1,
            6.0 * h1,
            6.0 * h1,
            6.0 * h1,
        ];
        let s1 = scratch::ders_basis_funs_rescaled_with_scratch(
            p + 1,
            2.0 * h1,
            p,
            2,
            &knots_tiny_a,
            &mut d_b,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(s1, 2.0 * h1);

        let mut fresh = DersBasisScratch::new(p);
        let s1_fresh = scratch::ders_basis_funs_rescaled_with_scratch(
            p + 1,
            2.0 * h1,
            p,
            2,
            &knots_tiny_a,
            &mut d_fresh,
            &mut fresh,
        )
        .unwrap();
        assert_eq!(s1.to_bits(), s1_fresh.to_bits());
        for i in 0..d_b.len() {
            assert_eq!(d_b[i].to_bits(), d_fresh[i].to_bits());
        }

        let h2 = 1e-170_f64;
        let knots_tiny_b = [
            0.0,
            0.0,
            0.0,
            0.0,
            4.0 * h2,
            5.0 * h2,
            9.0 * h2,
            9.0 * h2,
            9.0 * h2,
            9.0 * h2,
        ];
        let s2 = scratch::ders_basis_funs_rescaled_with_scratch(
            p + 1,
            4.5 * h2,
            p,
            2,
            &knots_tiny_b,
            &mut d_b,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(s2, knots_tiny_b[p + 2] - knots_tiny_b[p + 1]);
        let mut fresh2 = DersBasisScratch::new(p);
        scratch::ders_basis_funs_rescaled_with_scratch(
            p + 1,
            4.5 * h2,
            p,
            2,
            &knots_tiny_b,
            &mut d_fresh,
            &mut fresh2,
        )
        .unwrap();
        for i in 0..d_b.len() {
            assert_eq!(d_b[i].to_bits(), d_fresh[i].to_bits());
        }

        scratch::ders_basis_funs_rescaled_with_scratch(
            p,
            0.4,
            p,
            2,
            &knots_normal,
            &mut d_b,
            &mut scratch,
        )
        .unwrap();
        for i in 0..d_b.len() {
            assert_eq!(d_b[i].to_bits(), d_a[i].to_bits());
        }

        let h_sub = 1e-310_f64;
        let knots_sub = [0.0, 0.0, h_sub, h_sub];
        let mut d_sub = [0.0; 4];
        let s_sub = scratch::ders_basis_funs_rescaled_with_scratch(
            1,
            0.5 * h_sub,
            1,
            1,
            &knots_sub,
            &mut d_sub,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(s_sub, h_sub);
        assert!((d_sub[0] - 0.5).abs() < 1e-13);
        assert!((d_sub[1] - 0.5).abs() < 1e-13);
        assert_eq!(&d_sub[2..], &[-1.0, 1.0]);

        let knots_neighbor = [0.0, 0.0, 0.0, 0.0, h1, 1e200, 1e200, 1e200, 1e200];
        let mut d_nb = [0.0; 12];
        let s_nb = scratch::ders_basis_funs_rescaled_with_scratch(
            p,
            0.5 * h1,
            p,
            2,
            &knots_neighbor,
            &mut d_nb,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(s_nb, h1);
        assert!(d_nb.iter().all(|v| v.is_finite()));
        assert!((d_nb[..stride].iter().sum::<f64>() - 1.0).abs() < 1e-13);

        let knots_inf = [-1.5e308, -1.5e308, 1.5e308, 1.5e308];
        let mut d_inf = [0.0; 4];
        let s_inf = scratch::ders_basis_funs_rescaled_with_scratch(
            1,
            0.0,
            1,
            1,
            &knots_inf,
            &mut d_inf,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(s_inf, 1.5e308);
        assert!((d_inf[0] - 0.5).abs() < 1e-14);
        assert!((d_inf[1] - 0.5).abs() < 1e-14);
        assert!((div_pow_k(d_inf[2], s_inf, 1) - (-0.5 / 1.5e308)).abs() < 1e-320);
        assert!((div_pow_k(d_inf[3], s_inf, 1) - (0.5 / 1.5e308)).abs() < 1e-320);
    }

    #[test]
    fn test_hodograph_matrix_csr_exact_properties_and_extremes() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.2, 0.45, 0.45, 0.8, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let ncols = knots.len() - p - 1;

        let d0 = hodograph_matrix_csr(&knots, p, 0).unwrap();
        assert_eq!(d0.nrows, ncols);
        assert_eq!(d0.ncols, ncols);
        assert_eq!(d0.data, vec![1.0; ncols]);
        assert_eq!(d0.indices, (0..ncols).collect::<Vec<_>>());
        assert_eq!(d0.indptr, (0..=ncols).collect::<Vec<_>>());

        let ctrl: Vec<f64> = (0..ncols)
            .map(|i| (i as f64 * 0.7).sin() + 0.3 * (i as f64))
            .collect();

        for order in 1..=p {
            let dk = hodograph_matrix_csr(&knots, p, order).unwrap();
            assert_eq!(dk.nrows, ncols - order);
            assert_eq!(dk.ncols, ncols);
            assert_eq!(dk.indptr.len(), dk.nrows + 1);
            assert_eq!(dk.data.len(), dk.nrows * (order + 1));

            let mut pk = vec![0.0; dk.nrows];
            for (row, pk_row) in pk.iter_mut().enumerate() {
                let s = dk.indptr[row];
                let e = dk.indptr[row + 1];
                assert_eq!(e - s, order + 1);
                let mut rsum = 0.0;
                for idx in s..e {
                    let col = dk.indices[idx];
                    let val = dk.data[idx];
                    assert!(val.is_finite());
                    rsum += val;
                    *pk_row += val * ctrl[col];
                }
                assert!(rsum.abs() < 1e-11, "order={order} row={row} rsum={rsum}");
            }

            let dk_knots = &knots[order..knots.len() - order];
            let deg_k = p - order;
            let n_k = dk.nrows - 1;
            let mut left = vec![0.0; deg_k + 1];
            let mut right = vec![0.0; deg_k + 1];
            let mut basis_k = vec![0.0; deg_k + 1];

            for &u in &[0.05, 0.25, 0.6, 0.92] {
                let span = find_span(ncols - 1, p, u, &knots).unwrap();
                let ders = ders_basis_funs(span, u, p, order, &knots).unwrap();
                let mut ref_val = 0.0;
                for j in 0..=p {
                    ref_val += ders[order * (p + 1) + j] * ctrl[span - p + j];
                }

                let span_k = find_span(n_k, deg_k, u, dk_knots).unwrap();
                basis_funs_into(
                    span_k,
                    u,
                    deg_k,
                    dk_knots,
                    &mut basis_k,
                    &mut left,
                    &mut right,
                )
                .unwrap();
                let mut got_val = 0.0;
                for j in 0..=deg_k {
                    got_val += basis_k[j] * pk[span_k - deg_k + j];
                }
                let scale = ref_val.abs().max(1.0);
                assert!(
                    (got_val - ref_val).abs() <= 1e-12 * scale,
                    "order={order} u={u}: got={got_val} ref={ref_val}"
                );
            }
        }

        let c_minus_1 = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0];
        let d_jump = hodograph_matrix_csr(&c_minus_1, 2, 2).unwrap();
        assert!(d_jump.data.iter().all(|v| v.is_finite()));

        let base = 1e9_f64;
        let offset_knots = [
            base,
            base,
            base,
            base + 0.5,
            base + 1.0,
            base + 1.0,
            base + 1.0,
        ];
        let d_off = hodograph_matrix_csr(&offset_knots, 2, 2).unwrap();
        let d_unit = hodograph_matrix_csr(&[0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], 2, 2).unwrap();
        for (a, b) in d_off.data.iter().zip(d_unit.data.iter()) {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0));
        }

        let huge = [-1e308, -1e308, -1e308, 1e308, 1e308, 1e308];
        let d_huge = hodograph_matrix_csr(&huge, 2, 1).unwrap();
        assert!(d_huge.data.iter().all(|v| v.is_finite()));
        assert!((d_huge.data[0] - (-1e-308)).abs() <= 1e-320);

        let tiny = [0.0, 0.0, 0.0, 1e-200, 1e-200, 1e-200];
        assert!(matches!(
            hodograph_matrix_csr(&tiny, 2, 2),
            Err(BasisError::NonFiniteValue { .. })
        ));

        assert!(matches!(
            hodograph_matrix_csr(&knots, p, p + 1),
            Err(BasisError::InvalidDerivativeOrder { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 1.0], 2, 1),
            Err(BasisError::InvalidKnotVectorLength { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 0.5, 0.2, 1.0, 1.0], 1, 1),
            Err(BasisError::NonMonotonicKnotVector { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 0.0, 0.0], 1, 1),
            Err(BasisError::DegenerateDomain { .. })
        ));
        assert!(matches!(
            hodograph_matrix_csr(&[0.0, 0.0, 1.0, 1.0], usize::MAX, 0),
            Err(BasisError::InvalidRange { .. })
        ));

        let dead_ext = [-1e-308, -1e-308, 0.0, 0.0, 1.0, 1.0, 1.0];
        let d_dead = hodograph_matrix_csr(&dead_ext, 2, 2).unwrap();
        assert_eq!(d_dead.data, vec![0.0, 0.0, 0.0, 2.0, -4.0, 2.0]);

        let kv28 = [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.304_381_669_776_594_3e-54,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
            1.288_854_001_876_522_5e115,
        ];
        let d28 = hodograph_matrix_csr(&kv28, 5, 5).unwrap();
        assert!((d28.data[4] - (-3.294_281_434_522_648e-236)).abs() <= 1e-249);

        let kv163 = [
            -1e150, -1e150, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 1e-305, 1e-305, 1e-305,
            1e-305, 1e-305,
        ];
        let d163 = hodograph_matrix_csr(&kv163, 5, 5).unwrap();
        assert!(d163.data.iter().all(|v| v.is_finite()));
    }

    #[cfg(not(feature = "exact-recovery"))]
    #[test]
    fn uncertified_cubic_errors_leave_workspace_reusable() {
        let x = 2.0_f64.powi(-540);
        let h = 3. * x;
        let knots = [0., 0., 0., 0., h, h, h, h];
        let mut workspace = BasisWorkspace::new(&knots, 3).unwrap();
        let mut out = [0.; 12];
        let error = BasisError::InvalidRange {
            reason: "exact-recovery required",
        };
        for u in [x.next_down(), x, x.next_up()] {
            assert_eq!(ders_basis_funs(3, u, 3, 2, &knots).unwrap_err(), error);
            assert_eq!(
                ders_basis_funs_into(3, u, 3, 2, &knots, &mut out).unwrap_err(),
                error
            );
            assert_eq!(basis_matrix_csr(&knots, 3, &[0., u], 2).unwrap_err(), error);
            assert_eq!(
                workspace.ders_basis_funs_into(u, 2, &mut out).unwrap_err(),
                error
            );
            assert_eq!(workspace.ders_basis_funs_into(0., 2, &mut out), Ok(3));
            assert_eq!(
                &out[8..],
                &[f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, 0.]
            );
            assert_eq!(workspace.ders_basis_funs_into(u, 1, &mut out[..8]), Ok(3));
            assert_eq!(out[..8], ders_basis_funs(3, u, 3, 1, &knots).unwrap());
        }
    }

    #[cfg(not(feature = "exact-recovery"))]
    #[test]
    fn recovery_errors_cross_all_stack_and_heap_branches() {
        let x = 2.0_f64.powi(-540);
        for p in [3, 5, 8, 17] {
            let mut knots = vec![0.; 2 * (p + 1)];
            knots[p + 1..].fill(p as f64 * x);
            let mut out = vec![0.; p * (p + 1)];
            assert_eq!(
                ders_basis_funs_into(p, x, p, p - 1, &knots, &mut out),
                Err(EXACT_REQUIRED),
                "degree {p}"
            );
        }
    }

    #[cfg(not(feature = "exact-recovery"))]
    #[test]
    fn uncertified_single_column_requires_exact_recovery() {
        let x = 2.0_f64.powi(-540);
        let h = 5. * x;
        let knots = [0., 0., h, h, h, h, h];
        for u in [x.next_down(), x, x.next_up()] {
            assert_eq!(
                ders_one_basis_fun(5, &knots, 0, u, 4),
                Err(BasisError::InvalidRange {
                    reason: "exact-recovery required"
                })
            );
        }
        assert_eq!(
            ders_one_basis_fun(5, &knots, 0, 2.5 * x, 4).unwrap()[4],
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn quintic_third_derivative_cancels_inside_fourth_order_jet() {
        let x = 2.0_f64.powi(-540);
        let h = 5. * x;
        let jet = ders_one_basis_fun(5, &[0., 0., h, h, h, h, h], 0, 2. * x, 4);
        #[cfg(feature = "exact-recovery")]
        assert_eq!(jet.unwrap()[3..], [0., f64::NEG_INFINITY]);
        #[cfg(not(feature = "exact-recovery"))]
        assert_eq!(jet, Err(EXACT_REQUIRED));
    }

    #[cfg(feature = "exact-recovery")]
    #[test]
    fn cubic_workspace_and_infallible_bridge_recover_after_bad_buffer() {
        let x = 2.0_f64.powi(-540);
        let h = 3. * x;
        let knots = [0., 0., 0., 0., h, h, h, h];
        let mut workspace = BasisWorkspace::new(&knots, 3).unwrap();
        let mut scratch = DersBasisScratch::new(3);
        let mut out = [0.; 12];
        assert_eq!(
            workspace.ders_basis_funs_into(x, 2, &mut out[..11]),
            Err(BasisError::OutputBufferMismatch {
                expected: 12,
                actual: 11
            })
        );
        assert_eq!(workspace.ders_basis_funs_into(x, 2, &mut out), Ok(3));
        assert_eq!(
            out[8..],
            [f64::INFINITY, f64::NEG_INFINITY, 0., f64::INFINITY]
        );
        let mut bridge = [0.; 12];
        ders_basis_funs_with_scratch(3, x, 3, 2, &knots, &mut bridge, &mut scratch);
        assert_eq!(bridge, out);
        let scale: f64 =
            ders_basis_funs_rescaled_with_scratch(3, x, 3, 2, &knots, &mut bridge, &mut scratch);
        assert_eq!(scale, h);
    }

    #[test]
    fn rectangular_sparse_layout_preserves_explicit_zeros() {
        let mut csr = basis_matrix_csr(&[0., 0., 1., 2., 2.], 1, &[1.25, 0.], 0).unwrap();
        assert_eq!((csr.nrows, csr.ncols), (2, 3));
        let (values, columns, offsets) = csr.as_csr_slices();
        assert_eq!(values, [0.75, 0.25, 1., 0.]);
        assert_eq!(columns, [1, 2, 0, 1]);
        assert_eq!(offsets, [0, 2, 4]);
        let mut data = [f64::NAN; 4];
        let mut rows = [usize::MAX; 4];
        let mut ptr = [usize::MAX; 4];
        let mut cursor = [usize::MAX; 3];
        csr.write_csc_into(&mut data, &mut rows, &mut ptr, &mut cursor)
            .unwrap();
        assert_eq!(data, [1., 0.75, 0., 0.25]);
        assert_eq!(rows, [1, 0, 1, 0]);
        assert_eq!(ptr, [0, 1, 3, 4]);
        assert_eq!(
            csr.write_csc_into(&mut data, &mut rows, &mut ptr[..3], &mut cursor),
            Err(BasisError::OutputBufferMismatch {
                expected: 4,
                actual: 3
            })
        );
        csr.indices[0] = 3;
        assert_eq!(
            csr.write_csc_into(&mut data, &mut rows, &mut ptr, &mut cursor),
            Err(BasisError::InvalidRange {
                reason: "CSR column index out of bounds"
            })
        );
    }

    #[cfg(feature = "diff")]
    #[test]
    fn linear_knot_tangent_matches_derivative_of_u_over_width() {
        let mut values = [0.; 6];
        let mut tangent = [0.; 6];
        ders_basis_funs_knot_tangent(
            1,
            0.5,
            0.,
            1,
            2,
            &[0., 0., 2., 3.],
            2,
            &mut values,
            &mut tangent,
        );
        assert_eq!(values, [0.75, 0.25, -0.5, 0.5, 0., 0.]);
        assert_eq!(tangent, [0.125, -0.125, 0.25, -0.25, 0., 0.]);
    }
}
