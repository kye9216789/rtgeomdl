#![allow(clippy::excessive_precision)]

use crate::error::NurbsError;

const GL_1: &[(f64, f64)] = &[(0.0, 2.0)];
const GL_2: &[(f64, f64)] = &[(5.77350269189625842e-01, 1.0)];
const GL_3: &[(f64, f64)] = &[
    (0.0, 8.88888888888888840e-01),
    (7.74596669241483404e-01, 5.55555555555555580e-01),
];
const GL_4: &[(f64, f64)] = &[
    (3.39981043584856257e-01, 6.52145154862546428e-01),
    (8.61136311594052573e-01, 3.47854845137453572e-01),
];
const GL_5: &[(f64, f64)] = &[
    (0.0, 5.68888888888888889e-01),
    (5.38469310105683108e-01, 4.78628670499366468e-01),
    (9.06179845938663964e-01, 2.36926885056189088e-01),
];
const GL_6: &[(f64, f64)] = &[
    (2.38619186083196932e-01, 4.67913934572691426e-01),
    (6.61209386466264482e-01, 3.60761573048139217e-01),
    (9.32469514203152050e-01, 1.71324492379169468e-01),
];
const GL_7: &[(f64, f64)] = &[
    (0.0, 4.17959183673469388e-01),
    (4.05845151377397184e-01, 3.81830050505118945e-01),
    (7.41531185599394460e-01, 2.79705391489276668e-01),
    (9.49107912342758597e-01, 1.29484966168869693e-01),
];
const GL_8: &[(f64, f64)] = &[
    (1.83434642495649780e-01, 3.62683783378361983e-01),
    (5.25532409916328991e-01, 3.13706645877887287e-01),
    (7.96666477413626728e-01, 2.22381034453374471e-01),
    (9.60289856497536176e-01, 1.01228536290376259e-01),
];
const GL_9: &[(f64, f64)] = &[
    (0.0, 3.30239355001259763e-01),
    (3.24253423403808916e-01, 3.12347077040002840e-01),
    (6.13371432700590358e-01, 2.60610696402935462e-01),
    (8.36031107326635770e-01, 1.80648160694857404e-01),
    (9.68160239507626086e-01, 8.12743883615744120e-02),
];
const GL_10: &[(f64, f64)] = &[
    (1.48874338981631188e-01, 2.95524224714752870e-01),
    (4.33395394129247213e-01, 2.69266719309996355e-01),
    (6.79409568299024436e-01, 2.19086362515982044e-01),
    (8.65063366688984425e-01, 1.49451349150580593e-01),
    (9.73906528517171743e-01, 6.66713443086881376e-02),
];
const GL_11: &[(f64, f64)] = &[
    (0.0, 2.72925086777900505e-01),
    (2.69543155952345015e-01, 2.62804544510246596e-01),
    (5.19096129206811807e-01, 2.33193764591990454e-01),
    (7.30152005574049356e-01, 1.86290210927734012e-01),
    (8.87062599768095317e-01, 1.25580369464904390e-01),
    (9.78228658146056973e-01, 5.56685671161743292e-02),
];
const GL_12: &[(f64, f64)] = &[
    (1.25233408511468941e-01, 2.49147045813402718e-01),
    (3.67831498998180129e-01, 2.33492536538354722e-01),
    (5.87317954286617483e-01, 2.03167426723065953e-01),
    (7.69902674194304693e-01, 1.60078328543346277e-01),
    (9.04117256370474798e-01, 1.06939325995318857e-01),
    (9.81560634246719355e-01, 4.71753363865114947e-02),
];
const GL_13: &[(f64, f64)] = &[
    (0.0, 2.32551553230873675e-01),
    (2.30458315955134857e-01, 2.26283180262897010e-01),
    (4.48492751036446868e-01, 2.07816047536888232e-01),
    (6.42349339440340339e-01, 1.78145980761945544e-01),
    (8.01578090733309878e-01, 1.38873510219787222e-01),
    (9.17598399222977923e-01, 9.21214998377287431e-02),
    (9.84183054718588135e-01, 4.04840047653162519e-02),
];
const GL_14: &[(f64, f64)] = &[
    (1.08054948707343640e-01, 2.15263853463158017e-01),
    (3.19112368927889745e-01, 2.05198463721295965e-01),
    (5.15248636358154100e-01, 1.85538397477938044e-01),
    (6.87292904811685479e-01, 1.57203167158193796e-01),
    (8.27201315069765020e-01, 1.21518570687903130e-01),
    (9.28434883663573629e-01, 8.01580871597598194e-02),
    (9.86283808696812314e-01, 3.51194603317510137e-02),
];
const GL_15: &[(f64, f64)] = &[
    (0.0, 2.02578241925561203e-01),
    (2.01194093997434542e-01, 1.98431485327111468e-01),
    (3.94151347077563330e-01, 1.86161000015562239e-01),
    (5.70972172608538830e-01, 1.66269205816993837e-01),
    (7.24417731360170070e-01, 1.39570677926154241e-01),
    (8.48206583410427206e-01, 1.07159220467171690e-01),
    (9.37273392400705951e-01, 7.03660474881077636e-02),
    (9.87992518020485377e-01, 3.07532419961181157e-02),
];
const GL_16: &[(f64, f64)] = &[
    (9.50125098376374544e-02, 1.89450610455068585e-01),
    (2.81603550779258971e-01, 1.82603415044923723e-01),
    (4.58016777657227370e-01, 1.69156519395002813e-01),
    (6.17876244402643771e-01, 1.49595988816576903e-01),
    (7.55404408355002999e-01, 1.24628971255533946e-01),
    (8.65631202387831866e-01, 9.51585116824924943e-02),
    (9.44575023073232600e-01, 6.22535239386475744e-02),
    (9.89400934991649939e-01, 2.71524594117538778e-02),
];

const GK15_X: [f64; 8] = [
    9.914553711208126392e-01,
    9.491079123427585245e-01,
    8.648644233597690728e-01,
    7.415311855993944399e-01,
    5.860872354676911303e-01,
    4.058451513773971669e-01,
    2.077849550078984676e-01,
    0.0,
];

const GK15_WK: [f64; 8] = [
    2.293532201052922496e-02,
    6.309209262997855329e-02,
    1.047900103222501839e-01,
    1.406532597155259187e-01,
    1.690047266392679028e-01,
    1.903505780647854099e-01,
    2.044329400752988924e-01,
    2.094821410847278280e-01,
];

const GK15_WG: [f64; 4] = [
    1.294849661688696933e-01,
    2.797053914892766679e-01,
    3.818300505051189450e-01,
    4.179591836734693878e-01,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadResult {
    pub value: f64,

    pub error_estimate: f64,

    pub evaluations: usize,

    pub converged: bool,
}

pub fn gauss_legendre_half_rule(order: usize) -> Result<&'static [(f64, f64)], NurbsError> {
    match order {
        1 => Ok(GL_1),
        2 => Ok(GL_2),
        3 => Ok(GL_3),
        4 => Ok(GL_4),
        5 => Ok(GL_5),
        6 => Ok(GL_6),
        7 => Ok(GL_7),
        8 => Ok(GL_8),
        9 => Ok(GL_9),
        10 => Ok(GL_10),
        11 => Ok(GL_11),
        12 => Ok(GL_12),
        13 => Ok(GL_13),
        14 => Ok(GL_14),
        15 => Ok(GL_15),
        16 => Ok(GL_16),
        _ => Err(NurbsError::InvalidQuadrature {
            reason: "Gauss-Legendre order must be in 1..=16",
        }),
    }
}

#[inline]
fn interval_mid_half(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let mid = if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    };
    let diff = b - a;
    let half = if diff.is_finite() {
        0.5 * diff
    } else {
        0.5 * b - 0.5 * a
    };
    (mid, half)
}

#[cfg(test)]
pub fn gauss_legendre<F>(mut f: F, a: f64, b: f64, order: usize) -> Result<f64, NurbsError>
where
    F: FnMut(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() {
        return Err(NurbsError::InvalidQuadrature {
            reason: "integration bounds must be finite",
        });
    }
    let table = gauss_legendre_half_rule(order)?;

    if a == b {
        return Ok(0.0);
    }

    let (mid, half) = interval_mid_half(a, b);
    let mut sum = 0.0;

    for &(x, w) in table {
        if x == 0.0 {
            sum += w * f(mid);
        } else {
            let dx = half * x;
            sum += w * (f(mid - dx) + f(mid + dx));
        }
    }

    Ok(half * sum)
}

#[inline]
fn kronrod_nodes(a: f64, b: f64, mid: f64, half: f64, nodes: &mut [f64; 15]) {
    nodes[0] = mid;
    if half.abs() < f64::MIN_POSITIVE {
        // Use the full width so offsets round only once, even if
        // the half width lies between successive subnormal floats.
        let width = b - a;
        for (j, &x) in GK15_X[..7].iter().enumerate() {
            let offset = width * (0.5 * (1.0 - x));
            nodes[1 + 2 * j] = a + offset;
            nodes[2 + 2 * j] = b - offset;
        }
    } else {
        for (j, &x) in GK15_X[..7].iter().enumerate() {
            let dx = half * x;
            nodes[1 + 2 * j] = mid - dx;
            nodes[2 + 2 * j] = mid + dx;
        }
    }
}

#[inline]
fn integrate_kronrod_samples(vals: &[f64; 15], a: f64, b: f64, half: f64) -> (f64, f64, f64) {
    let (k, g, abs) = sum_kronrod_samples(vals);
    if abs.is_finite() && half.abs() >= f64::MIN_POSITIVE {
        return (half * k, half * g, half.abs() * abs);
    }

    integrate_kronrod_rescaled(vals, a, b, half)
}

#[cold]
fn integrate_kronrod_rescaled(vals: &[f64; 15], a: f64, b: f64, half: f64) -> (f64, f64, f64) {
    let mut scale: f64 = 0.0;
    for &value in vals {
        if !value.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        scale = scale.max(value.abs());
    }
    if scale == 0.0 {
        return (0.0, 0.0, 0.0);
    }

    // Reduce bounded sample values before applying the physical scale.
    // This keeps both unweighted pairs and weighted sums in range.
    let (k, g, abs) = sum_kronrod_samples(&vals.map(|value| value / scale));
    if half.abs() < f64::MIN_POSITIVE {
        let width = b - a;
        let full_factor = width * scale;
        if full_factor.is_normal() {
            return (
                0.5 * k * full_factor,
                0.5 * g * full_factor,
                0.5 * abs * full_factor.abs(),
            );
        }
        return (
            (0.5 * k * scale) * width,
            (0.5 * g * scale) * width,
            (0.5 * abs * scale) * width.abs(),
        );
    }

    let factor = half * scale;
    if factor.is_normal() {
        (k * factor, g * factor, abs * factor.abs())
    } else {
        (
            (k * half) * scale,
            (g * half) * scale,
            (abs * half.abs()) * scale,
        )
    }
}

fn sum_kronrod_samples(vals: &[f64; 15]) -> (f64, f64, f64) {
    let center = vals[0];
    let mut res_k = GK15_WK[7] * center;
    let mut res_g = GK15_WG[3] * center;
    let mut res_abs = GK15_WK[7] * center.abs();
    for j in 0..7 {
        let fl = vals[1 + 2 * j];
        let fr = vals[2 + 2 * j];
        let f_sum = fl + fr;
        res_k += GK15_WK[j] * f_sum;
        res_abs += GK15_WK[j] * (fl.abs() + fr.abs());
        if j % 2 == 1 {
            res_g += GK15_WG[j / 2] * f_sum;
        }
    }
    (res_k, res_g, res_abs)
}

#[cfg(test)]
#[inline]
fn gauss_kronrod_15_pair<F>(f: F, a: f64, b: f64) -> (f64, f64)
where
    F: FnMut(f64) -> f64,
{
    let (mid, half) = interval_mid_half(a, b);
    let mut nodes = [0.0; 15];
    kronrod_nodes(a, b, mid, half, &mut nodes);
    let (k15, g7, _) = integrate_kronrod_samples(&nodes.map(f), a, b, half);
    (k15, g7)
}

#[inline]
fn quad_noise_floor(lo: f64, hi: f64, total_half: f64, res_abs: f64, stalled: bool) -> f64 {
    let base = 64.0 * f64::EPSILON * res_abs;
    if !stalled || total_half == 0.0 {
        return base;
    }
    let scale = lo.abs().max(hi.abs());
    let domain_ratio = (scale / (2.0 * total_half)).max(1.0);
    if domain_ratio.is_finite() {
        base * domain_ratio
    } else {
        base
    }
}

#[inline]
fn interval_at_ulp_limit(lo: f64, hi: f64, mid: f64, local_half: f64) -> bool {
    if mid == lo || mid == hi {
        return true;
    }
    let scale = mid.abs().max(lo.abs()).max(hi.abs());
    local_half <= 32.0 * f64::EPSILON * scale
}

pub fn adaptive_gauss_kronrod<F>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_depth: usize,
) -> Result<QuadResult, NurbsError>
where
    F: FnMut(f64) -> f64,
{
    adaptive_gauss_kronrod_batch15(
        |nodes, values| {
            *values = nodes.map(&mut f);
            Ok(())
        },
        a,
        b,
        tol,
        max_depth,
    )
}

#[inline]
pub(crate) fn adaptive_gauss_kronrod_batch15<F>(
    mut eval15: F,
    a: f64,
    b: f64,
    tol: f64,
    max_depth: usize,
) -> Result<QuadResult, NurbsError>
where
    F: FnMut(&[f64; 15], &mut [f64; 15]) -> Result<(), NurbsError>,
{
    if !a.is_finite() || !b.is_finite() {
        return Err(NurbsError::InvalidQuadrature {
            reason: "integration bounds must be finite",
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(NurbsError::InvalidQuadrature {
            reason: "tolerance must be finite and strictly positive",
        });
    }
    if a == b {
        return Ok(QuadResult {
            value: 0.0,
            error_estimate: 0.0,
            evaluations: 0,
            converged: true,
        });
    }

    let total_half = interval_mid_half(a, b).1.abs();
    let mut total_val = 0.0;
    let mut total_err = 0.0;
    let mut evals = 0usize;
    let mut converged = true;
    let mut nodes = [0.0_f64; 15];
    let mut vals = [0.0_f64; 15];

    let mut eval_interval = |lo: f64, hi: f64, mid: f64, half: f64| {
        kronrod_nodes(lo, hi, mid, half, &mut nodes);
        eval15(&nodes, &mut vals)?;
        Ok(integrate_kronrod_samples(&vals, lo, hi, half))
    };

    if max_depth <= 30 {
        let mut stack = [(0.0_f64, 0.0_f64, 0usize, f64::INFINITY); 32];
        let mut sp = 1usize;
        stack[0] = (a, b, 0, f64::INFINITY);
        while sp > 0 {
            sp -= 1;
            let (lo, hi, depth, parent_err) = stack[sp];
            let (mid, half) = interval_mid_half(lo, hi);
            let (k15, g7, res_abs) = eval_interval(lo, hi, mid, half)?;
            evals += 15;
            let err = (k15 - g7).abs();
            let local_half = half.abs();
            let fraction = if total_half < f64::MIN_POSITIVE {
                (hi - lo) / (b - a)
            } else {
                local_half / total_half
            };
            let local_tol = tol * fraction;
            let stalled = depth >= 1 && err >= 0.25 * parent_err;
            let floor = quad_noise_floor(lo, hi, total_half, res_abs, stalled);

            let at_limit = interval_at_ulp_limit(lo, hi, mid, local_half);
            if err.is_finite()
                && (err <= local_tol || (floor.is_finite() && err <= floor) || at_limit)
            {
                total_val += k15;
                total_err += err;
            } else if depth >= max_depth || at_limit || k15.is_nan() {
                total_val += k15;
                total_err += err;
                converged = false;
            } else {
                stack[sp] = (mid, hi, depth + 1, err);
                stack[sp + 1] = (lo, mid, depth + 1, err);
                sp += 2;
            }
        }
    } else {
        let mut stack = Vec::with_capacity(32);
        stack.push((a, b, 0, f64::INFINITY));
        while let Some((lo, hi, depth, parent_err)) = stack.pop() {
            let (mid, half) = interval_mid_half(lo, hi);
            let (k15, g7, res_abs) = eval_interval(lo, hi, mid, half)?;
            evals += 15;
            let err = (k15 - g7).abs();
            let local_half = half.abs();
            let fraction = if total_half < f64::MIN_POSITIVE {
                (hi - lo) / (b - a)
            } else {
                local_half / total_half
            };
            let local_tol = tol * fraction;
            let stalled = depth >= 1 && err >= 0.25 * parent_err;
            let floor = quad_noise_floor(lo, hi, total_half, res_abs, stalled);

            let at_limit = interval_at_ulp_limit(lo, hi, mid, local_half);
            if err.is_finite()
                && (err <= local_tol || (floor.is_finite() && err <= floor) || at_limit)
            {
                total_val += k15;
                total_err += err;
            } else if depth >= max_depth || at_limit || k15.is_nan() {
                total_val += k15;
                total_err += err;
                converged = false;
            } else {
                stack.push((mid, hi, depth + 1, err));
                stack.push((lo, mid, depth + 1, err));
            }
        }
    }

    Ok(QuadResult {
        value: total_val,
        error_estimate: total_err,
        evaluations: evals,
        converged: converged && total_val.is_finite() && total_err.is_finite(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validation_195_quad_pair(
        f: impl Fn(f64) -> f64,
        a: f64,
        b: f64,
        tol: f64,
        depth: usize,
    ) -> [QuadResult; 2] {
        [
            adaptive_gauss_kronrod(&f, a, b, tol, depth).unwrap(),
            adaptive_gauss_kronrod_batch15(
                |nodes, values| {
                    for (value, &node) in values.iter_mut().zip(nodes) {
                        *value = f(node);
                    }
                    Ok(())
                },
                a,
                b,
                tol,
                depth,
            )
            .unwrap(),
        ]
    }

    #[test]
    fn validation_195_odd_subnormal_widths() {
        let height = 1e308;
        for units in [1, 3, 5] {
            let width = f64::from_bits(units);
            for (a, b) in [(0.0, width), (width, 0.0)] {
                let expected = (b - a) * height;
                for result in validation_195_quad_pair(|_| height, a, b, 1e-28, 0) {
                    assert!(result.converged, "{result:?}");
                    assert_eq!(result.evaluations, 15);
                    assert!(
                        (result.value / expected - 1.0).abs() <= 8.0 * f64::EPSILON,
                        "{result:?}"
                    );
                    assert!(result.error_estimate <= expected.abs() * 8.0 * f64::EPSILON);
                }
            }
        }
    }

    #[test]
    fn validation_195_large_degree_32_integral() {
        let h = f64::MAX;
        let expected = h * (1.5 / 33.0);
        for (a, b) in [(-0.75, 0.75), (0.75, -0.75)] {
            for depth in [8, 32] {
                for result in
                    validation_195_quad_pair(|x| h * (x / 0.75).powi(32), a, b, 1e300, depth)
                {
                    assert!(result.converged, "{result:?}");
                    assert!(result.evaluations > 15);
                    assert!(result.error_estimate.is_finite() && result.error_estimate <= 1e300);
                    let expected = expected.copysign(b - a);
                    assert!((result.value - expected).abs() <= 1e300, "{result:?}");
                }
            }
        }
    }

    #[test]
    fn validation_195_nonfinite_quadrature_cannot_converge() {
        for result in validation_195_quad_pair(|_| f64::MAX, 0.0, 2.0, 1e-10, 2) {
            assert!(!result.converged, "{result:?}");
        }
        for result in validation_195_quad_pair(|_| f64::INFINITY, 0.0, f64::from_bits(1), 1e-10, 2)
        {
            assert!(!result.converged, "{result:?}");
            assert_eq!(result.evaluations, 15);
        }
    }

    #[test]
    fn validation_195_large_integrand_on_subnormal_interval() {
        let width = 1e-308;
        let height = 1e308;
        for (a, b) in [(0.0, width), (width, 0.0)] {
            let expected = (b - a) * height;
            let scalar = adaptive_gauss_kronrod(|_| height, a, b, 1e-12, 0).unwrap();
            let batch = adaptive_gauss_kronrod_batch15(
                |_, values| {
                    values.fill(height);
                    Ok(())
                },
                a,
                b,
                1e-12,
                0,
            )
            .unwrap();
            for result in [scalar, batch] {
                assert!(result.converged, "{result:?}");
                assert_eq!(result.evaluations, 15);
                assert!(
                    (result.value - expected).abs() <= 8.0 * f64::EPSILON,
                    "{result:?}"
                );
                assert!(result.error_estimate <= 8.0 * f64::EPSILON);
            }
        }
    }

    #[test]
    fn test_gauss_legendre_exactness_for_orders_1_to_16() {
        for order in 1..=16 {
            let deg = 2 * order - 1;

            let exact = 2.0_f64.powi(deg as i32 + 1) / (deg as f64 + 1.0);
            let approx = gauss_legendre(|x| x.powi(deg as i32), 0.0, 2.0, order).unwrap();
            let rel_err = (approx - exact).abs() / exact.abs().max(1.0);
            assert!(
                rel_err < 1e-13,
                "GL{order} failed degree {deg}: approx={approx}, exact={exact}, rel_err={rel_err}"
            );
        }
    }

    #[test]
    fn test_gauss_kronrod_g7_deg_13_and_k15_deg_23_exactness() {
        for deg in 0..=23 {
            let exact = if deg % 2 == 0 {
                2.0 / (deg as f64 + 1.0)
            } else {
                0.0
            };
            let (k15, g7) = gauss_kronrod_15_pair(|x| x.powi(deg), -1.0, 1.0);
            assert!(
                (k15 - exact).abs() < 1e-14,
                "K15 failed degree {deg}: k15={k15}, exact={exact}"
            );
            if deg <= 13 {
                assert!(
                    (g7 - exact).abs() < 1e-14,
                    "G7 failed degree {deg}: g7={g7}, exact={exact}"
                );
            }
        }

        let (_, g7_14) = gauss_kronrod_15_pair(|x| x.powi(14), -1.0, 1.0);
        assert!((g7_14 - 2.0 / 15.0).abs() > 1e-6);
        let (k15_24, _) = gauss_kronrod_15_pair(|x| x.powi(24), -1.0, 1.0);
        assert!((k15_24 - 2.0 / 25.0).abs() > 1e-12);
    }

    #[test]
    fn test_adaptive_gauss_kronrod_arc_length_integrand() {
        let exact = 0.5 * 5.0_f64.sqrt() + 0.25 * 2.0_f64.asinh();
        let res =
            adaptive_gauss_kronrod(|x| (1.0 + 4.0 * x * x).sqrt(), 0.0, 1.0, 1e-12, 16).unwrap();
        assert!(res.converged);
        assert!((res.value - exact).abs() < 1e-12);

        let peak = adaptive_gauss_kronrod(
            |x| 1.0 / (1.0 + 100.0 * (x - 0.3).powi(2)),
            0.0,
            1.0,
            1e-10,
            20,
        )
        .unwrap();
        let peak_exact = ((10.0 * 0.7_f64).atan() - (10.0 * (-0.3_f64)).atan()) / 10.0;
        assert!(peak.converged);
        assert!((peak.value - peak_exact).abs() < 1e-10);
        assert!(peak.evaluations > 15);
    }
}
