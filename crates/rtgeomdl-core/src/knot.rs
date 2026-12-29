use crate::error::NurbsError;
pub use rtgeomdl_basis::{is_clamped, is_periodic_knots, multiplicity};

pub(crate) fn validate_knot_vector(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
    allow_degree_zero: bool,
    check_multiplicity: bool,
) -> Result<(f64, f64), NurbsError> {
    rtgeomdl_basis::validate_knot_vector(
        knots,
        degree,
        num_ctrlpts,
        allow_degree_zero,
        check_multiplicity,
    )
    .map_err(Into::into)
}

pub fn generate_uniform(degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::generate_uniform(degree, num_ctrlpts).map_err(Into::into)
}

pub fn generate_periodic(degree: usize, num_ctrlpts: usize) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::generate_periodic(degree, num_ctrlpts).map_err(Into::into)
}

pub fn normalize(knots: &mut [f64]) -> Result<(), NurbsError> {
    rtgeomdl_basis::normalize(knots).map_err(Into::into)
}

pub fn average_knots(degree: usize, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::average_knots(degree, params).map_err(Into::into)
}

pub fn average_knots_with_end_ders(degree: usize, params: &[f64]) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::average_knots_with_end_ders(degree, params).map_err(Into::into)
}

pub fn approx_knots(
    degree: usize,
    num_ctrlpts: usize,
    params: &[f64],
) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::approx_knots(degree, num_ctrlpts, params).map_err(Into::into)
}

pub fn greville_abscissae(degree: usize, knots: &[f64]) -> Result<Vec<f64>, NurbsError> {
    rtgeomdl_basis::greville_abscissae(degree, knots).map_err(Into::into)
}

pub fn unique_knots_and_mults(knots: &[f64]) -> Result<Vec<(f64, usize)>, NurbsError> {
    rtgeomdl_basis::unique_knots_and_mults(knots).map_err(Into::into)
}

pub fn merge_close_knots(knots: &mut [f64], tol: f64) -> Result<(), NurbsError> {
    rtgeomdl_basis::merge_close_knots(knots, tol).map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{basis_funs, find_span};

    #[test]
    fn test_generate_uniform_and_periodic_and_is_clamped() {
        let u = generate_uniform(3, 6).unwrap();
        assert_eq!(u.len(), 10);
        assert!(is_clamped(&u, 3));
        assert_eq!(&u[..4], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&u[6..], &[1.0, 1.0, 1.0, 1.0]);
        assert!((u[4] - 1.0 / 3.0).abs() < 1e-15);
        assert!((u[5] - 2.0 / 3.0).abs() < 1e-15);

        let p = generate_periodic(3, 6).unwrap();
        assert_eq!(p.len(), 10);
        assert!(!is_clamped(&p, 3));
        assert!((p[3] - 0.0).abs() < 1e-15);
        assert!((p[6] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_average_knots_example_9_1() {
        let params = [0.0, 5.0 / 17.0, 9.0 / 17.0, 14.0 / 17.0, 1.0];
        let u = average_knots(3, &params).unwrap();
        assert_eq!(u.len(), 9);
        assert!((u[4] - 28.0 / 51.0).abs() < 1e-15);
    }

    #[test]
    fn test_average_knots_with_end_ders() {
        let params = [0.0, 0.25, 0.6, 1.0];
        let u3 = average_knots_with_end_ders(3, &params).unwrap();
        assert_eq!(u3.len(), 6 + 3 + 1);
        assert!(is_clamped(&u3, 3));
        assert!((u3[4] - (0.0 + 0.25 + 0.6) / 3.0).abs() < 1e-15);
        assert!((u3[5] - (0.25 + 0.6 + 1.0) / 3.0).abs() < 1e-15);

        let u2 = average_knots_with_end_ders(2, &params).unwrap();
        assert_eq!(u2.len(), 6 + 2 + 1);
        assert!((u2[3] - 0.125).abs() < 1e-15);
        assert!((u2[4] - 0.425).abs() < 1e-15);
        assert!((u2[5] - 0.8).abs() < 1e-15);
    }

    #[test]
    fn test_approx_knots_satisfies_schoenberg_whitney() {
        for p in 1..=5 {
            for num_ctrlpts in (p + 1)..=(p + 6) {
                for m_pts in [
                    num_ctrlpts,
                    num_ctrlpts + 1,
                    num_ctrlpts + 5,
                    num_ctrlpts + 20,
                ] {
                    let params: Vec<f64> = (0..m_pts)
                        .map(|k| {
                            let t = k as f64 / (m_pts - 1) as f64;
                            0.5 * t + 0.5 * t * t
                        })
                        .collect();
                    let u = approx_knots(p, num_ctrlpts, &params).unwrap();
                    assert_eq!(u.len(), num_ctrlpts + p + 1);
                    assert!(is_clamped(&u, p));

                    for j in p..num_ctrlpts {
                        let lo = u[j];
                        let hi = u[j + 1];
                        let has_param = params.iter().any(|&t| {
                            if j == num_ctrlpts - 1 {
                                t >= lo && t <= hi
                            } else {
                                t >= lo && t < hi
                            }
                        });
                        assert!(
                            has_param,
                            "empty span [{lo}, {hi}] for p={p}, n+1={num_ctrlpts}, m+1={m_pts}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_greville_linear_precision() {
        let knots = [0.0, 0.0, 0.0, 0.0, 0.2, 0.55, 0.55, 0.8, 1.0, 1.0, 1.0, 1.0];
        let p = 3;
        let n = knots.len() - p - 2;
        let xi = greville_abscissae(p, &knots).unwrap();
        assert_eq!(xi.len(), n + 1);

        for k in 0..=40 {
            let u = k as f64 / 40.0;
            let span = find_span(n, p, u, &knots).unwrap();
            let bf = basis_funs(span, u, p, &knots).unwrap();
            let recon: f64 = bf
                .iter()
                .enumerate()
                .map(|(j, &nj)| nj * xi[span - p + j])
                .sum();
            assert!((recon - u).abs() < 1e-14, "u={u}, recon={recon}");
        }
    }

    #[test]
    fn test_normalize_multiplicity_and_merge() {
        let mut knots = vec![2.0, 2.0, 2.0, 3.5, 3.5 + 1e-12, 5.0, 5.0, 5.0];
        assert_eq!(multiplicity(&knots, 3.5), 1);
        merge_close_knots(&mut knots, 1e-9).unwrap();
        assert_eq!(multiplicity(&knots, 3.5), 2);

        let uniq = unique_knots_and_mults(&knots).unwrap();
        assert_eq!(uniq, vec![(2.0, 3), (3.5, 2), (5.0, 3)]);

        normalize(&mut knots).unwrap();
        assert_eq!(knots[0], 0.0);
        assert_eq!(knots[7], 1.0);
        assert!((knots[3] - 0.5).abs() < 1e-15);
    }
}
