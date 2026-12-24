//! Bounded valid cases shared by the fuzz callbacks and deterministic replay tests.
pub mod curve;
pub mod diff;
pub mod fit;
pub mod surface;

pub fn read_f64_vec(bytes: &[u8], count: usize) -> (Vec<f64>, &[u8]) {
    let take = count.min(bytes.len() / 8) * 8;
    let values = bytes[..take]
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    (values, &bytes[take..])
}

fn byte(data: &[u8], i: usize) -> u8 {
    data.get(i).copied().unwrap_or(0)
}

fn coord(data: &[u8], i: usize) -> f64 {
    f64::from(byte(data, i)) / 32.0 - 4.0
}

fn weight(data: &[u8], i: usize) -> f64 {
    0.5 + f64::from(byte(data, i)) / 128.0
}

fn parameter(data: &[u8], i: usize) -> f64 {
    (1.0 + f64::from(byte(data, i))) / 512.0
}

fn close(actual: &[f64], expected: &[f64], atol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= atol,
            "component {i}: actual {a}, expected {b}, atol {atol}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DATA: &[&[u8]] = &[
        &[],
        &[255; 80],
        &[
            2, 1, 132, 94, 23, 250, 23, 78, 255, 191, 0, 226, 64, 97, 92, 61, 52,
        ],
        &[
            3, 0, 16, 240, 0, 170, 226, 0, 250, 32, 75, 180, 200, 65, 128, 255, 12,
        ],
    ];

    fn replay(check: fn(&[u8])) {
        DATA.iter().for_each(|data| check(data));
        let mut state = 200u32;
        for _ in 0..128 {
            let data: [u8; 24] = std::array::from_fn(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            });
            check(&data);
        }
    }

    #[test]
    fn curve_invariants() {
        replay(curve::check);
    }

    #[test]
    fn surface_invariants() {
        replay(surface::check);
    }

    #[test]
    fn derivative_invariants() {
        replay(diff::check);
    }

    #[test]
    fn fitting_invariants() {
        replay(fit::check);
    }
}
