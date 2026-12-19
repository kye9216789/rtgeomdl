#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use rtgeomdl_core::{
    generate_uniform, make_nurbs_circle, NurbsCurve, NurbsError, NurbsSurface, ProjectionOptions,
};

fn parse_curated_exports(lib_rs: &str) -> (Vec<String>, BTreeSet<String>) {
    let mut pub_mods = Vec::new();
    let mut exports = BTreeSet::new();

    for line in lib_rs.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("pub mod ") {
            if let Some(name) = rest.strip_suffix(';') {
                pub_mods.push(name.trim().to_string());
            }
        }
    }

    let mut idx = 0;
    let bytes = lib_rs.as_bytes();
    while let Some(rel) = lib_rs[idx..].find("pub use ") {
        let start = idx + rel + "pub use ".len();
        let Some(semi_rel) = lib_rs[start..].find(';') else {
            break;
        };
        let stmt = lib_rs[start..start + semi_rel].trim();
        if let Some(open) = stmt.find('{') {
            if let Some(close) = stmt.rfind('}') {
                for raw in stmt[open + 1..close].split(',') {
                    let tok = raw.trim();
                    if !tok.is_empty() {
                        let name = tok.rsplit(" as ").next().unwrap_or(tok).trim();
                        exports.insert(name.to_string());
                    }
                }
            }
        } else if let Some(last) = stmt.rsplit("::").next() {
            let name = last.rsplit(" as ").next().unwrap_or(last).trim();
            if !name.is_empty() {
                exports.insert(name.to_string());
            }
        }
        idx = start + semi_rel + 1;
        if idx >= bytes.len() {
            break;
        }
    }

    (pub_mods, exports)
}

#[test]
fn test_rust_public_api_matches_snapshot_and_has_no_pub_modules() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lib_rs = fs::read_to_string(crate_root.join("src/lib.rs")).expect("read src/lib.rs");
    let snapshot_text =
        fs::read_to_string(crate_root.join("api_snapshot.txt")).expect("read api_snapshot.txt");

    let (pub_mods, actual) = parse_curated_exports(&lib_rs);
    assert!(
        pub_mods.is_empty(),
        "rtgeomdl-core must not expose internal `pub mod` items: {pub_mods:?}"
    );

    let expected: BTreeSet<String> = snapshot_text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToOwned::to_owned)
        .collect();

    let added: Vec<_> = actual.difference(&expected).cloned().collect();
    let removed: Vec<_> = expected.difference(&actual).cloned().collect();
    assert!(
        added.is_empty() && removed.is_empty(),
        "Rust public API snapshot drift detected.\n  Added:   {added:?}\n  Removed: {removed:?}"
    );
}

#[test]
fn test_curated_facade_external_consumer_smoke() {
    let knots = generate_uniform(2, 3).expect("uniform knots");
    let curve = NurbsCurve::new(
        2,
        2,
        vec![0.0, 0.0, 0.5, 1.0, 1.0, 0.0],
        knots.clone(),
        None,
    )
    .expect("curve");
    let proj = curve
        .project_point(&[0.5, 0.5], None, Some(ProjectionOptions::default()))
        .expect("project_point");
    assert!(proj.distance < 0.1);

    let circle = make_nurbs_circle(
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0],
        1.0,
        0.0,
        std::f64::consts::FRAC_PI_2,
    )
    .expect("circle");
    assert!(circle.is_rational());

    let err = NurbsCurve::new(0, 2, vec![0.0, 0.0], vec![0.0, 1.0], None).unwrap_err();
    assert!(matches!(err, NurbsError::InvalidDegree { .. }));

    let surf = NurbsSurface::new(
        1,
        1,
        2,
        2,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
        ],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .expect("surface");
    let pt = surf.eval(0.5, 0.5).expect("eval");
    assert!((pt[0] - 0.5).abs() < 1e-14 && (pt[1] - 0.5).abs() < 1e-14);
}
