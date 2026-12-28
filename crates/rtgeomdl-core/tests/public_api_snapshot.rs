#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use rtgeomdl_core::{
    generate_uniform, make_nurbs_circle, NurbsCurve, NurbsError, NurbsSurface, ProjectionOptions,
};

fn strip_rust_comments_and_strings(src: &str) -> String {
    let b = src.as_bytes();
    let n = b.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        if i + 1 < n && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            if i < n {
                out.push(b'\n');
                i += 1;
            }
            continue;
        }
        if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < n && depth > 0 {
                if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && b[i] == b'*' && b[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        out.push(b'\n');
                    }
                    i += 1;
                }
            }
            out.push(b' ');
            continue;
        }
        let is_raw_start = (b[i] == b'r'
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')))
            || (b[i] == b'b'
                && i + 1 < n
                && b[i + 1] == b'r'
                && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')));
        if is_raw_start {
            let mut j = if b[i] == b'b' { i + 2 } else { i + 1 };
            let mut hashes = 0usize;
            while j < n && b[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && b[j] == b'"' {
                j += 1;
                while j < n {
                    if b[j] == b'"' {
                        let mut k = j + 1;
                        let mut matched = 0usize;
                        while matched < hashes && k < n && b[k] == b'#' {
                            matched += 1;
                            k += 1;
                        }
                        if matched == hashes {
                            j = k;
                            break;
                        }
                    } else if b[j] == b'\n' {
                        out.push(b'\n');
                    }
                    j += 1;
                }
                out.push(b' ');
                i = j;
                continue;
            }
        }
        if b[i] == b'"' {
            i += 1;
            while i < n {
                if b[i] == b'\\' {
                    i = (i + 2).min(n);
                } else if b[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    if b[i] == b'\n' {
                        out.push(b'\n');
                    }
                    i += 1;
                }
            }
            out.push(b' ');
            continue;
        }
        out.push(b[i]);
        i += 1;
    }

    String::from_utf8(out).expect("valid utf-8 after stripping")
}

fn is_ident_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn parse_curated_exports(lib_rs: &str) -> (Vec<String>, BTreeSet<String>) {
    let cleaned = strip_rust_comments_and_strings(lib_rs);
    let mut pub_mods = Vec::new();
    let mut exports = BTreeSet::new();

    for line in cleaned.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("pub mod ") {
            if let Some(name) = rest.strip_suffix(';') {
                pub_mods.push(name.trim().to_string());
            }
        }
    }

    let mut idx = 0;
    let bytes = cleaned.as_bytes();
    while let Some(rel) = cleaned[idx..].find("pub use ") {
        let match_pos = idx + rel;
        if match_pos > 0 && is_ident_byte(bytes[match_pos - 1]) {
            idx = match_pos + "pub use ".len();
            continue;
        }
        let start = match_pos + "pub use ".len();
        let Some(semi_rel) = cleaned[start..].find(';') else {
            break;
        };
        let mut prefix = cleaned[idx..match_pos].trim_end();
        idx = start + semi_rel + 1;
        let mut hidden = false;
        while let Some(attribute) = prefix.strip_suffix(']') {
            let Some((before, body)) = attribute.rsplit_once("#[") else {
                break;
            };
            hidden |= body.trim() == "doc(hidden)";
            prefix = before.trim_end();
        }
        if hidden {
            continue;
        }
        let stmt = cleaned[start..start + semi_rel].trim();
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
    }

    (pub_mods, exports)
}

#[test]
fn test_hidden_attributes_apply_only_to_their_reexport() {
    let sample = r#"
#[doc(hidden)]
#[cfg(feature = "diff")]
pub use diff::{Hidden, AlsoHidden};
#[cfg(feature = "diff")]
pub use diff::{Visible, Other as Alias};
#[doc(hidden)]
mod private;
pub use private::Public;
#[cfg(
    feature = "diff"
)]
#[doc(hidden)] pub use diff::InlineHidden;
"#;
    let (_, exports) = parse_curated_exports(sample);
    assert_eq!(
        exports,
        BTreeSet::from(["Alias", "Public", "Visible"].map(String::from))
    );
}

#[test]
fn test_parse_curated_exports_ignores_comments_and_strings() {
    let sample = r###"
//! Crate docs mentioning `pub use fake::DocItem;` and `pub mod fake_doc;`
/// Docstring `pub use fake::Item2;`
/* Block comment:
   pub mod hidden_mod;
   /* Nested comment: pub use fake::NestedItem; */
*/
pub const HINT: &str = "pub use fake::InString; pub mod str_mod;";
pub const RAW: &str = r#"pub use fake::InRawString;"#;
mod internal;
pub use internal::{RealAlpha, RealBeta as RenamedBeta};
pub use internal::RealGamma;
"###;
    let (pub_mods, exports) = parse_curated_exports(sample);
    assert!(pub_mods.is_empty(), "unexpected pub_mods: {pub_mods:?}");
    let expected: BTreeSet<String> = ["RealAlpha", "RenamedBeta", "RealGamma"]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
    assert_eq!(exports, expected);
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

    #[cfg(feature = "diff")]
    {
        let target = &[0.5, 0.5];
        rtgeomdl_core::project_curve_distance_vjp_saved(&curve, target, &[0.5], &[1.0], true, None)
            .expect("saved distance VJP");
        rtgeomdl_core::project_curve_vjp_saved(
            &curve,
            target,
            &[0.5],
            Some(&[1.0]),
            None,
            None,
            true,
            None,
        )
        .expect("saved projection VJP");
    }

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
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        None,
    )
    .expect("surface");
    let pt = surf.eval(0.5, 0.5).expect("eval");
    assert!((pt[0] - 0.5).abs() < 1e-14 && (pt[1] - 0.5).abs() < 1e-14);
}
