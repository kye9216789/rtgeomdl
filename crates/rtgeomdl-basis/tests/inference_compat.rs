#![forbid(unsafe_code)]

use rtgeomdl_basis::*;

#[test]
#[allow(clippy::needless_question_mark)]
fn infer_collected_error() -> Result<(), BasisError> {
    let k = generate_uniform(2, 4)?;
    let v = [0.2, 0.7]
        .into_iter()
        .map(|u| {
            let i = find_span(3, 2, u, &k)?;
            Ok(basis_funs(i, u, 2, &k)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(v.len(), 2);
    Ok(())
}
