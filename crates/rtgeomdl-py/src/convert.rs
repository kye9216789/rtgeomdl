use numpy::ndarray::{Array2, Array3, Dimension};
use numpy::{
    Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray2, PyReadwriteArray3,
    PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rtgeomdl_core::{
    CsrMatrix, NurbsError as CoreNurbsError, ParamMethod, RationalFitStrategy, ReparamMode, Side,
    TangentMethod,
};

pub(crate) type PyCsrTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    (usize, usize),
);

pub(crate) fn csr_to_py_tuple<'py>(py: Python<'py>, csr: CsrMatrix) -> PyCsrTuple<'py> {
    let indices: Vec<i64> = csr.indices.into_iter().map(|i| i as i64).collect();
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|i| i as i64).collect();
    (
        PyArray1::from_vec(py, csr.data),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, indptr),
        (csr.nrows, csr.ncols),
    )
}

create_exception!(
    rtgeomdl._core,
    NurbsError,
    PyValueError,
    "Base exception for structural, numerical, or validation errors in rtgeomdl."
);
create_exception!(
    rtgeomdl._core,
    DomainError,
    NurbsError,
    "Raised when a parameter or arc-length query lies outside the valid domain."
);
create_exception!(
    rtgeomdl._core,
    SingularSystemError,
    NurbsError,
    "Raised when a fitting linear system is singular or violates Schoenberg-Whitney."
);
create_exception!(
    rtgeomdl._core,
    ConvergenceError,
    NurbsError,
    "Raised when an iterative solver or degree-reduction pass fails to converge."
);
create_exception!(
    rtgeomdl._core,
    UnsupportedRationalError,
    NurbsError,
    "Raised when a polynomial-only operation is invoked on a rational NURBS."
);

pub(crate) fn register_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("NurbsError", py.get_type::<NurbsError>())?;
    m.add("DomainError", py.get_type::<DomainError>())?;
    m.add("SingularSystemError", py.get_type::<SingularSystemError>())?;
    m.add("ConvergenceError", py.get_type::<ConvergenceError>())?;
    m.add(
        "UnsupportedRationalError",
        py.get_type::<UnsupportedRationalError>(),
    )?;
    Ok(())
}

#[inline]
pub(crate) fn to_py_err(err: CoreNurbsError) -> PyErr {
    let msg = err.to_string();
    match err {
        CoreNurbsError::ParameterOutOfDomain { .. }
        | CoreNurbsError::DegenerateDomain { .. }
        | CoreNurbsError::InvalidRange { .. } => DomainError::new_err(msg),
        CoreNurbsError::SingularSystem { .. } | CoreNurbsError::SchoenbergWhitney { .. } => {
            SingularSystemError::new_err(msg)
        }
        CoreNurbsError::ConvergenceFailure { .. } => ConvergenceError::new_err(msg),
        CoreNurbsError::UnsupportedRational { .. } => UnsupportedRationalError::new_err(msg),
        _ => NurbsError::new_err(msg),
    }
}

#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_1d<'a>(
    arr: &'a PyReadonlyArray1<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1D float64 numpy.ndarray"
        )));
    }
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1D float64 numpy.ndarray"
        ))
    })
}

#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_2d<'a>(
    arr: &'a PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2D float64 numpy.ndarray"
        )));
    }
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2D float64 numpy.ndarray"
        ))
    })
}

#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_3d<'a>(
    arr: &'a PyReadonlyArray3<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3D float64 numpy.ndarray"
        )));
    }
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3D float64 numpy.ndarray"
        ))
    })
}

#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_mut_2d<'a>(
    arr: &'a mut PyReadwriteArray2<'_, f64>,
    expected_shape: [usize; 2],
    name: &str,
) -> PyResult<&'a mut [f64]> {
    if arr.shape() != expected_shape {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({}, {}), got ({}, {})",
            expected_shape[0],
            expected_shape[1],
            arr.shape()[0],
            arr.shape()[1]
        )));
    }
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2D float64 numpy.ndarray"
        )));
    }
    arr.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2D float64 numpy.ndarray"
        ))
    })
}

#[inline]
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_mut_3d<'a>(
    arr: &'a mut PyReadwriteArray3<'_, f64>,
    expected_shape: [usize; 3],
    name: &str,
) -> PyResult<&'a mut [f64]> {
    if arr.shape() != expected_shape {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({}, {}, {}), got ({}, {}, {})",
            expected_shape[0],
            expected_shape[1],
            expected_shape[2],
            arr.shape()[0],
            arr.shape()[1],
            arr.shape()[2]
        )));
    }
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3D float64 numpy.ndarray"
        )));
    }
    arr.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3D float64 numpy.ndarray"
        ))
    })
}

#[inline]
pub(crate) fn opt_c_slice_1d<'a>(
    arr: Option<&'a PyReadonlyArray1<'_, f64>>,
    name: &str,
) -> PyResult<Option<&'a [f64]>> {
    arr.map(|a| as_c_slice_1d(a, name)).transpose()
}

#[inline]
pub(crate) fn opt_c_slice_2d<'a>(
    arr: Option<&'a PyReadonlyArray2<'_, f64>>,
    name: &str,
) -> PyResult<Option<&'a [f64]>> {
    arr.map(|a| as_c_slice_2d(a, name)).transpose()
}

#[inline]
pub(crate) fn opt_c_slice_3d<'a>(
    arr: Option<&'a PyReadonlyArray3<'_, f64>>,
    name: &str,
) -> PyResult<Option<&'a [f64]>> {
    arr.map(|a| as_c_slice_3d(a, name)).transpose()
}

pub(crate) fn vec_to_pyarray2<'py, T: Element>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    flat: Vec<T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let arr = Array2::from_shape_vec((rows, cols), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

pub(crate) fn vec_to_pyarray3<'py>(
    py: Python<'py>,
    shape: (usize, usize, usize),
    flat: Vec<f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let arr = Array3::from_shape_vec(shape, flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

pub(crate) fn freeze_array<'py, T, D>(arr: Bound<'py, PyArray<T, D>>) -> PyResult<Py<PyArray<T, D>>>
where
    T: Element,
    D: Dimension,
{
    drop(arr.try_readwrite()?.make_nonwriteable());
    Ok(arr.unbind())
}

pub(crate) fn parse_side(side: &str) -> PyResult<Side> {
    match side.to_ascii_lowercase().as_str() {
        "left" => Ok(Side::Left),
        "right" => Ok(Side::Right),
        _ => Err(PyValueError::new_err(format!(
            "invalid side '{side}': expected 'left' or 'right'"
        ))),
    }
}

pub(crate) fn parse_param_method(method: &str) -> PyResult<ParamMethod> {
    match method.to_ascii_lowercase().as_str() {
        "uniform" => Ok(ParamMethod::Uniform),
        "chord" | "chord_length" | "chordlength" => Ok(ParamMethod::ChordLength),
        "centripetal" => Ok(ParamMethod::Centripetal),
        _ => Err(PyValueError::new_err(format!(
            "invalid parameterization method '{method}': expected 'uniform', 'chord', or 'centripetal'"
        ))),
    }
}

pub(crate) fn parse_tangent_method(method: &str) -> PyResult<TangentMethod> {
    match method.to_ascii_lowercase().as_str() {
        "bessel" => Ok(TangentMethod::Bessel),
        "akima" | "akima5" | "akima_5_point" => Ok(TangentMethod::Akima5Point),
        _ => Err(PyValueError::new_err(format!(
            "invalid tangent method '{method}': expected 'bessel' or 'akima'"
        ))),
    }
}

pub(crate) fn parse_rational_strategy(strategy: &str) -> PyResult<RationalFitStrategy> {
    match strategy.to_ascii_lowercase().as_str() {
        "auto" => Ok(RationalFitStrategy::Auto),
        "varpro" | "var_pro" => Ok(RationalFitStrategy::VarPro),
        "full_lm" | "fulllm" | "lm" => Ok(RationalFitStrategy::FullLm),
        _ => Err(PyValueError::new_err(format!(
            "invalid strategy '{strategy}': expected 'auto', 'varpro', or 'full_lm'"
        ))),
    }
}

pub(crate) fn parse_reparam_mode(reparam: &str) -> PyResult<ReparamMode> {
    match reparam.to_ascii_lowercase().as_str() {
        "none" | "fixed" => Ok(ReparamMode::None),
        "alternating" | "alt" => Ok(ReparamMode::Alternating),
        "tdm_sdm" | "tdm" | "sdm" => Ok(ReparamMode::TdmSdm),
        "schur_odr" | "odr" | "schur" => Ok(ReparamMode::SchurOdr),
        _ => Err(PyValueError::new_err(format!(
            "invalid reparam mode '{reparam}': expected 'none', 'alternating', 'tdm_sdm', or 'schur_odr'"
        ))),
    }
}
