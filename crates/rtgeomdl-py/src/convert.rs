use numpy::ndarray::{Array2, Array3, Array4, Dimension};
use numpy::{
    Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods,
    PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyReadwriteArray2,
    PyReadwriteArray3, PyReadwriteArray4, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyComplex, PyDict, PyFloat, PyFrozenSet, PyInt, PyIterator,
    PyList, PyMemoryView, PySequence, PySet, PyString, PyTuple,
};
use rtgeomdl_core::{
    CsrMatrix, NurbsError as CoreNurbsError, ParamMethod, RationalFitStrategy, ReparamMode,
    ScatteredReparamMode, Side, SurfaceInitMode, TangentMethod,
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

create_exception!(rtgeomdl._core, NurbsError, PyValueError);
create_exception!(rtgeomdl._core, DomainError, NurbsError);
create_exception!(rtgeomdl._core, SingularSystemError, NurbsError);
create_exception!(rtgeomdl._core, ConvergenceError, NurbsError);
create_exception!(rtgeomdl._core, UnsupportedRationalError, NurbsError);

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
        | CoreNurbsError::ParameterVOutOfDomain { .. }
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
pub(crate) fn as_c_slice_4d<'a>(
    arr: &'a PyReadonlyArray4<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 4D float64 numpy.ndarray"
        )));
    }
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 4D float64 numpy.ndarray"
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
#[allow(clippy::disallowed_methods)]
pub(crate) fn as_c_slice_mut_4d<'a>(
    arr: &'a mut PyReadwriteArray4<'_, f64>,
    expected_shape: [usize; 4],
    name: &str,
) -> PyResult<&'a mut [f64]> {
    if arr.shape() != expected_shape {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({}, {}, {}, {}), got ({}, {}, {}, {})",
            expected_shape[0],
            expected_shape[1],
            expected_shape[2],
            expected_shape[3],
            arr.shape()[0],
            arr.shape()[1],
            arr.shape()[2],
            arr.shape()[3]
        )));
    }
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 4D float64 numpy.ndarray"
        )));
    }
    arr.as_slice_mut().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous 4D float64 numpy.ndarray"
        ))
    })
}

pub(crate) fn ensure_non_overlapping_out(
    out_ptr: usize,
    out_len: usize,
    inputs: &[(&[f64], &str)],
) -> PyResult<()> {
    let out_bytes = out_len.saturating_mul(std::mem::size_of::<f64>());
    if out_bytes == 0 {
        return Ok(());
    }
    let out_end = out_ptr.saturating_add(out_bytes);
    for &(slice, name) in inputs {
        let in_bytes = slice.len().saturating_mul(std::mem::size_of::<f64>());
        if in_bytes == 0 {
            continue;
        }
        let in_ptr = slice.as_ptr() as usize;
        let in_end = in_ptr.saturating_add(in_bytes);
        if out_ptr < in_end && in_ptr < out_end {
            return Err(PyValueError::new_err(format!(
                "out buffer must not alias input array '{name}'"
            )));
        }
    }
    Ok(())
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

const MAX_UNTRUSTED_PREALLOC: usize = 65_536;

#[inline]
fn bounded_reserve_hint(obj: &Bound<'_, PyAny>, len: usize) -> usize {
    if obj.is_exact_instance_of::<PyList>() || obj.is_exact_instance_of::<PyTuple>() {
        len
    } else {
        len.min(MAX_UNTRUSTED_PREALLOC)
    }
}

pub(crate) struct StrictUsize(pub usize);

impl<'a, 'py> pyo3::FromPyObject<'a, 'py> for StrictUsize {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(Self(extract_nonneg_usize_no_bool(&obj, "integer")?))
    }
}

pub(crate) struct StrictF64(pub f64);

impl<'a, 'py> pyo3::FromPyObject<'a, 'py> for StrictF64 {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyBool>()
            || obj.is_instance(&obj.py().import("numpy")?.getattr("bool_")?)?
        {
            return Err(PyTypeError::new_err("float parameter cannot be bool"));
        }
        if obj.is_instance_of::<PyUntypedArray>() {
            check_real_scalar_dtype(&obj.getattr("dtype")?, "float parameter")?;
        }
        Ok(Self(obj.extract::<f64>()?))
    }
}

pub(crate) fn extract_nonneg_usize_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an integer, not bool"
        )));
    }
    let int_obj = if obj.is_instance_of::<PyInt>() {
        obj.clone()
    } else if obj.hasattr("__index__")? {
        let idx = obj.call_method0("__index__")?;
        if idx.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "{name} must be an integer, not bool"
            )));
        }
        idx
    } else {
        return Err(PyTypeError::new_err(format!("{name} must be an integer")));
    };
    let v = int_obj.extract::<i128>().map_err(|_| {
        PyValueError::new_err(format!("{name} is out of valid non-negative range"))
    })?;
    if v < 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be non-negative, got {v}"
        )));
    }
    usize::try_from(v)
        .map_err(|_| PyValueError::new_err(format!("{name} exceeds maximum usize")))
}

fn require_sized_iterable<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ndim: usize,
) -> PyResult<(usize, usize, Bound<'py, PyIterator>)> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        || obj.is_instance_of::<PyMemoryView>()
        || obj.is_instance_of::<PyDict>()
        || obj.is_instance_of::<PySet>()
        || obj.is_instance_of::<PyFrozenSet>()
        || obj.hasattr("keys")?
    {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a numpy.ndarray or numeric sequence"
        )));
    }
    if obj.is_instance_of::<PyUntypedArray>() {
        let ndim = obj.getattr("ndim")?.extract::<usize>()?;
        if ndim != expected_ndim {
            return Err(PyValueError::new_err(format!(
                "{name} nested array must have ndim={expected_ndim}, got {ndim}"
            )));
        }
        let dtype = obj.getattr("dtype")?;
        let kind = dtype.getattr("kind")?.extract::<String>()?;
        let is_ml_real = kind == "V"
            && dtype
                .getattr("name")
                .and_then(|n| n.extract::<String>())
                .map(|s| s.starts_with("bfloat") || s.starts_with("float8"))
                .unwrap_or(false);
        if kind != "f" && kind != "i" && kind != "u" && !is_ml_real {
            return Err(PyTypeError::new_err(format!(
                "{name} elements must be real numbers"
            )));
        }
    } else if obj.cast::<PySequence>().is_err() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a numpy.ndarray or numeric sequence"
        )));
    }
    let reported_len = obj.len()?;
    let reserve_hint = bounded_reserve_hint(obj, reported_len);
    let iter = obj.try_iter()?;
    Ok((reported_len, reserve_hint, iter))
}

fn check_real_scalar_dtype(dtype: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if dtype.hasattr("kind")? {
        let kind = dtype.getattr("kind")?.extract::<String>()?;
        if kind == "b" || kind == "c" {
            return Err(PyTypeError::new_err(format!(
                "{name} elements must be real numbers"
            )));
        }
        if kind == "f" || kind == "i" || kind == "u" {
            return Ok(());
        }
        if kind == "V"
            && dtype
                .getattr("name")
                .and_then(|n| n.extract::<String>())
                .map(|s| s.starts_with("bfloat") || s.starts_with("float8"))
                .unwrap_or(false)
        {
            return Ok(());
        }
        return Err(PyTypeError::new_err(format!(
            "{name} elements must be real numbers"
        )));
    }
    if dtype.hasattr("is_complex")? || dtype.hasattr("is_floating_point")? {
        let is_complex = dtype
            .getattr("is_complex")
            .and_then(|v| v.is_truthy())
            .unwrap_or(false);
        let dstr = dtype.str()?;
        if is_complex || dstr.to_str()? == "torch.bool" {
            return Err(PyTypeError::new_err(format!(
                "{name} elements must be real numbers"
            )));
        }
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "{name} elements must be real numbers"
    )))
}

fn extract_real_f64(elem: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    if elem.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} elements must be real numbers, got bool"
        )));
    }
    if elem.is_instance_of::<PyFloat>() || elem.is_instance_of::<PyInt>() {
        return elem.extract::<f64>();
    }
    if elem.is_instance_of::<PyString>()
        || elem.is_instance_of::<PyBytes>()
        || elem.is_instance_of::<PyByteArray>()
        || elem.is_instance_of::<PyMemoryView>()
        || elem.is_instance_of::<PyComplex>()
        || elem.is_instance_of::<PyUntypedArray>()
    {
        return Err(PyTypeError::new_err(format!(
            "{name} elements must be real numbers"
        )));
    }
    if elem.hasattr("ndim")? {
        let ndim = elem.getattr("ndim")?.extract::<usize>()?;
        if ndim != 0 {
            return Err(PyTypeError::new_err(format!(
                "{name} scalar elements must have ndim=0, got {ndim}"
            )));
        }
    }
    if elem.hasattr("dtype")? {
        let dtype = elem.getattr("dtype")?;
        check_real_scalar_dtype(&dtype, name)?;
    }
    if elem.hasattr("__float__")? {
        let flt = elem.call_method0("__float__")?;
        if !flt.is_instance_of::<PyFloat>() {
            return Err(PyTypeError::new_err(format!(
                "{name} elements must be real numbers"
            )));
        }
        return flt.extract::<f64>();
    }
    if elem.hasattr("__index__")? {
        let idx = elem.call_method0("__index__")?;
        if idx.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "{name} elements must be real numbers, got bool"
            )));
        }
        return idx.extract::<f64>();
    }
    Err(PyTypeError::new_err(format!(
        "{name} elements must be real numbers"
    )))
}

pub(crate) fn extract_f64_1d_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if obj.is_instance_of::<PyUntypedArray>() {
        let arr = obj.extract::<PyReadonlyArray1<'_, f64>>()?;
        return Ok(as_c_slice_1d(&arr, name)?.to_vec());
    }
    let (reported_len, reserve_hint, iter) = require_sized_iterable(obj, name, 1)?;
    let mut out = Vec::new();
    out.try_reserve_exact(reserve_hint)
        .map_err(|_| PyValueError::new_err(format!("{name} allocation failed")))?;
    for item in iter {
        let item = item?;
        out.push(extract_real_f64(&item, name)?);
    }
    if out.len() != reported_len {
        return Err(PyValueError::new_err(format!(
            "{name} sequence length mismatch: __len__() reported {reported_len}, iterated {}",
            out.len()
        )));
    }
    Ok(out)
}

pub(crate) fn extract_f64_2d_vec(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, Vec<f64>)> {
    if obj.is_instance_of::<PyUntypedArray>() {
        let arr = obj.extract::<PyReadonlyArray2<'_, f64>>()?;
        let shape = arr.shape();
        let slice = as_c_slice_2d(&arr, name)?;
        return Ok((shape[0], shape[1], slice.to_vec()));
    }
    let (reported_rows, rows_hint, outer_iter) = require_sized_iterable(obj, name, 2)?;
    let mut cols: Option<usize> = None;
    let mut rows = 0usize;
    let mut out = Vec::new();
    for row_obj in outer_iter {
        let row_obj = row_obj?;
        let (reported_cols, cols_hint, row_iter) = require_sized_iterable(&row_obj, name, 1)?;
        if cols.is_none() {
            let total = rows_hint
                .checked_mul(cols_hint)
                .map(|v| v.min(MAX_UNTRUSTED_PREALLOC.max(rows_hint)))
                .unwrap_or(MAX_UNTRUSTED_PREALLOC);
            out.try_reserve_exact(total)
                .map_err(|_| PyValueError::new_err(format!("{name} allocation failed")))?;
        }
        let mut rlen = 0usize;
        for item in row_iter {
            let item = item?;
            out.push(extract_real_f64(&item, name)?);
            rlen += 1;
        }
        if rlen != reported_cols {
            return Err(PyValueError::new_err(format!(
                "{name} sequence length mismatch: __len__() reported {reported_cols}, iterated {rlen}"
            )));
        }
        match cols {
            None => cols = Some(rlen),
            Some(expected) if rlen != expected => {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a rectangular 2D sequence"
                )));
            }
            Some(_) => {}
        }
        rows += 1;
    }
    if rows != reported_rows {
        return Err(PyValueError::new_err(format!(
            "{name} sequence length mismatch: __len__() reported {reported_rows}, iterated {rows}"
        )));
    }
    Ok((rows, cols.unwrap_or(0), out))
}

pub(crate) fn extract_f64_3d_vec(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, usize, Vec<f64>)> {
    if obj.is_instance_of::<PyUntypedArray>() {
        let arr = obj.extract::<PyReadonlyArray3<'_, f64>>()?;
        let shape = arr.shape();
        let slice = as_c_slice_3d(&arr, name)?;
        return Ok((shape[0], shape[1], shape[2], slice.to_vec()));
    }
    let (reported_nu, nu_hint, outer_iter) = require_sized_iterable(obj, name, 3)?;
    let mut nv: Option<usize> = None;
    let mut dim: Option<usize> = None;
    let mut nu = 0usize;
    let mut out = Vec::new();
    for mid_obj in outer_iter {
        let mid_obj = mid_obj?;
        let (reported_nv, nv_hint, mid_iter) = require_sized_iterable(&mid_obj, name, 2)?;
        let mut cur_nv = 0usize;
        for inner_obj in mid_iter {
            let inner_obj = inner_obj?;
            let (reported_dim, dim_hint, inner_iter) =
                require_sized_iterable(&inner_obj, name, 1)?;
            if dim.is_none() {
                let total = nu_hint
                    .checked_mul(nv_hint)
                    .and_then(|v| v.checked_mul(dim_hint))
                    .map(|v| v.min(MAX_UNTRUSTED_PREALLOC.max(nu_hint)))
                    .unwrap_or(MAX_UNTRUSTED_PREALLOC);
                out.try_reserve_exact(total)
                    .map_err(|_| PyValueError::new_err(format!("{name} allocation failed")))?;
            }
            let mut cur_dim = 0usize;
            for item in inner_iter {
                let item = item?;
                out.push(extract_real_f64(&item, name)?);
                cur_dim += 1;
            }
            if cur_dim != reported_dim {
                return Err(PyValueError::new_err(format!(
                    "{name} sequence length mismatch: __len__() reported {reported_dim}, iterated {cur_dim}"
                )));
            }
            match dim {
                None => dim = Some(cur_dim),
                Some(expected) if cur_dim != expected => {
                    return Err(PyValueError::new_err(format!(
                        "{name} must be a rectangular 3D sequence"
                    )));
                }
                Some(_) => {}
            }
            cur_nv += 1;
        }
        if cur_nv != reported_nv {
            return Err(PyValueError::new_err(format!(
                "{name} sequence length mismatch: __len__() reported {reported_nv}, iterated {cur_nv}"
            )));
        }
        match nv {
            None => nv = Some(cur_nv),
            Some(expected) if cur_nv != expected => {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a rectangular 3D sequence"
                )));
            }
            Some(_) => {}
        }
        nu += 1;
    }
    if nu != reported_nu {
        return Err(PyValueError::new_err(format!(
            "{name} sequence length mismatch: __len__() reported {reported_nu}, iterated {nu}"
        )));
    }
    Ok((nu, nv.unwrap_or(0), dim.unwrap_or(0), out))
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

pub(crate) fn vec_to_pyarray4<'py>(
    py: Python<'py>,
    shape: (usize, usize, usize, usize),
    flat: Vec<f64>,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let arr = Array4::from_shape_vec(shape, flat)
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

pub(crate) fn parse_surface_init_mode(init_mode: &str) -> PyResult<SurfaceInitMode> {
    match init_mode.to_ascii_lowercase().as_str() {
        "auto" => Ok(SurfaceInitMode::Auto),
        "plane" | "pca" => Ok(SurfaceInitMode::Plane),
        "cylinder" | "cylindrical" => Ok(SurfaceInitMode::Cylinder),
        "sphere" | "spherical" => Ok(SurfaceInitMode::Sphere),
        _ => Err(PyValueError::new_err(format!(
            "invalid init_mode '{init_mode}': expected 'auto', 'plane', 'cylinder', or 'sphere'"
        ))),
    }
}

pub(crate) fn parse_scattered_reparam_mode(reparam: &str) -> PyResult<ScatteredReparamMode> {
    match reparam.to_ascii_lowercase().as_str() {
        "none" | "fixed" => Ok(ScatteredReparamMode::None),
        "pdm" => Ok(ScatteredReparamMode::Pdm),
        "tdm" => Ok(ScatteredReparamMode::Tdm),
        "sdm" => Ok(ScatteredReparamMode::Sdm),
        _ => Err(PyValueError::new_err(format!(
            "invalid reparam mode '{reparam}': expected 'none', 'pdm', 'tdm', or 'sdm'"
        ))),
    }
}
