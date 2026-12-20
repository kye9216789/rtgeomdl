mod basis_py;
mod convert;
mod curve_py;
mod diff_py;
mod exchange_py;
mod fitting_py;
mod modify_py;
mod query_py;
mod rational_py;
mod surface_construct_py;
mod surface_fit_py;
mod surface_py;
mod surface_types_py;

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    convert::register_exceptions(m)?;
    curve_py::register(m)?;
    query_py::register(m)?;
    basis_py::register(m)?;
    fitting_py::register(m)?;
    rational_py::register(m)?;
    exchange_py::register(m)?;
    modify_py::register(m)?;
    surface_types_py::register(m)?;
    surface_py::register(m)?;
    surface_fit_py::register(m)?;
    surface_construct_py::register(m)?;
    diff_py::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
