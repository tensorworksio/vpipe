//! On macOS, lets `cargo build` link the extension module with unresolved `Py*`
//! symbols, which the interpreter provides at import time (maturin does this itself).
fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
