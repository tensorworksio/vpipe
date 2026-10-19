use libvpipe_shm::{ShmArena, SlotOutOfRange};
use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;

/// Maps core errors to Python: an unknown slot is an IndexError, anything else a RuntimeError
fn to_py_err(e: anyhow::Error) -> PyErr {
    if e.is::<SlotOutOfRange>() {
        PyIndexError::new_err(e.to_string())
    } else {
        PyRuntimeError::new_err(e.to_string())
    }
}

#[pyclass]
pub struct PyShmArena {
    inner: ShmArena,
}

#[pymethods]
impl PyShmArena {
    #[staticmethod]
    pub fn create(name: &str, num_slots: usize, frame_bytes: usize) -> PyResult<Self> {
        let inner = ShmArena::create(name, num_slots, frame_bytes).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Reads the layout (num_slots, frame_bytes) from the arena header
    #[staticmethod]
    pub fn open(name: &str) -> PyResult<Self> {
        let inner = ShmArena::open(name).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    pub fn shm_name(&self) -> &str {
        self.inner.shm_name()
    }

    #[getter]
    pub fn num_slots(&self) -> usize {
        self.inner.num_slots()
    }

    #[getter]
    pub fn frame_bytes(&self) -> usize {
        self.inner.frame_bytes()
    }

    pub fn acquire_free_slot(&self, start_hint: usize) -> Option<usize> {
        self.inner.acquire_free_slot(start_hint)
    }

    /// Returns the raw memory address (for ctypes / Tinygrad Tensor.from_blob)
    pub fn slot_ptr_addr(&self, slot_id: usize) -> PyResult<usize> {
        self.inner
            .payload_ptr(slot_id)
            .map(|ptr| ptr as usize)
            .map_err(to_py_err)
    }

    pub fn retain_slot(&self, slot_id: usize, extra_refs: u32) -> PyResult<()> {
        self.inner
            .retain_slot(slot_id, extra_refs)
            .map_err(to_py_err)
    }

    pub fn release_slot(&self, slot_id: usize) -> PyResult<u32> {
        self.inner.release_slot(slot_id).map_err(to_py_err)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyShmArena>()?;
    Ok(())
}
