use libvpipe_shm::ShmArena;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

#[pyclass]
pub struct PyShmArena {
    inner: ShmArena,
}

#[pymethods]
impl PyShmArena {
    #[staticmethod]
    pub fn create(name: &str, num_slots: usize, frame_bytes: usize) -> PyResult<Self> {
        let inner = ShmArena::create(name, num_slots, frame_bytes)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    pub fn open(name: &str, num_slots: usize, frame_bytes: usize) -> PyResult<Self> {
        let inner = ShmArena::open(name, num_slots, frame_bytes)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    pub fn acquire_free_slot(&self, start_hint: usize) -> Option<usize> {
        self.inner.acquire_free_slot(start_hint)
    }

    /// Retourne l'adresse mémoire brute (pour ctypes / Tinygrad Tensor.from_blob)
    pub fn slot_ptr_addr(&self, slot_id: usize) -> usize {
        self.inner.payload_ptr(slot_id) as usize
    }

    pub fn retain_slot(&self, slot_id: usize, extra_refs: u32) {
        self.inner.retain_slot(slot_id, extra_refs);
    }

    pub fn release_slot(&self, slot_id: usize) -> PyResult<u32> {
        self.inner
            .release_slot(slot_id)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyShmArena>()?;
    Ok(())
}