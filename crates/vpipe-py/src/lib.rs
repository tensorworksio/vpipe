use libvpipe_shm::{FrameMeta, ShmArena, SlotOutOfRange, StaleFrame};
use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::ffi;
use pyo3::prelude::*;
use std::os::raw::{c_int, c_void};
use std::path::PathBuf;

pyo3::create_exception!(
    _core,
    StaleFrameError,
    PyRuntimeError,
    "A slot no longer holds the frame of a line: it was released and refilled."
);

/// Maps core errors to Python: an unknown slot is an IndexError, a stale frame a
/// StaleFrameError, anything else a RuntimeError
fn to_py_err(e: anyhow::Error) -> PyErr {
    if e.is::<SlotOutOfRange>() {
        PyIndexError::new_err(e.to_string())
    } else if e.is::<StaleFrame>() {
        StaleFrameError::new_err(e.to_string())
    } else {
        PyRuntimeError::new_err(e.to_string())
    }
}

#[pyclass(frozen)]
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

    /// Read-only buffer over one slot's pixels (zero copy). It keeps this arena alive.
    pub fn slot_buffer(slf: Bound<'_, Self>, slot_id: usize) -> PyResult<PySlotBuffer> {
        let inner = &slf.get().inner;
        let ptr = inner.payload_ptr(slot_id).map_err(to_py_err)? as usize;
        let len = inner.frame_bytes();
        Ok(PySlotBuffer {
            _arena: slf.unbind(),
            ptr,
            len,
        })
    }

    pub fn retain_slot(&self, slot_id: usize, extra_refs: u32) -> PyResult<()> {
        self.inner
            .retain_slot(slot_id, extra_refs)
            .map_err(to_py_err)
    }

    /// Removes the arena file; existing mappings stay valid
    pub fn unlink(&self) -> PyResult<()> {
        self.inner.unlink().map_err(to_py_err)
    }

    pub fn ref_count(&self, slot_id: usize) -> PyResult<u32> {
        self.inner.ref_count(slot_id).map_err(to_py_err)
    }

    pub fn write_frame_meta(
        &self,
        slot_id: usize,
        width: u32,
        height: u32,
        channels: u32,
        frame_id: u64,
        timestamp_ns: u64,
    ) -> PyResult<()> {
        let meta = FrameMeta {
            width,
            height,
            channels,
            frame_id,
            timestamp_ns,
        };
        self.inner
            .write_frame_meta(slot_id, &meta)
            .map_err(to_py_err)
    }

    pub fn frame_meta(&self, slot_id: usize) -> PyResult<PyFrameMeta> {
        let meta = self.inner.frame_meta(slot_id).map_err(to_py_err)?;
        Ok(PyFrameMeta {
            width: meta.width,
            height: meta.height,
            channels: meta.channels,
            frame_id: meta.frame_id,
            timestamp_ns: meta.timestamp_ns,
        })
    }

    /// Raises StaleFrameError unless the slot still holds frame `frame_id`
    pub fn check_frame(&self, slot_id: usize, frame_id: u64) -> PyResult<()> {
        self.inner.check_frame(slot_id, frame_id).map_err(to_py_err)
    }

    pub fn release_slot(&self, slot_id: usize) -> PyResult<u32> {
        self.inner.release_slot(slot_id).map_err(to_py_err)
    }
}

/// Frame description read from a slot header
#[pyclass(frozen, get_all)]
pub struct PyFrameMeta {
    width: u32,
    height: u32,
    channels: u32,
    frame_id: u64,
    timestamp_ns: u64,
}

/// Exports one slot through the buffer protocol, read-only. NumPy arrays and memoryviews
/// built on it hold a reference to it, and it holds one to its arena, so the mapping
/// can't be unmapped while any view on the pixels exists.
#[pyclass(frozen)]
pub struct PySlotBuffer {
    _arena: Py<PyShmArena>,
    ptr: usize,
    len: usize,
}

#[pymethods]
impl PySlotBuffer {
    /// # Safety
    /// Called by CPython with a valid `view`. `ptr..ptr + len` stays mapped while
    /// `_arena` is alive, and the exported buffer holds a reference to `slf`.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let this = slf.get();
        let readonly = 1;
        let ret = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                this.ptr as *mut c_void,
                this.len as ffi::Py_ssize_t,
                readonly,
                flags,
            )
        };
        if ret == -1 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.len
    }
}

/// Directory holding the arena files (`$VPIPE_SHM_DIR`, else /dev/shm or $TMPDIR)
#[pyfunction]
fn shm_dir() -> PathBuf {
    libvpipe_shm::shm_dir()
}

/// Path of the arena file `name` (a leading `/` is stripped)
#[pyfunction]
fn shm_path(name: &str) -> PathBuf {
    libvpipe_shm::shm_path(name)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shm_dir, m)?)?;
    m.add_function(wrap_pyfunction!(shm_path, m)?)?;
    m.add("VPIPE_VERSION", libvpipe_shm::VPIPE_VERSION)?;
    m.add("LAYOUT_VERSION", libvpipe_shm::LAYOUT_VERSION)?;
    m.add("NO_FRAME", libvpipe_shm::NO_FRAME)?;
    m.add("StaleFrameError", m.py().get_type::<StaleFrameError>())?;
    m.add_class::<PyShmArena>()?;
    m.add_class::<PySlotBuffer>()?;
    m.add_class::<PyFrameMeta>()?;
    Ok(())
}
