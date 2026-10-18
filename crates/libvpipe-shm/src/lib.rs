use anyhow::{bail, Context, Result};
use memmap2::{MmapMut, MmapOptions};
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// 64-byte header placed at the start of EVERY slot in /dev/shm
#[repr(C, align(64))]
pub struct SlotHeader {
    pub ref_count: AtomicU32, // 0 = free, >0 = in flight in the pipeline
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub frame_id: AtomicU64,
    pub timestamp_ns: u64,
    _padding: [u8; 32], // Pads up to 64 bytes (cache-line alignment)
}

pub struct ShmArena {
    pub shm_name: String,
    pub num_slots: usize,
    pub frame_bytes: usize,
    pub slot_stride: usize,
    mmap: MmapMut,
}

impl ShmArena {
    fn shm_path(name: &str) -> PathBuf {
        let clean = name.trim_start_matches('/');
        PathBuf::from(format!("/dev/shm/{}", clean))
    }

    /// Creates and pre-allocates the ring buffer in /dev/shm (called by vpipe-source)
    pub fn create(name: &str, num_slots: usize, frame_bytes: usize) -> Result<Self> {
        let slot_stride = std::mem::size_of::<SlotHeader>() + frame_bytes;
        let total_size = num_slots * slot_stride;
        let path = Self::shm_path(name);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("Failed to create {:?}", path))?;

        file.set_len(total_size as u64)?;
        let mmap = unsafe { MmapOptions::new().map_mut(&file)? };

        Ok(Self {
            shm_name: name.to_string(),
            num_slots,
            frame_bytes,
            slot_stride,
            mmap,
        })
    }

    /// Opens an existing ring buffer (called once by each plugin)
    pub fn open(name: &str, num_slots: usize, frame_bytes: usize) -> Result<Self> {
        let slot_stride = std::mem::size_of::<SlotHeader>() + frame_bytes;
        let path = Self::shm_path(name);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("Failed to open {:?}", path))?;

        let mmap = unsafe { MmapOptions::new().map_mut(&file)? };

        Ok(Self {
            shm_name: name.to_string(),
            num_slots,
            frame_bytes,
            slot_stride,
            mmap,
        })
    }

    #[inline]
    pub fn header(&self, slot_id: usize) -> &SlotHeader {
        let offset = slot_id * self.slot_stride;
        unsafe { &*(self.mmap.as_ptr().add(offset) as *const SlotHeader) }
    }

    #[inline]
    pub fn payload_ptr(&self, slot_id: usize) -> *mut u8 {
        let offset = slot_id * self.slot_stride + std::mem::size_of::<SlotHeader>();
        unsafe { self.mmap.as_ptr().add(offset) as *mut u8 }
    }

    /// Finds a slot with ref_count == 0 and claims it by setting ref_count = 1
    pub fn acquire_free_slot(&self, start_hint: usize) -> Option<usize> {
        for i in 0..self.num_slots {
            let slot_id = (start_hint + i) % self.num_slots;
            let hdr = self.header(slot_id);
            if hdr
                .ref_count
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Some(slot_id);
            }
        }
        None
    }

    /// Used by vpipe-tee (MIMO) to add parallel readers
    pub fn retain_slot(&self, slot_id: usize, extra_refs: u32) {
        self.header(slot_id)
            .ref_count
            .fetch_add(extra_refs, Ordering::AcqRel);
    }

    /// Used by vpipe-sink or vpipe-join when a branch is done
    pub fn release_slot(&self, slot_id: usize) -> Result<u32> {
        let prev = self
            .header(slot_id)
            .ref_count
            .fetch_sub(1, Ordering::AcqRel);
        if prev == 0 {
            bail!("Double free detected on slot {}", slot_id);
        }
        Ok(prev - 1)
    }
}
