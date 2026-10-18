use anyhow::{bail, Context, Result};
use memmap2::{MmapMut, MmapOptions};
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// En-tête de 64 octets placé au début de CHAQUE slot dans /dev/shm
#[repr(C, align(64))]
pub struct SlotHeader {
    pub ref_count: AtomicU32, // 0 = libre, >0 = en cours de lecture dans le pipe
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub frame_id: AtomicU64,
    pub timestamp_ns: u64,
    _padding: [u8; 32],       // Complète jusqu'à 64 octets (alignement cache line)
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

    /// Crée et pré-alloue le Ring Buffer dans /dev/shm (appelé par vpipe-source)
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
            .with_context(|| format!("Impossible de créer {:?}", path))?;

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

    /// Ouvre un Ring Buffer existant (appelé une seule fois par chaque plugin)
    pub fn open(name: &str, num_slots: usize, frame_bytes: usize) -> Result<Self> {
        let slot_stride = std::mem::size_of::<SlotHeader>() + frame_bytes;
        let path = Self::shm_path(name);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("Impossible d'ouvrir {:?}", path))?;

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

    /// Trouve un slot avec ref_count == 0 et le verrouille avec ref_count = 1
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

    /// Utilisé par vpipe-tee (MIMO) pour ajouter des lecteurs parallèles
    pub fn retain_slot(&self, slot_id: usize, extra_refs: u32) {
        self.header(slot_id).ref_count.fetch_add(extra_refs, Ordering::AcqRel);
    }

    /// Utilisé par vpipe-sink ou vpipe-join quand une branche a terminé
    pub fn release_slot(&self, slot_id: usize) -> Result<u32> {
        let prev = self.header(slot_id).ref_count.fetch_sub(1, Ordering::AcqRel);
        if prev == 0 {
            bail!("Double free détecté sur le slot {}", slot_id);
        }
        Ok(prev - 1)
    }
}