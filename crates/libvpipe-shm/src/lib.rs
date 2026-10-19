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
        // Never decrements below 0: a double free must not wrap ref_count to u32::MAX
        match self.header(slot_id).ref_count.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |n| n.checked_sub(1),
        ) {
            Ok(prev) => Ok(prev - 1),
            Err(_) => bail!("Double free detected on slot {}", slot_id),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 64;
    const C: usize = 3;
    const FRAME_BYTES: usize = W * H * C;
    const NUM_SLOTS: usize = 4;

    /// Removes the test arena from /dev/shm when dropped, even if the test panics
    struct ShmGuard(String);

    impl ShmGuard {
        fn new(test: &str) -> Self {
            Self(format!("/vpipe_test_{}_{}", test, std::process::id()))
        }
    }

    impl Drop for ShmGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(ShmArena::shm_path(&self.0));
        }
    }

    #[test]
    fn slot_header_is_one_cache_line() {
        assert_eq!(std::mem::size_of::<SlotHeader>(), 64);
        assert_eq!(std::mem::align_of::<SlotHeader>(), 64);
    }

    #[test]
    fn shm_path_strips_leading_slash() {
        assert_eq!(ShmArena::shm_path("/cam1"), PathBuf::from("/dev/shm/cam1"));
        assert_eq!(ShmArena::shm_path("cam1"), PathBuf::from("/dev/shm/cam1"));
    }

    #[test]
    fn create_sizes_the_arena() {
        let guard = ShmGuard::new("create_sizes");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        assert_eq!(arena.slot_stride, 64 + FRAME_BYTES);
        let len = std::fs::metadata(ShmArena::shm_path(&guard.0))
            .unwrap()
            .len();
        assert_eq!(len as usize, NUM_SLOTS * arena.slot_stride);
        for slot_id in 0..NUM_SLOTS {
            assert_eq!(arena.header(slot_id).ref_count.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn open_missing_arena_fails() {
        let guard = ShmGuard::new("open_missing");
        assert!(ShmArena::open(&guard.0, NUM_SLOTS, FRAME_BYTES).is_err());
    }

    #[test]
    fn payload_follows_its_header() {
        let guard = ShmGuard::new("payload_offsets");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        for slot_id in 0..NUM_SLOTS {
            let header_addr = arena.header(slot_id) as *const SlotHeader as usize;
            let payload_addr = arena.payload_ptr(slot_id) as usize;
            assert_eq!(header_addr % 64, 0);
            assert_eq!(payload_addr - header_addr, 64);
        }
    }

    #[test]
    fn writes_are_shared_between_mappings() {
        let guard = ShmGuard::new("shared_mappings");
        let source = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let reader = ShmArena::open(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let slot_id = source.acquire_free_slot(0).unwrap();
        unsafe { std::ptr::write_bytes(source.payload_ptr(slot_id), 0xAB, FRAME_BYTES) };

        let pixels =
            unsafe { std::slice::from_raw_parts(reader.payload_ptr(slot_id), FRAME_BYTES) };
        assert!(pixels.iter().all(|&p| p == 0xAB));
        assert_eq!(reader.header(slot_id).ref_count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn acquire_starts_at_hint_and_wraps_around() {
        let guard = ShmGuard::new("acquire_wrap");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        assert_eq!(arena.acquire_free_slot(2), Some(2));
        assert_eq!(arena.acquire_free_slot(2), Some(3));
        assert_eq!(arena.acquire_free_slot(2), Some(0));
        assert_eq!(arena.acquire_free_slot(2), Some(1));
        assert_eq!(arena.acquire_free_slot(2), None);
    }

    #[test]
    fn released_slot_can_be_acquired_again() {
        let guard = ShmGuard::new("reacquire");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        for _ in 0..NUM_SLOTS {
            arena.acquire_free_slot(0).unwrap();
        }
        assert_eq!(arena.acquire_free_slot(0), None);
        assert_eq!(arena.release_slot(1).unwrap(), 0);
        assert_eq!(arena.acquire_free_slot(0), Some(1));
    }

    #[test]
    fn retain_and_release_balance() {
        let guard = ShmGuard::new("retain_release");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let slot_id = arena.acquire_free_slot(0).unwrap();
        arena.retain_slot(slot_id, 2);
        assert_eq!(arena.header(slot_id).ref_count.load(Ordering::Acquire), 3);

        assert_eq!(arena.release_slot(slot_id).unwrap(), 2);
        assert_eq!(arena.release_slot(slot_id).unwrap(), 1);
        assert_eq!(arena.release_slot(slot_id).unwrap(), 0);
    }

    #[test]
    fn double_free_is_detected() {
        let guard = ShmGuard::new("double_free");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let slot_id = arena.acquire_free_slot(0).unwrap();
        arena.release_slot(slot_id).unwrap();
        let err = arena.release_slot(slot_id).unwrap_err();
        assert!(err.to_string().contains("Double free"));
        assert_eq!(arena.header(slot_id).ref_count.load(Ordering::Acquire), 0);
        assert_eq!(arena.acquire_free_slot(slot_id), Some(slot_id));
    }

    #[test]
    fn concurrent_acquires_never_share_a_slot() {
        let guard = ShmGuard::new("concurrent_acquire");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let arena = &arena;
        let mut claimed: Vec<usize> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..NUM_SLOTS * 2)
                .map(|i| s.spawn(move || arena.acquire_free_slot(i)))
                .collect();
            handles
                .into_iter()
                .filter_map(|h| h.join().unwrap())
                .collect()
        });
        claimed.sort_unstable();
        assert_eq!(claimed, (0..NUM_SLOTS).collect::<Vec<_>>());
    }
}
