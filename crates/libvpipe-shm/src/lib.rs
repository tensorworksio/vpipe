use anyhow::{bail, Context, Result};
use memmap2::{MmapMut, MmapOptions};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
compile_error!("vpipe supports Linux and macOS only");

/// Environment variable that overrides the directory holding the arenas. Every stage
/// of a pipeline must see the same value.
pub const SHM_DIR_ENV: &str = "VPIPE_SHM_DIR";

/// Directory holding the arena files: `$VPIPE_SHM_DIR` if set, else `/dev/shm` (tmpfs)
/// on Linux and the per-user `$TMPDIR` on macOS, which has no `/dev/shm`. Both are
/// regular files that every stage maps with `MAP_SHARED`.
pub fn shm_dir() -> PathBuf {
    match std::env::var_os(SHM_DIR_ENV) {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ if cfg!(target_os = "linux") => PathBuf::from("/dev/shm"),
        _ => std::env::temp_dir(),
    }
}

/// Path of the arena file `name`. A leading `/` (POSIX style) is stripped, so
/// `"/vpipe_cam1"` and `"vpipe_cam1"` name the same arena.
pub fn shm_path(name: &str) -> PathBuf {
    shm_dir().join(name.trim_start_matches('/'))
}

/// Reserves `len` bytes of storage for an empty `file`, so a full disk or tmpfs fails
/// here instead of with `SIGBUS` on the first write to a page.
#[cfg(target_os = "linux")]
fn preallocate(file: &File, len: libc::off_t) -> std::io::Result<()> {
    match unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, len) } {
        0 => Ok(()),
        errno => Err(std::io::Error::from_raw_os_error(errno)),
    }
}

/// macOS has no `posix_fallocate`: `F_PREALLOCATE` reserves the blocks instead
#[cfg(target_os = "macos")]
fn preallocate(file: &File, len: libc::off_t) -> std::io::Result<()> {
    let mut store = libc::fstore_t {
        fst_flags: libc::F_ALLOCATEALL,
        fst_posmode: libc::F_PEOFPOSMODE,
        fst_offset: 0,
        fst_length: len,
        fst_bytesalloc: 0,
    };
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut store) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// 64-byte header placed at the start of EVERY slot of an arena.
/// Every field is atomic because several processes share it through `&SlotHeader`.
#[repr(C, align(64))]
pub struct SlotHeader {
    pub ref_count: AtomicU32, // 0 = free, >0 = in flight in the pipeline
    pub width: AtomicU32,
    pub height: AtomicU32,
    pub channels: AtomicU32,
    pub frame_id: AtomicU64,
    pub timestamp_ns: AtomicU64,
    _padding: [u8; 32], // Pads up to 64 bytes (cache-line alignment)
}

/// Frame description stored in a `SlotHeader` by the source
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameMeta {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub frame_id: u64,
    pub timestamp_ns: u64,
}

/// Header size and slot alignment: one cache line
const SLOT_ALIGN: usize = std::mem::size_of::<SlotHeader>();

/// Bytes from one slot to the next: header + pixels, rounded up to a whole cache line
/// so that every `SlotHeader` (and its atomics) stays 64-byte aligned
pub fn slot_stride(frame_bytes: usize) -> usize {
    (SLOT_ALIGN + frame_bytes).next_multiple_of(SLOT_ALIGN)
}

/// Returned (inside `anyhow::Error`) when a slot id doesn't exist in the arena
#[derive(Debug)]
pub struct SlotOutOfRange {
    pub shm_name: String,
    pub slot_id: usize,
    pub num_slots: usize,
}

impl std::fmt::Display for SlotOutOfRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Slot {} is out of range (arena {} has {} slots)",
            self.slot_id, self.shm_name, self.num_slots
        )
    }
}

impl std::error::Error for SlotOutOfRange {}

/// `frame_id` of a slot that holds no frame: from `acquire_free_slot` until the
/// source's `write_frame_meta`, while the pixels are being written. Never a real id.
pub const NO_FRAME: u64 = u64::MAX;

/// Returned (inside `anyhow::Error`) by `check_frame` when a slot no longer holds the
/// frame of a line. Its slot was free at some point, so the line holds no reference
/// to it: the stages must neither read its pixels nor release or retain it.
#[derive(Debug)]
pub struct StaleFrame {
    pub shm_name: String,
    pub slot_id: usize,
    /// The line's `frame_id`
    pub expected: u64,
    /// The slot header's, `None` while the slot is being refilled
    pub found: Option<u64>,
}

impl std::fmt::Display for StaleFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.found {
            Some(found) => write!(
                f,
                "Slot {} of {} holds frame #{}, not #{}: the slot was released and refilled",
                self.slot_id, self.shm_name, found, self.expected
            ),
            None => write!(
                f,
                "Slot {} of {} is being refilled, it no longer holds frame #{}",
                self.slot_id, self.shm_name, self.expected
            ),
        }
    }
}

impl std::error::Error for StaleFrame {}

/// Identifies a vpipe arena file: the first 8 bytes of `shm_path(name)`
pub const ARENA_MAGIC: [u8; 8] = *b"VPIPESHM";

/// Version of the binary layout (`ArenaHeader` + `SlotHeader` + slot stride).
/// Bump it on any layout change: `open()` refuses arenas with another version.
pub const LAYOUT_VERSION: u32 = 1;

/// Version of the JSONL protocol (`vpipe_version` field) that matches this layout
pub const VPIPE_VERSION: &str = "1.1";

/// 64-byte superblock at offset 0 of the arena. Written once by `create()`, read-only
/// afterwards. It lets readers find the layout without trusting the JSON lines.
#[repr(C, align(64))]
pub struct ArenaHeader {
    pub magic: [u8; 8],
    pub layout_version: u32,
    _reserved: u32,
    pub num_slots: u64,
    pub frame_bytes: u64,
    pub slot_stride: u64,
    _padding: [u8; 24], // Pads up to 64 bytes
}

/// Offset of slot 0: the slots start right after the `ArenaHeader`
const SLOTS_OFFSET: usize = std::mem::size_of::<ArenaHeader>();

pub struct ShmArena {
    shm_name: String,
    num_slots: usize,
    frame_bytes: usize,
    slot_stride: usize,
    mmap: MmapMut,
}

impl ShmArena {
    /// Total file size of an arena, or `None` on overflow
    fn arena_size(num_slots: usize, slot_stride: usize) -> Option<usize> {
        num_slots
            .checked_mul(slot_stride)?
            .checked_add(SLOTS_OFFSET)
    }

    /// Creates and pre-allocates the ring buffer in `shm_dir()`. An existing file with
    /// the same name is truncated and replaced.
    pub fn create(name: &str, num_slots: usize, frame_bytes: usize) -> Result<Self> {
        Self::create_impl(name, num_slots, frame_bytes, false)
    }

    /// Like `create`, but fails if the arena file already exists, so a running
    /// pipeline's arena is never overwritten (called by vpipe-source)
    pub fn create_new(name: &str, num_slots: usize, frame_bytes: usize) -> Result<Self> {
        Self::create_impl(name, num_slots, frame_bytes, true)
    }

    fn create_impl(
        name: &str,
        num_slots: usize,
        frame_bytes: usize,
        exclusive: bool,
    ) -> Result<Self> {
        if num_slots == 0 {
            bail!("An arena needs at least one slot");
        }
        let slot_stride = slot_stride(frame_bytes);
        let total_size = Self::arena_size(num_slots, slot_stride)
            .with_context(|| format!("Arena {} is too large", name))?;
        let path = shm_path(name);

        let mut options = OpenOptions::new();
        options.read(true).write(true);
        if exclusive {
            options.create_new(true);
        } else {
            options.create(true).truncate(true);
        }
        let file = options
            .open(&path)
            .with_context(|| format!("Failed to create {:?}", path))?;

        if let Err(e) = Self::allocate(&file, total_size) {
            let _ = std::fs::remove_file(&path);
            return Err(e.context(format!(
                "Failed to allocate {} bytes for {:?}",
                total_size, path
            )));
        }
        let mut mmap = unsafe { MmapOptions::new().map_mut(&file)? };

        let header = ArenaHeader {
            magic: ARENA_MAGIC,
            layout_version: LAYOUT_VERSION,
            _reserved: 0,
            num_slots: num_slots as u64,
            frame_bytes: frame_bytes as u64,
            slot_stride: slot_stride as u64,
            _padding: [0; 24],
        };
        // The mapping is page-aligned, so offset 0 satisfies align(64)
        unsafe { std::ptr::write(mmap.as_mut_ptr() as *mut ArenaHeader, header) };

        Ok(Self {
            shm_name: name.to_string(),
            num_slots,
            frame_bytes,
            slot_stride,
            mmap,
        })
    }

    /// Reserves the whole arena now. A sparse file (`set_len` alone) would get its
    /// pages on first write instead, and a full disk or tmpfs would then kill the writer
    /// with SIGBUS rather than return an error here.
    fn allocate(file: &File, size: usize) -> Result<()> {
        preallocate(file, libc::off_t::try_from(size)?)?;
        file.set_len(size as u64)?;
        Ok(())
    }

    /// Opens an existing ring buffer (called once by each plugin). The layout is read
    /// from the arena's own `ArenaHeader` and checked against the file size.
    pub fn open(name: &str) -> Result<Self> {
        let path = shm_path(name);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("Failed to open {:?}", path))?;

        let file_size = file.metadata()?.len() as usize;
        if file_size < SLOTS_OFFSET {
            bail!("{:?} is too small to be a vpipe arena", path);
        }
        let mmap = unsafe { MmapOptions::new().map_mut(&file)? };
        let header = unsafe { &*(mmap.as_ptr() as *const ArenaHeader) };

        if header.magic != ARENA_MAGIC {
            bail!("{:?} is not a vpipe arena (bad magic)", path);
        }
        if header.layout_version != LAYOUT_VERSION {
            bail!(
                "{:?} uses layout version {}, this build expects {}: rebuild every stage",
                path,
                header.layout_version,
                LAYOUT_VERSION
            );
        }
        let num_slots = usize::try_from(header.num_slots)?;
        let frame_bytes = usize::try_from(header.frame_bytes)?;
        let slot_stride = slot_stride(frame_bytes);
        if num_slots == 0 || header.slot_stride != slot_stride as u64 {
            bail!("{:?} has a corrupted arena header", path);
        }
        if Self::arena_size(num_slots, slot_stride) != Some(file_size) {
            bail!(
                "{:?} is {} bytes, but its header describes {} slots of {} bytes",
                path,
                file_size,
                num_slots,
                slot_stride
            );
        }

        Ok(Self {
            shm_name: name.to_string(),
            num_slots,
            frame_bytes,
            slot_stride,
            mmap,
        })
    }

    pub fn shm_name(&self) -> &str {
        &self.shm_name
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    /// Fails when `slot_id` is outside the arena (it usually comes from untrusted JSON)
    #[inline]
    fn check_slot(&self, slot_id: usize) -> Result<()> {
        if slot_id >= self.num_slots {
            bail!(SlotOutOfRange {
                shm_name: self.shm_name.clone(),
                slot_id,
                num_slots: self.num_slots,
            });
        }
        Ok(())
    }

    /// Caller guarantees `slot_id < num_slots`
    #[inline]
    fn header_unchecked(&self, slot_id: usize) -> &SlotHeader {
        let offset = SLOTS_OFFSET + slot_id * self.slot_stride;
        unsafe { &*(self.mmap.as_ptr().add(offset) as *const SlotHeader) }
    }

    #[inline]
    pub fn header(&self, slot_id: usize) -> Result<&SlotHeader> {
        self.check_slot(slot_id)?;
        Ok(self.header_unchecked(slot_id))
    }

    /// Mutable view of a slot's pixels, for the source to write a frame into.
    ///
    /// # Safety
    /// The caller must own the slot exclusively: it acquired it (`ref_count` == 1) and
    /// hasn't published it on the pipe yet, and holds no other view of these pixels.
    // False positive for shared memory: the mapping is mutated by other processes
    // through &self anyway, and exclusivity is this unsafe fn's contract (see above)
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn payload_mut(&self, slot_id: usize) -> Result<&mut [u8]> {
        let ptr = self.payload_ptr(slot_id)?;
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, self.frame_bytes) })
    }

    #[inline]
    pub fn payload_ptr(&self, slot_id: usize) -> Result<*mut u8> {
        self.check_slot(slot_id)?;
        let offset = SLOTS_OFFSET + slot_id * self.slot_stride + SLOT_ALIGN;
        Ok(unsafe { self.mmap.as_ptr().add(offset) as *mut u8 })
    }

    /// Removes the arena file (called by the source on exit). Existing mappings,
    /// in this process and others, stay valid. Later `open()` calls fail.
    pub fn unlink(&self) -> Result<()> {
        let path = shm_path(&self.shm_name);
        std::fs::remove_file(&path).with_context(|| format!("Failed to remove {:?}", path))
    }

    /// Current number of references to a slot (0 = free)
    pub fn ref_count(&self, slot_id: usize) -> Result<u32> {
        Ok(self.header(slot_id)?.ref_count.load(Ordering::Acquire))
    }

    /// Describes the frame held by a slot (called by the source after writing the
    /// pixels, before emitting the JSON line). The slot must be acquired and the
    /// frame must fill it exactly.
    pub fn write_frame_meta(&self, slot_id: usize, meta: &FrameMeta) -> Result<()> {
        let hdr = self.header(slot_id)?;
        if hdr.ref_count.load(Ordering::Acquire) == 0 {
            bail!(
                "Slot {} is free: acquire it before writing its header",
                slot_id
            );
        }
        let bytes = (meta.width as usize)
            .checked_mul(meta.height as usize)
            .and_then(|n| n.checked_mul(meta.channels as usize));
        if bytes != Some(self.frame_bytes) {
            bail!(
                "A {}x{}x{} frame doesn't fill the {} bytes of a slot",
                meta.width,
                meta.height,
                meta.channels,
                self.frame_bytes
            );
        }
        hdr.width.store(meta.width, Ordering::Release);
        hdr.height.store(meta.height, Ordering::Release);
        hdr.channels.store(meta.channels, Ordering::Release);
        hdr.frame_id.store(meta.frame_id, Ordering::Release);
        hdr.timestamp_ns.store(meta.timestamp_ns, Ordering::Release);
        Ok(())
    }

    /// Reads the frame description written by `write_frame_meta`
    pub fn frame_meta(&self, slot_id: usize) -> Result<FrameMeta> {
        let hdr = self.header(slot_id)?;
        Ok(FrameMeta {
            width: hdr.width.load(Ordering::Acquire),
            height: hdr.height.load(Ordering::Acquire),
            channels: hdr.channels.load(Ordering::Acquire),
            frame_id: hdr.frame_id.load(Ordering::Acquire),
            timestamp_ns: hdr.timestamp_ns.load(Ordering::Acquire),
        })
    }

    /// Checks that a slot still holds frame `frame_id`, the one of the line that points
    /// at it. Call it before reading the pixels, and again after: a refill that
    /// overlapped the read is then seen (the source clears `frame_id` before writing
    /// any pixel, see `acquire_free_slot`). Fails with `StaleFrame`.
    pub fn check_frame(&self, slot_id: usize, frame_id: u64) -> Result<()> {
        let hdr = self.header(slot_id)?;
        // Pairs with the fence of acquire_free_slot: if the pixels read before this
        // call came from a refill, the cleared frame_id is visible here
        fence(Ordering::Acquire);
        let found = hdr.frame_id.load(Ordering::Acquire);
        if found != frame_id {
            bail!(StaleFrame {
                shm_name: self.shm_name.clone(),
                slot_id,
                expected: frame_id,
                found: (found != NO_FRAME).then_some(found),
            });
        }
        Ok(())
    }

    /// Finds a slot with ref_count == 0 and claims it by setting ref_count = 1. Its
    /// header then holds no frame (`NO_FRAME`, `timestamp_ns` 0) until
    /// `write_frame_meta`, so `check_frame` sees that its pixels are being rewritten.
    pub fn acquire_free_slot(&self, start_hint: usize) -> Option<usize> {
        for i in 0..self.num_slots {
            let slot_id = (start_hint + i) % self.num_slots;
            let hdr = self.header_unchecked(slot_id);
            if hdr
                .ref_count
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                hdr.frame_id.store(NO_FRAME, Ordering::Relaxed);
                hdr.timestamp_ns.store(0, Ordering::Relaxed);
                // The pixel writes that follow can't be seen before the cleared header
                fence(Ordering::Release);
                return Some(slot_id);
            }
        }
        None
    }

    /// Used by vpipe-tee to give each branch its own reference. The caller must hold
    /// a reference: a free slot is refused, since the source may be refilling it
    pub fn retain_slot(&self, slot_id: usize, extra_refs: u32) -> Result<()> {
        match self
            .header(slot_id)?
            .ref_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                if n == 0 {
                    None
                } else {
                    n.checked_add(extra_refs)
                }
            }) {
            Ok(_) => Ok(()),
            Err(0) => bail!("Retain of free slot {}", slot_id),
            Err(n) => bail!(
                "Retain overflow on slot {}: {} + {} references",
                slot_id,
                n,
                extra_refs
            ),
        }
    }

    /// Used by vpipe-sink, and by a stage that drops a line
    pub fn release_slot(&self, slot_id: usize) -> Result<u32> {
        // Never decrements below 0: a double free must not wrap ref_count to u32::MAX
        match self
            .header(slot_id)?
            .ref_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
        {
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

    /// Removes the test arena file when dropped, even if the test panics
    struct ShmGuard(String);

    impl ShmGuard {
        fn new(test: &str) -> Self {
            Self(format!("/vpipe_test_{}_{}", test, std::process::id()))
        }
    }

    impl Drop for ShmGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(shm_path(&self.0));
        }
    }

    /// Overwrites `bytes` at `offset` in the arena file, to simulate corruption
    fn poke(guard: &ShmGuard, offset: u64, bytes: &[u8]) {
        use std::os::unix::fs::FileExt;
        let file = OpenOptions::new()
            .write(true)
            .open(shm_path(&guard.0))
            .unwrap();
        file.write_all_at(bytes, offset).unwrap();
    }

    #[test]
    fn slot_header_is_one_cache_line() {
        assert_eq!(std::mem::size_of::<SlotHeader>(), 64);
        assert_eq!(std::mem::align_of::<SlotHeader>(), 64);
    }

    #[test]
    fn arena_header_is_one_cache_line() {
        assert_eq!(std::mem::size_of::<ArenaHeader>(), 64);
        assert_eq!(std::mem::align_of::<ArenaHeader>(), 64);
    }

    #[test]
    fn shm_path_strips_leading_slash() {
        assert_eq!(shm_path("/cam1"), shm_dir().join("cam1"));
        assert_eq!(shm_path("cam1"), shm_dir().join("cam1"));
    }

    #[test]
    fn shm_dir_defaults_to_the_platform_directory() {
        if std::env::var_os(SHM_DIR_ENV).is_none() {
            let expected = if cfg!(target_os = "linux") {
                PathBuf::from("/dev/shm")
            } else {
                std::env::temp_dir()
            };
            assert_eq!(shm_dir(), expected);
        }
        assert!(shm_dir().is_dir());
    }

    #[test]
    fn create_sizes_the_arena() {
        let guard = ShmGuard::new("create_sizes");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        assert_eq!(arena.slot_stride(), 64 + FRAME_BYTES);
        let len = std::fs::metadata(shm_path(&guard.0)).unwrap().len();
        assert_eq!(len as usize, 64 + NUM_SLOTS * arena.slot_stride());
        for slot_id in 0..NUM_SLOTS {
            assert_eq!(arena.ref_count(slot_id).unwrap(), 0);
        }
    }

    #[test]
    fn slot_stride_is_rounded_up_to_a_cache_line() {
        assert_eq!(slot_stride(0), 64);
        assert_eq!(slot_stride(1), 128);
        assert_eq!(slot_stride(64), 128);
        assert_eq!(slot_stride(65), 192);
        assert_eq!(slot_stride(1920 * 1080 * 3), 64 + 1920 * 1080 * 3);
    }

    #[test]
    fn headers_stay_aligned_for_odd_frame_sizes() {
        let guard = ShmGuard::new("odd_frame_size");
        let frame_bytes = 7 * 5 * 3; // 105 bytes, not a multiple of 64
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, frame_bytes).unwrap();

        assert_eq!(arena.slot_stride(), 192);
        for slot_id in 0..NUM_SLOTS {
            let header_addr = arena.header(slot_id).unwrap() as *const SlotHeader as usize;
            assert_eq!(header_addr % 64, 0);
            arena.acquire_free_slot(slot_id).unwrap();
            assert_eq!(arena.release_slot(slot_id).unwrap(), 0);
        }
    }

    #[test]
    fn open_missing_arena_fails() {
        let guard = ShmGuard::new("open_missing");
        assert!(ShmArena::open(&guard.0).is_err());
    }

    #[test]
    fn create_new_refuses_an_existing_arena() {
        let guard = ShmGuard::new("create_new");
        let first = ShmArena::create_new(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let slot_id = first.acquire_free_slot(0).unwrap();

        let err = ShmArena::create_new(&guard.0, NUM_SLOTS, FRAME_BYTES)
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains("File exists"), "{err:#}");
        // The running arena is untouched
        assert_eq!(first.ref_count(slot_id).unwrap(), 1);
        assert_eq!(ShmArena::open(&guard.0).unwrap().num_slots(), NUM_SLOTS);
    }

    #[test]
    fn create_reserves_the_whole_arena() {
        use std::os::unix::fs::MetadataExt;
        let guard = ShmGuard::new("allocated");
        ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let meta = std::fs::metadata(shm_path(&guard.0)).unwrap();
        // st_blocks counts 512-byte blocks actually allocated: not a sparse file
        assert!(meta.blocks() * 512 >= meta.len());
    }

    #[test]
    fn payload_mut_writes_are_visible_to_readers() {
        let guard = ShmGuard::new("payload_mut");
        let source = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let reader = ShmArena::open(&guard.0).unwrap();

        let slot_id = source.acquire_free_slot(0).unwrap();
        let pixels = unsafe { source.payload_mut(slot_id).unwrap() };
        assert_eq!(pixels.len(), FRAME_BYTES);
        pixels.fill(0x7f);

        let read = unsafe {
            std::slice::from_raw_parts(reader.payload_ptr(slot_id).unwrap(), FRAME_BYTES)
        };
        assert!(read.iter().all(|&p| p == 0x7f));
        assert!(unsafe { source.payload_mut(NUM_SLOTS) }.is_err());
    }

    #[test]
    fn create_rejects_zero_slots() {
        let guard = ShmGuard::new("zero_slots");
        assert!(ShmArena::create(&guard.0, 0, FRAME_BYTES).is_err());
    }

    #[test]
    fn open_reads_the_layout_from_the_arena_header() {
        let guard = ShmGuard::new("open_layout");
        let frame_bytes = 7 * 5 * 3;
        ShmArena::create(&guard.0, NUM_SLOTS, frame_bytes).unwrap();

        let arena = ShmArena::open(&guard.0).unwrap();
        assert_eq!(arena.shm_name(), guard.0);
        assert_eq!(arena.num_slots(), NUM_SLOTS);
        assert_eq!(arena.frame_bytes(), frame_bytes);
        assert_eq!(arena.slot_stride(), slot_stride(frame_bytes));
    }

    #[test]
    fn open_rejects_a_file_that_is_not_an_arena() {
        let guard = ShmGuard::new("not_an_arena");
        std::fs::write(shm_path(&guard.0), [0u8; 4096]).unwrap();
        let err = ShmArena::open(&guard.0).err().unwrap();
        assert!(err.to_string().contains("bad magic"), "{err}");
    }

    #[test]
    fn open_rejects_a_file_smaller_than_the_header() {
        let guard = ShmGuard::new("too_small");
        std::fs::write(shm_path(&guard.0), b"VPIPESHM").unwrap();
        let err = ShmArena::open(&guard.0).err().unwrap();
        assert!(err.to_string().contains("too small"), "{err}");
    }

    #[test]
    fn open_rejects_another_layout_version() {
        let guard = ShmGuard::new("bad_version");
        ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        poke(&guard, 8, &(LAYOUT_VERSION + 1).to_ne_bytes());
        let err = ShmArena::open(&guard.0).err().unwrap();
        assert!(err.to_string().contains("layout version"), "{err}");
    }

    #[test]
    fn open_rejects_a_header_that_does_not_match_the_file_size() {
        let guard = ShmGuard::new("bad_num_slots");
        ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        // num_slots is at offset 16: claim more slots than the file holds
        poke(&guard, 16, &(NUM_SLOTS as u64 * 2).to_ne_bytes());
        let err = ShmArena::open(&guard.0).err().unwrap();
        assert!(err.to_string().contains("header describes"), "{err}");
    }

    #[test]
    fn open_rejects_a_truncated_arena() {
        let guard = ShmGuard::new("truncated");
        ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let file = OpenOptions::new()
            .write(true)
            .open(shm_path(&guard.0))
            .unwrap();
        file.set_len(1000).unwrap();
        assert!(ShmArena::open(&guard.0).is_err());
    }

    #[test]
    fn payload_follows_its_header() {
        let guard = ShmGuard::new("payload_offsets");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        for slot_id in 0..NUM_SLOTS {
            let header_addr = arena.header(slot_id).unwrap() as *const SlotHeader as usize;
            let payload_addr = arena.payload_ptr(slot_id).unwrap() as usize;
            assert_eq!(header_addr % 64, 0);
            assert_eq!(payload_addr - header_addr, 64);
        }
    }

    #[test]
    fn writes_are_shared_between_mappings() {
        let guard = ShmGuard::new("shared_mappings");
        let source = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let reader = ShmArena::open(&guard.0).unwrap();

        let slot_id = source.acquire_free_slot(0).unwrap();
        unsafe { std::ptr::write_bytes(source.payload_ptr(slot_id).unwrap(), 0xAB, FRAME_BYTES) };

        let pixels = unsafe {
            std::slice::from_raw_parts(reader.payload_ptr(slot_id).unwrap(), FRAME_BYTES)
        };
        assert!(pixels.iter().all(|&p| p == 0xAB));
        assert_eq!(reader.ref_count(slot_id).unwrap(), 1);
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
        arena.retain_slot(slot_id, 2).unwrap();
        assert_eq!(arena.ref_count(slot_id).unwrap(), 3);

        assert_eq!(arena.release_slot(slot_id).unwrap(), 2);
        assert_eq!(arena.release_slot(slot_id).unwrap(), 1);
        assert_eq!(arena.release_slot(slot_id).unwrap(), 0);
    }

    #[test]
    fn retaining_a_free_slot_is_refused() {
        let guard = ShmGuard::new("retain_free");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let err = arena.retain_slot(0, 1).unwrap_err();
        assert!(err.to_string().contains("Retain of free slot 0"));
        assert_eq!(arena.ref_count(0).unwrap(), 0);
        assert_eq!(arena.acquire_free_slot(0), Some(0));
    }

    #[test]
    fn retain_never_wraps_ref_count() {
        let guard = ShmGuard::new("retain_overflow");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let slot_id = arena.acquire_free_slot(0).unwrap();
        let err = arena.retain_slot(slot_id, u32::MAX).unwrap_err();
        assert!(err.to_string().contains("Retain overflow"));
        assert_eq!(arena.ref_count(slot_id).unwrap(), 1);
    }

    #[test]
    fn double_free_is_detected() {
        let guard = ShmGuard::new("double_free");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        let slot_id = arena.acquire_free_slot(0).unwrap();
        arena.release_slot(slot_id).unwrap();
        let err = arena.release_slot(slot_id).unwrap_err();
        assert!(err.to_string().contains("Double free"));
        assert_eq!(arena.ref_count(slot_id).unwrap(), 0);
        assert_eq!(arena.acquire_free_slot(slot_id), Some(slot_id));
    }

    #[test]
    fn out_of_range_slots_are_rejected() {
        let guard = ShmGuard::new("out_of_range");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

        for slot_id in [NUM_SLOTS, NUM_SLOTS + 1, usize::MAX] {
            let err = arena.header(slot_id).err().unwrap();
            assert!(err.is::<SlotOutOfRange>());
            assert!(err.to_string().contains("out of range"));
            assert!(arena.payload_ptr(slot_id).is_err());
            assert!(arena.retain_slot(slot_id, 1).is_err());
            assert!(arena.release_slot(slot_id).is_err());
        }
        assert!(arena.header(NUM_SLOTS - 1).is_ok());
    }

    const META: FrameMeta = FrameMeta {
        width: W as u32,
        height: H as u32,
        channels: C as u32,
        frame_id: 42,
        timestamp_ns: 1_729_248_000_123_456,
    };

    /// The header of a slot just acquired: no frame yet
    const NO_META: FrameMeta = FrameMeta {
        width: 0,
        height: 0,
        channels: 0,
        frame_id: NO_FRAME,
        timestamp_ns: 0,
    };

    #[test]
    fn frame_meta_is_shared_between_mappings() {
        let guard = ShmGuard::new("frame_meta");
        let source = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let reader = ShmArena::open(&guard.0).unwrap();

        assert_eq!(reader.frame_meta(0).unwrap(), FrameMeta::default());
        let slot_id = source.acquire_free_slot(0).unwrap();
        assert_eq!(reader.frame_meta(slot_id).unwrap(), NO_META);
        source.write_frame_meta(slot_id, &META).unwrap();
        assert_eq!(reader.frame_meta(slot_id).unwrap(), META);
    }

    #[test]
    fn frame_meta_needs_an_acquired_slot() {
        let guard = ShmGuard::new("frame_meta_free");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let err = arena.write_frame_meta(0, &META).unwrap_err();
        assert!(err.to_string().contains("is free"), "{err}");
    }

    #[test]
    fn frame_meta_must_fill_the_slot() {
        let guard = ShmGuard::new("frame_meta_size");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let slot_id = arena.acquire_free_slot(0).unwrap();

        for (width, height) in [(32, 64), (64, 128), (u32::MAX, u32::MAX)] {
            let meta = FrameMeta {
                width,
                height,
                ..META
            };
            let err = arena.write_frame_meta(slot_id, &meta).unwrap_err();
            assert!(err.to_string().contains("doesn't fill"), "{err}");
        }
        assert_eq!(arena.frame_meta(slot_id).unwrap(), NO_META);
        assert!(arena.write_frame_meta(NUM_SLOTS, &META).is_err());
    }

    /// The `StaleFrame` inside a `check_frame` error
    fn stale(result: Result<()>) -> StaleFrame {
        let err = result.unwrap_err();
        let message = err.to_string();
        let stale = err.downcast::<StaleFrame>().unwrap();
        assert_eq!(message, stale.to_string());
        stale
    }

    #[test]
    fn check_frame_accepts_the_frame_the_slot_holds() {
        let guard = ShmGuard::new("check_frame");
        let source = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let reader = ShmArena::open(&guard.0).unwrap();
        let slot_id = source.acquire_free_slot(0).unwrap();
        source.write_frame_meta(slot_id, &META).unwrap();

        reader.check_frame(slot_id, META.frame_id).unwrap();
        // Checking changes nothing: it can be done again, after reading the pixels
        reader.check_frame(slot_id, META.frame_id).unwrap();
        assert_eq!(reader.ref_count(slot_id).unwrap(), 1);
    }

    #[test]
    fn check_frame_refuses_a_slot_that_holds_another_frame() {
        let guard = ShmGuard::new("check_frame_other");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let slot_id = arena.acquire_free_slot(2).unwrap();
        arena.write_frame_meta(slot_id, &META).unwrap();

        let err = stale(arena.check_frame(slot_id, 3));
        assert_eq!((err.slot_id, err.expected, err.found), (2, 3, Some(42)));
        assert_eq!(
            err.to_string(),
            format!(
                "Slot 2 of {} holds frame #42, not #3: the slot was released and refilled",
                guard.0
            )
        );
    }

    #[test]
    fn check_frame_refuses_a_slot_being_refilled() {
        let guard = ShmGuard::new("check_frame_refill");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let slot_id = arena.acquire_free_slot(0).unwrap();
        arena.write_frame_meta(slot_id, &META).unwrap();
        arena.release_slot(slot_id).unwrap();
        // Until the source refills the slot, it still holds frame 42
        arena.check_frame(slot_id, META.frame_id).unwrap();

        // The source claims it again: its pixels are about to change
        assert_eq!(arena.acquire_free_slot(slot_id), Some(slot_id));
        let err = stale(arena.check_frame(slot_id, META.frame_id));
        assert_eq!(err.found, None);
        assert_eq!(
            err.to_string(),
            format!(
                "Slot 0 of {} is being refilled, it no longer holds frame #42",
                guard.0
            )
        );
        let cleared = arena.frame_meta(slot_id).unwrap();
        assert_eq!((cleared.frame_id, cleared.timestamp_ns), (NO_FRAME, 0));

        let next = FrameMeta {
            frame_id: 46,
            ..META
        };
        arena.write_frame_meta(slot_id, &next).unwrap();
        assert_eq!(stale(arena.check_frame(slot_id, 42)).found, Some(46));
        arena.check_frame(slot_id, 46).unwrap();
    }

    #[test]
    fn check_frame_rejects_out_of_range_slots() {
        let guard = ShmGuard::new("check_frame_range");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let err = arena.check_frame(NUM_SLOTS, 0).unwrap_err();
        assert!(err.is::<SlotOutOfRange>());
    }

    #[test]
    fn unlink_removes_the_file_but_keeps_mappings_valid() {
        let guard = ShmGuard::new("unlink");
        let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
        let reader = ShmArena::open(&guard.0).unwrap();
        let slot_id = arena.acquire_free_slot(0).unwrap();

        arena.unlink().unwrap();
        assert!(!shm_path(&guard.0).exists());
        assert!(ShmArena::open(&guard.0).is_err());
        assert!(arena.unlink().is_err());

        // Both mappings still share the (now anonymous) memory
        assert_eq!(reader.release_slot(slot_id).unwrap(), 0);
        assert_eq!(arena.ref_count(slot_id).unwrap(), 0);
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
