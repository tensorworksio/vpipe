//! What `vpipe-view --out` writes to ffmpeg: a Matroska stream of raw RGB frames,
//! each with its time, so that a recording keeps the video's timing.
//!
//! Raw video on a pipe has no timestamps: ffmpeg would give each frame 1/fps, and a
//! recording of a stream with gaps (frames dropped by `--leaky` or `mpdecimate`)
//! would be shorter than the capture. This is the smallest Matroska stream ffmpeg
//! reads: an EBML header, a Segment of unknown size with its Info and one
//! uncompressed video track, then a Cluster per frame, which holds the frame's time
//! and the frame in a SimpleBlock. Every size is written on 8 bytes.

/// Timestamps are in milliseconds (the `TimestampScale`, in nanoseconds), like the
/// files ffmpeg writes: a time base that every encoder accepts
const TIMESTAMP_SCALE_NS: u64 = 1_000_000;

// The element IDs of the Matroska specification (RFC 9559)
const EBML: &[u8] = &[0x1A, 0x45, 0xDF, 0xA3];
const EBML_VERSION: &[u8] = &[0x42, 0x86];
const EBML_READ_VERSION: &[u8] = &[0x42, 0xF7];
const EBML_MAX_ID_LENGTH: &[u8] = &[0x42, 0xF2];
const EBML_MAX_SIZE_LENGTH: &[u8] = &[0x42, 0xF3];
const DOC_TYPE: &[u8] = &[0x42, 0x82];
const DOC_TYPE_VERSION: &[u8] = &[0x42, 0x87];
const DOC_TYPE_READ_VERSION: &[u8] = &[0x42, 0x85];
const SEGMENT: &[u8] = &[0x18, 0x53, 0x80, 0x67];
const INFO: &[u8] = &[0x15, 0x49, 0xA9, 0x66];
const TIMESTAMP_SCALE: &[u8] = &[0x2A, 0xD7, 0xB1];
const TRACKS: &[u8] = &[0x16, 0x54, 0xAE, 0x6B];
const TRACK_ENTRY: &[u8] = &[0xAE];
const TRACK_NUMBER: &[u8] = &[0xD7];
const TRACK_UID: &[u8] = &[0x73, 0xC5];
const TRACK_TYPE: &[u8] = &[0x83];
const DEFAULT_DURATION: &[u8] = &[0x23, 0xE3, 0x83];
const CODEC_ID: &[u8] = &[0x86];
const VIDEO: &[u8] = &[0xE0];
const PIXEL_WIDTH: &[u8] = &[0xB0];
const PIXEL_HEIGHT: &[u8] = &[0xBA];
const COLOUR_SPACE: &[u8] = &[0x2E, 0xB5, 0x24];
const CLUSTER: &[u8] = &[0x1F, 0x43, 0xB6, 0x75];
const TIMESTAMP: &[u8] = &[0xE7];
const SIMPLE_BLOCK: &[u8] = &[0xA3];

/// A size of unknown length: the Segment goes on until the stream ends
const UNKNOWN_SIZE: [u8; 8] = [0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
/// Bytes of the size of every element, after its ID
const SIZE_BYTES: usize = 8;
/// A SimpleBlock's track number (1), relative timestamp (0) and flags (key frame)
const BLOCK_HEADER: [u8; 4] = [0x81, 0x00, 0x00, 0x80];

/// Appends an element's ID and the size of its content, on 8 bytes
fn start(out: &mut Vec<u8>, id: &[u8], content_bytes: usize) {
    out.extend_from_slice(id);
    let mut size = (content_bytes as u64).to_be_bytes();
    // The size's length marker: a first byte of 0x01 means 7 more bytes
    size[0] = 0x01;
    out.extend_from_slice(&size);
}

fn element(out: &mut Vec<u8>, id: &[u8], content: &[u8]) {
    start(out, id, content.len());
    out.extend_from_slice(content);
}

fn uint(out: &mut Vec<u8>, id: &[u8], value: u64) {
    element(out, id, &value.to_be_bytes());
}

fn with(build: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut content = Vec::new();
    build(&mut content);
    content
}

/// The start of the stream, before the first frame: the EBML header, and the
/// Segment with one `width` x `height` RGB24 video track. A frame lasts until the
/// next one, and the last one `frame_duration_ns`
pub fn header(width: usize, height: usize, frame_duration_ns: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let ebml = with(|e| {
        uint(e, EBML_VERSION, 1);
        uint(e, EBML_READ_VERSION, 1);
        uint(e, EBML_MAX_ID_LENGTH, 4);
        uint(e, EBML_MAX_SIZE_LENGTH, 8);
        element(e, DOC_TYPE, b"matroska");
        uint(e, DOC_TYPE_VERSION, 4);
        uint(e, DOC_TYPE_READ_VERSION, 2);
    });
    element(&mut out, EBML, &ebml);

    out.extend_from_slice(SEGMENT);
    out.extend_from_slice(&UNKNOWN_SIZE);
    let info = with(|i| uint(i, TIMESTAMP_SCALE, TIMESTAMP_SCALE_NS));
    element(&mut out, INFO, &info);
    let video = with(|v| {
        uint(v, PIXEL_WIDTH, width as u64);
        uint(v, PIXEL_HEIGHT, height as u64);
        // The FourCC of packed 24-bit RGB, which ffmpeg reads as rgb24
        element(v, COLOUR_SPACE, b"RGB\x18");
    });
    let track = with(|t| {
        uint(t, TRACK_NUMBER, 1);
        uint(t, TRACK_UID, 1);
        uint(t, TRACK_TYPE, 1); // video
        uint(t, DEFAULT_DURATION, frame_duration_ns);
        element(t, CODEC_ID, b"V_UNCOMPRESSED");
        element(t, VIDEO, &video);
    });
    let tracks = with(|t| element(t, TRACK_ENTRY, &track));
    element(&mut out, TRACKS, &tracks);
    out
}

/// What comes before the `frame_bytes` bytes of a frame shown at `time_ms`: a
/// Cluster with its timestamp, and the start of its SimpleBlock
pub fn frame_header(time_ms: u64, frame_bytes: usize) -> Vec<u8> {
    let timestamp_bytes = TIMESTAMP.len() + SIZE_BYTES + 8;
    let block_bytes = BLOCK_HEADER.len() + frame_bytes;
    let mut out = Vec::new();
    start(
        &mut out,
        CLUSTER,
        timestamp_bytes + SIMPLE_BLOCK.len() + SIZE_BYTES + block_bytes,
    );
    uint(&mut out, TIMESTAMP, time_ms);
    start(&mut out, SIMPLE_BLOCK, block_bytes);
    out.extend_from_slice(&BLOCK_HEADER);
    out
}

/// The time of each frame in a recording, in milliseconds from its first frame
pub struct Timeline {
    /// After a frame without `pts_ns`, the next one comes 1/fps later
    period_ns: u64,
    /// The `pts_ns` at the start of the recording
    start: Option<i128>,
    last_ns: Option<u64>,
    last_ms: Option<u64>,
}

impl Timeline {
    pub fn new(fps: f64) -> Self {
        Self {
            period_ns: (1e9 / fps).round().max(1.0) as u64,
            start: None,
            last_ns: None,
            last_ms: None,
        }
    }

    /// How long a frame without a next one lasts: 1/fps
    pub fn period_ns(&self) -> u64 {
        self.period_ns
    }

    /// The time of the next frame, whose line has this `pts_ns`. Times always grow,
    /// so that ffmpeg keeps every frame
    pub fn time_ms(&mut self, pts_ns: Option<u64>) -> u64 {
        let next = self.last_ns.map_or(0, |last| last + self.period_ns);
        let time = match pts_ns.map(i128::from) {
            // Like the frame before it, plus 1/fps
            None => next,
            Some(pts) => {
                let start = *self.start.get_or_insert(pts - i128::from(next));
                match u64::try_from(pts - start) {
                    Ok(time) if self.last_ns.is_none_or(|last| time > last) => time,
                    // The time went back (a source that restarted with the same name)
                    // or stood still: the frame comes 1/fps after the previous one,
                    // and the next ones follow it
                    _ => {
                        self.start = Some(pts - i128::from(next));
                        next
                    }
                }
            }
        };
        self.last_ns = Some(time);
        let ms = (time + 500_000) / 1_000_000;
        // Two frames less than a millisecond apart still get two times
        let ms = self.last_ms.map_or(ms, |last| ms.max(last + 1));
        self.last_ms = Some(ms);
        ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads an element at the start of `bytes`: its ID, its content, and what follows
    fn read(bytes: &[u8], id: &[u8]) -> (Vec<u8>, Vec<u8>) {
        assert!(
            bytes.starts_with(id),
            "expected {id:02X?}, got {bytes:02X?}"
        );
        let size = &bytes[id.len()..id.len() + 8];
        assert_eq!(size[0], 0x01, "an 8-byte size");
        let mut value = [0u8; 8];
        value[1..].copy_from_slice(&size[1..]);
        let content_start = id.len() + 8;
        let content_end = content_start + u64::from_be_bytes(value) as usize;
        (
            bytes[content_start..content_end].to_vec(),
            bytes[content_end..].to_vec(),
        )
    }

    fn read_uint(bytes: &[u8], id: &[u8]) -> (u64, Vec<u8>) {
        let (content, rest) = read(bytes, id);
        (u64::from_be_bytes(content.try_into().unwrap()), rest)
    }

    #[test]
    fn the_header_describes_one_rgb24_video_track() {
        let header = header(65, 47, 40_000_000);
        let (ebml, rest) = read(&header, EBML);
        assert!(ebml.windows(8).any(|w| w == b"matroska"));
        assert!(rest.starts_with(SEGMENT));
        let rest = &rest[SEGMENT.len()..];
        assert_eq!(rest[..8], UNKNOWN_SIZE);

        let (info, rest) = read(&rest[8..], INFO);
        assert_eq!(read_uint(&info, TIMESTAMP_SCALE).0, 1_000_000);
        let (tracks, rest) = read(&rest, TRACKS);
        assert!(rest.is_empty(), "the frames come next");
        let (track, _) = read(&tracks, TRACK_ENTRY);
        let (number, track) = read_uint(&track, TRACK_NUMBER);
        assert_eq!(number, 1);
        let (_, track) = read_uint(&track, TRACK_UID);
        let (kind, track) = read_uint(&track, TRACK_TYPE);
        assert_eq!(kind, 1, "video");
        let (duration, track) = read_uint(&track, DEFAULT_DURATION);
        assert_eq!(duration, 40_000_000);
        let (codec, track) = read(&track, CODEC_ID);
        assert_eq!(codec, b"V_UNCOMPRESSED");
        let (video, _) = read(&track, VIDEO);
        let (width, video) = read_uint(&video, PIXEL_WIDTH);
        let (height, video) = read_uint(&video, PIXEL_HEIGHT);
        assert_eq!((width, height), (65, 47));
        assert_eq!(read(&video, COLOUR_SPACE).0, b"RGB\x18");
    }

    #[test]
    fn a_frame_is_a_cluster_with_its_time_and_one_block() {
        let pixels = [7u8; 12];
        let mut bytes = frame_header(1234, pixels.len());
        bytes.extend_from_slice(&pixels);

        let (cluster, rest) = read(&bytes, CLUSTER);
        assert!(rest.is_empty(), "the cluster holds the whole frame");
        let (time, cluster) = read_uint(&cluster, TIMESTAMP);
        assert_eq!(time, 1234);
        let (block, rest) = read(&cluster, SIMPLE_BLOCK);
        assert!(rest.is_empty());
        assert_eq!(block[..4], BLOCK_HEADER);
        assert_eq!(block[4..], pixels);
    }

    #[test]
    fn frames_are_timed_from_the_first_one() {
        let mut timeline = Timeline::new(25.0);
        let ms = |ms: u64| Some(ms * 1_000_000 + 500);
        assert_eq!(timeline.time_ms(ms(2000)), 0);
        assert_eq!(timeline.time_ms(ms(2040)), 40);
        // A gap stays a gap
        assert_eq!(timeline.time_ms(ms(5000)), 3000);
        // A frame without pts_ns comes 1/fps after the previous one
        assert_eq!(timeline.time_ms(None), 3040);
        assert_eq!(timeline.time_ms(ms(5120)), 3120);
    }

    #[test]
    fn lines_without_pts_ns_come_one_period_apart() {
        let mut timeline = Timeline::new(30.0);
        let times: Vec<u64> = (0..4).map(|_| timeline.time_ms(None)).collect();
        assert_eq!(times, [0, 33, 67, 100]);
        // pts_ns after them starts where they stopped
        assert_eq!(timeline.time_ms(Some(7_000_000_000)), 133);
        assert_eq!(timeline.time_ms(Some(7_100_000_000)), 233);
    }

    #[test]
    fn times_always_grow() {
        let mut timeline = Timeline::new(10.0);
        assert_eq!(timeline.time_ms(Some(5_000_000_000)), 0);
        assert_eq!(timeline.time_ms(Some(5_500_000_000)), 500);
        // A source restarted: the frame comes 1/fps later, and the next ones follow
        assert_eq!(timeline.time_ms(Some(0)), 600);
        assert_eq!(timeline.time_ms(Some(200_000_000)), 800);
        // The same time twice
        assert_eq!(timeline.time_ms(Some(200_000_000)), 900);
        // Two frames in the same millisecond
        assert_eq!(timeline.time_ms(Some(300_000_100)), 1000);
        assert_eq!(timeline.time_ms(Some(300_000_200)), 1001);
    }
}
