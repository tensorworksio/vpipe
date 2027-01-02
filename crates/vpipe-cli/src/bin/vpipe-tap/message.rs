//! The messages of the socket (`interface/README.md`, "The socket protocol"): two lengths, a
//! JSON header, then the pixels of a frame.

use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::sync::Arc;

/// The longest header, in both directions
pub const MAX_HEADER: usize = 1 << 20;

/// What a client asks for. A key that this build doesn't know is ignored
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Subscription {
    pub frames: bool,
    pub max_width: Option<u32>,
    pub max_height: Option<u32>,
    pub max_fps: Option<f64>,
    pub shm_name: Option<String>,
}

impl Subscription {
    fn from_header(header: &[u8]) -> Result<Self, String> {
        let header: Value =
            serde_json::from_slice(header).map_err(|e| format!("invalid JSON: {e}"))?;
        if header.get("type").and_then(Value::as_str) != Some("subscribe") {
            return Err("only a subscribe message is accepted".into());
        }
        let asked: Self =
            serde_json::from_value(header).map_err(|e| format!("invalid subscribe: {e}"))?;
        if asked.max_width == Some(0) || asked.max_height == Some(0) {
            return Err("max_width and max_height must be positive".into());
        }
        if asked.max_fps.is_some_and(|fps| fps <= 0.0) {
            return Err("max_fps must be positive".into());
        }
        Ok(asked)
    }
}

/// Reads the next message of a client: what it asks for, or why it can't be accepted.
/// An I/O error, which a header that is too long is too, ends the connection.
pub fn receive(stream: &mut impl Read) -> io::Result<Result<Subscription, String>> {
    let mut lengths = [0; 8];
    stream.read_exact(&mut lengths)?;
    let [header, payload] = [0, 4].map(|at| {
        let length: [u8; 4] = lengths[at..at + 4].try_into().expect("four bytes");
        u32::from_le_bytes(length)
    });
    if header as usize > MAX_HEADER {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut text = vec![0; header as usize];
    stream.read_exact(&mut text)?;
    // Nothing that a client sends has one, but its next message comes after it
    let skipped = io::copy(&mut stream.take(payload.into()), &mut io::sink())?;
    if skipped < payload.into() {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Subscription::from_header(&text))
}

/// Writes a message, unless its header is too long to be one
fn send(stream: &mut impl Write, header: &[u8], payload: &[u8]) -> io::Result<()> {
    if header.len() > MAX_HEADER {
        return Ok(());
    }
    let length = |bytes: &[u8]| {
        let length = u32::try_from(bytes.len()).map_err(|_| io::ErrorKind::InvalidData);
        length.map(u32::to_le_bytes)
    };
    let mut start = Vec::with_capacity(8 + header.len());
    start.extend(length(header)?);
    start.extend(length(payload)?);
    start.extend(header);
    stream.write_all(&start)?;
    stream.write_all(payload)
}

pub fn send_hello(stream: &mut impl Write, name: Option<&str>) -> io::Result<()> {
    let hello = json!({
        "type": "hello",
        "interface": vpipe_cli::describe::INTERFACE,
        "name": name,
        "protocol": libvpipe_shm::VPIPE_VERSION,
    });
    send(stream, hello.to_string().as_bytes(), &[])
}

pub fn send_error(stream: &mut impl Write, message: &str) -> io::Result<()> {
    let error = json!({"type": "error", "message": message});
    send(stream, error.to_string().as_bytes(), &[])
}

pub fn send_end(stream: &mut impl Write) -> io::Result<()> {
    send(stream, json!({"type": "end"}).to_string().as_bytes(), &[])
}

/// A frame that went past the tap, copied from its slot
pub struct Frame {
    /// Shared by the clients that get this frame
    pub pixels: Arc<Vec<u8>>,
    pub width: usize,
    pub height: usize,
    /// The whole line, without its newline
    pub line: Vec<u8>,
    pub shm_name: String,
    /// `frame_id`, `pts_ns` and `timestamp_ns`, `null` for one that the line lacks
    pub frame_id: Value,
    pub pts_ns: Value,
    pub timestamp_ns: Value,
}

/// Sends `frame`, reduced to the size that the client asked for
pub fn send_frame(
    stream: &mut impl Write,
    frame: &Frame,
    asked: &Subscription,
    skipped: u64,
) -> io::Result<()> {
    let (width, height) = fit(
        (frame.width, frame.height),
        asked.max_width.map(|width| width as usize),
        asked.max_height.map(|height| height as usize),
    );
    let mut header = json!({
        "type": "frame",
        "shm_name": frame.shm_name,
        "frame_id": frame.frame_id,
        "pts_ns": frame.pts_ns,
        "timestamp_ns": frame.timestamp_ns,
        "width": width,
        "height": height,
        "channels": 3,
        "format": "rgb24",
        "skipped": skipped,
    })
    .to_string()
    .into_bytes();
    // The line goes in as it is, rather than through a JSON value that would sort its
    // keys and round its numbers
    header.pop();
    header.extend(b",\"line\":");
    header.extend(frame.line.trim_ascii());
    header.push(b'}');
    if (width, height) == (frame.width, frame.height) {
        send(stream, &header, &frame.pixels)
    } else {
        let reduced = reduce(&frame.pixels, (frame.width, frame.height), (width, height));
        send(stream, &header, &reduced)
    }
}

/// The largest size with the proportions of `(width, height)` that fits in the limits.
/// Never larger than the frame, and at least one pixel
fn fit(
    (width, height): (usize, usize),
    max_width: Option<usize>,
    max_height: Option<usize>,
) -> (usize, usize) {
    let max_width = max_width.unwrap_or(width).min(width);
    let max_height = max_height.unwrap_or(height).min(height);
    if max_width * height <= max_height * width {
        (max_width, (height * max_width / width).max(1))
    } else {
        ((width * max_height / height).max(1), max_height)
    }
}

/// Reduces an RGB image: each pixel is the average of those it stands for, since one
/// picked among them would make the edges flicker
fn reduce(
    pixels: &[u8],
    (width, height): (usize, usize),
    (to_width, to_height): (usize, usize),
) -> Vec<u8> {
    let columns: Vec<_> = (0..to_width)
        .map(|x| x * width / to_width * 3..(x + 1) * width / to_width * 3)
        .collect();
    let mut reduced = Vec::with_capacity(to_width * to_height * 3);
    let mut sums = vec![[0u32; 3]; to_width];
    for y in 0..to_height {
        let rows = y * height / to_height..(y + 1) * height / to_height;
        sums.fill([0; 3]);
        for row in rows.clone() {
            let row = &pixels[row * width * 3..(row + 1) * width * 3];
            for (sum, column) in sums.iter_mut().zip(&columns) {
                for pixel in row[column.clone()].as_chunks::<3>().0 {
                    for (sum, value) in sum.iter_mut().zip(pixel) {
                        *sum += u32::from(*value);
                    }
                }
            }
        }
        for (sum, column) in sums.iter().zip(&columns) {
            let count = (rows.len() * column.len() / 3) as u32;
            reduced.extend(sum.map(|sum| (sum / count) as u8));
        }
    }
    reduced
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        send(&mut bytes, header.as_bytes(), payload).unwrap();
        bytes
    }

    fn asked(header: &str) -> Result<Subscription, String> {
        receive(&mut message(header, &[]).as_slice()).unwrap()
    }

    #[test]
    fn a_subscription_has_defaults_and_ignores_unknown_keys() {
        assert_eq!(
            asked(r#"{"type":"subscribe"}"#),
            Ok(Subscription::default())
        );
        let full = r#"{"type":"subscribe","frames":true,"max_width":640,"max_height":null,
                       "max_fps":15,"shm_name":"/cam","quality":3}"#;
        let expected = Subscription {
            frames: true,
            max_width: Some(640),
            max_height: None,
            max_fps: Some(15.0),
            shm_name: Some("/cam".into()),
        };
        assert_eq!(asked(full), Ok(expected));
    }

    #[test]
    fn a_request_that_cannot_be_accepted_says_why() {
        for (header, reason) in [
            ("{", "invalid JSON"),
            (r#"{"type":"stop"}"#, "only a subscribe message"),
            ("[]", "only a subscribe message"),
            (r#"{"type":"subscribe","frames":1}"#, "invalid subscribe"),
            (r#"{"type":"subscribe","max_width":0}"#, "must be positive"),
            (
                r#"{"type":"subscribe","max_height":-1}"#,
                "invalid subscribe",
            ),
            (r#"{"type":"subscribe","max_fps":0}"#, "must be positive"),
        ] {
            let error = asked(header).unwrap_err();
            assert!(error.contains(reason), "{header}: {error}");
        }
    }

    #[test]
    fn a_payload_is_skipped_and_a_long_header_refused() {
        let mut bytes = message("{", b"some bytes");
        bytes.extend(message(r#"{"type":"subscribe","frames":true}"#, &[]));
        let mut stream = bytes.as_slice();
        assert!(receive(&mut stream).unwrap().is_err());
        assert!(receive(&mut stream).unwrap().unwrap().frames);
        assert!(receive(&mut stream).is_err(), "the end");

        let too_long = [(MAX_HEADER as u32 + 1).to_le_bytes(), [0; 4]].concat();
        let error = receive(&mut too_long.as_slice()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn a_frame_fits_in_its_limits_and_keeps_its_proportions() {
        let hd = (1920, 1080);
        assert_eq!(fit(hd, None, None), hd);
        assert_eq!(fit(hd, Some(640), Some(640)), (640, 360));
        assert_eq!(fit(hd, None, Some(360)), (640, 360));
        assert_eq!(fit(hd, Some(4000), Some(4000)), hd, "never enlarged");
        assert_eq!(fit((1080, 1920), Some(640), Some(360)), (202, 360));
        assert_eq!(fit((2000, 1), Some(10), None), (10, 1));
    }

    #[test]
    fn a_reduced_pixel_is_the_average_of_those_it_stands_for() {
        // 4x2, gray: two blocks of 2x2
        let gray = [0, 10, 100, 100, 20, 10, 100, 200];
        let pixels: Vec<u8> = gray.iter().flat_map(|&value| [value, 0, 255]).collect();
        assert_eq!(reduce(&pixels, (4, 2), (2, 1)), [10, 0, 255, 125, 0, 255]);
        // Every pixel counts once when the sizes don't divide
        let flat = vec![7; 7 * 5 * 3];
        assert_eq!(reduce(&flat, (7, 5), (3, 2)), vec![7; 3 * 2 * 3]);
    }
}
