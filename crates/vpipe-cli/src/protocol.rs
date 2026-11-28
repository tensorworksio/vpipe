//! The parts of the JSONL protocol that the binaries read (see crates/vpipe-cli/README.md).
//!
//! Stages pass lines on as they came in, so these types only hold the fields a
//! binary reads: the others are kept because the line itself is never rewritten.

use anyhow::{bail, ensure, Context, Result};
use libvpipe_shm::VPIPE_VERSION;
use serde_json::{json, Value};

/// Accepted values of the `memory` fields that describe the pixel buffer. A missing
/// field means this value.
const PIXEL_FORMAT: [(&str, &str); 4] = [
    ("type", "posix_shm"),
    ("dtype", "uint8"),
    ("layout", "HWC"),
    ("color", "RGB"),
];

/// The slot a line holds: all a stage needs to release (or retain) it
#[derive(Debug, Clone, PartialEq)]
pub struct SlotRef {
    pub shm_name: String,
    pub slot_id: usize,
    /// The line's `frame_id`, which the slot header must hold too
    /// (`ShmArena::check_frame`). A line without one isn't checked.
    pub frame_id: Option<u64>,
}

impl SlotRef {
    /// Reads a line's slot: `memory.shm_name`, `memory.slot_id` and `frame_id`. Only
    /// these fields are read, so the slot of a line whose frame can't be read (another
    /// version, a bad shape) can still be released.
    pub fn from_line(meta: &Value) -> Result<Self> {
        let memory = meta
            .get("memory")
            .filter(|memory| memory.is_object())
            .context("memory is missing or not an object")?;
        let (shm_name, slot_id) = Self::from_memory(memory)?;
        let frame_id = match meta.get("frame_id") {
            None => None,
            Some(id) => Some(id.as_u64().context("frame_id is not an unsigned integer")?),
        };
        Ok(Self {
            shm_name,
            slot_id,
            frame_id,
        })
    }

    fn from_memory(memory: &Value) -> Result<(String, usize)> {
        let shm_name = memory
            .get("shm_name")
            .and_then(Value::as_str)
            .context("memory.shm_name is missing or not a string")?;
        let slot_id = memory
            .get("slot_id")
            .and_then(Value::as_u64)
            .and_then(|id| usize::try_from(id).ok())
            .context("memory.slot_id is missing or not an unsigned integer")?;
        Ok((shm_name.to_string(), slot_id))
    }
}

/// The frame a line points at
#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    pub slot: SlotRef,
    /// `[height, width, 3]`: the pixels are `uint8`, `HWC`, `RGB`
    pub shape: [usize; 3],
    /// The line's `pts_ns`: the frame's time in the video, in nanoseconds from the
    /// first frame (`vpipe-source`)
    pub pts_ns: Option<u64>,
}

impl Memory {
    /// Checks that a line points at a frame a stage can read. The messages are the
    /// ones of `vpipe.check_line` in Python: both are tested on
    /// `tests/fixtures/lines.json`.
    pub fn from_line(meta: &Value) -> Result<Self> {
        if let Some(version) = meta.get("vpipe_version") {
            ensure!(
                version.as_str() == Some(VPIPE_VERSION),
                "vpipe_version {version} is not supported (this build speaks {VPIPE_VERSION})"
            );
        }
        let slot = SlotRef::from_line(meta)?;
        let memory = &meta["memory"];

        let shape_value = memory.get("shape").unwrap_or(&Value::Null);
        let shape = shape_value
            .as_array()
            .and_then(|shape| {
                shape
                    .iter()
                    .map(|n| n.as_u64().filter(|&n| n > 0))
                    .map(|n| n.and_then(|n| usize::try_from(n).ok()))
                    .collect::<Option<Vec<_>>>()
            })
            .and_then(|shape| <[usize; 3]>::try_from(shape).ok())
            .context("memory.shape must be [height, width, channels], all positive integers")?;
        ensure!(
            shape[2] == 3,
            "memory.shape {shape_value} has {} channels, RGB has 3",
            shape[2]
        );

        for (field, accepted) in PIXEL_FORMAT {
            if let Some(value) = memory.get(field) {
                ensure!(
                    value.as_str() == Some(accepted),
                    "memory.{field} {value} is not supported (expected {})",
                    json!(accepted)
                );
            }
        }

        let pts_ns = match meta.get("pts_ns") {
            None => None,
            Some(pts) => Some(pts.as_u64().context("pts_ns is not an unsigned integer")?),
        };
        Ok(Self {
            slot,
            shape,
            pts_ns,
        })
    }
}

/// One entry of a line's `detections` list
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub id: Option<String>,
    pub class: String,
    /// In [0, 1]
    pub score: f64,
    /// `[x1, y1, x2, y2]` in pixels of the frame in shared memory
    pub bbox: [f64; 4],
    /// The same for one object across the frames of a source (`vpipe-track`)
    pub track_id: Option<u64>,
    /// The `track_id` of the object this one is part of (`vpipe-track --attach`)
    pub parent_track_id: Option<u64>,
    /// `attributes.text`: the text read inside the box (`vpipe-ocr`)
    pub text: Option<String>,
    /// `attributes.text_score`: the confidence of `text`, in [0, 1]
    pub text_score: Option<f64>,
    /// The `attributes` whose value is a string, `text` included, in the order of
    /// their keys: `("state", "red")`. The other values (numbers, lists) aren't kept
    pub string_attributes: Vec<(String, String)>,
}

impl Detection {
    /// Checks one detection. The messages are the ones of `vpipe.check_detection` in
    /// Python: both are tested on `tests/fixtures/detections.json`.
    pub fn from_value(value: &Value) -> Result<Self> {
        let Some(object) = value.as_object() else {
            bail!("not a JSON object");
        };
        let class = object
            .get("class")
            .and_then(Value::as_str)
            .context("class is missing or not a string")?;
        let score = object
            .get("score")
            .and_then(Value::as_f64)
            .filter(|score| (0.0..=1.0).contains(score))
            .context("score is missing or not a number between 0 and 1")?;
        let bbox = object
            .get("bbox")
            .and_then(Value::as_array)
            .and_then(|bbox| bbox.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
            .and_then(|bbox| <[f64; 4]>::try_from(bbox).ok())
            .filter(|[x1, y1, x2, y2]| x1 <= x2 && y1 <= y2)
            .context("bbox must be [x1, y1, x2, y2], numbers with x1 <= x2 and y1 <= y2")?;
        let id = match object.get("id") {
            None => None,
            Some(id) => Some(id.as_str().context("id is not a string")?.to_string()),
        };
        let track_id = match object.get("track_id") {
            None => None,
            Some(id) => Some(id.as_u64().context("track_id is not an unsigned integer")?),
        };
        let parent_track_id = match object.get("parent_track_id") {
            None => None,
            Some(id) => Some(
                id.as_u64()
                    .context("parent_track_id is not an unsigned integer")?,
            ),
        };
        let (mut text, mut text_score, mut string_attributes) = (None, None, Vec::new());
        if let Some(attributes) = object.get("attributes") {
            let attributes = attributes
                .as_object()
                .context("attributes is not an object")?;
            string_attributes = attributes
                .iter()
                .filter_map(|(key, value)| Some((key.clone(), value.as_str()?.to_string())))
                .collect();
            if let Some(value) = attributes.get("text") {
                let value = value.as_str().context("attributes.text is not a string")?;
                text = Some(value.to_string());
            }
            if let Some(value) = attributes.get("text_score") {
                let value = value
                    .as_f64()
                    .filter(|score| (0.0..=1.0).contains(score))
                    .context("attributes.text_score is not a number between 0 and 1")?;
                text_score = Some(value);
            }
        }
        Ok(Self {
            id,
            class: class.to_string(),
            score,
            bbox,
            track_id,
            parent_track_id,
            text,
            text_score,
            string_attributes,
        })
    }
}

/// The `detections` of a line, each checked on its own so that one bad entry doesn't
/// hide the others. Empty when the line has none.
pub fn detections(meta: &Value) -> Result<Vec<Result<Detection>>> {
    match meta.get("detections") {
        None => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.iter().map(Detection::from_value).collect()),
        Some(_) => bail!("detections is not a list"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Shared with the Python tests (`tests/unit/test_protocol.py`)
    const DETECTIONS: &str = include_str!("../../../tests/fixtures/detections.json");
    const LINES: &str = include_str!("../../../tests/fixtures/lines.json");

    fn fixtures() -> Value {
        serde_json::from_str(DETECTIONS).unwrap()
    }

    #[test]
    fn valid_lines_are_read() {
        let lines: Value = serde_json::from_str(LINES).unwrap();
        for line in lines["valid"].as_array().unwrap() {
            let memory =
                Memory::from_line(line).unwrap_or_else(|e| panic!("{line} was rejected: {e:#}"));
            assert_eq!(memory.slot.shm_name, line["memory"]["shm_name"]);
            assert_eq!(json!(memory.slot.slot_id), line["memory"]["slot_id"]);
            assert_eq!(json!(memory.shape), line["memory"]["shape"]);
            assert_eq!(memory.pts_ns, line["pts_ns"].as_u64());
            assert_eq!(memory.slot.frame_id, line["frame_id"].as_u64());
        }
    }

    #[test]
    fn invalid_lines_are_rejected_with_the_python_message() {
        let lines: Value = serde_json::from_str(LINES).unwrap();
        for case in lines["invalid"].as_array().unwrap() {
            let error = Memory::from_line(&case["line"])
                .expect_err(&format!("{} was accepted", case["line"]));
            assert_eq!(error.to_string(), case["error"].as_str().unwrap());
        }
    }

    #[test]
    fn a_slot_is_found_even_when_its_frame_cant_be_read() {
        let line = json!({
            "vpipe_version": "0.9",
            "frame_id": 7,
            "memory": {"shm_name": "/a", "slot_id": 3, "shape": "?", "dtype": "f16"},
        });
        assert!(Memory::from_line(&line).is_err());
        assert_eq!(
            SlotRef::from_line(&line).unwrap(),
            SlotRef {
                shm_name: "/a".to_string(),
                slot_id: 3,
                frame_id: Some(7),
            }
        );
        let error = SlotRef::from_line(&json!({"memory": {"shm_name": "/a"}})).unwrap_err();
        assert_eq!(
            error.to_string(),
            "memory.slot_id is missing or not an unsigned integer"
        );
        let unchecked = json!({"memory": {"shm_name": "/a", "slot_id": 3}});
        assert_eq!(SlotRef::from_line(&unchecked).unwrap().frame_id, None);
    }

    #[test]
    fn valid_detections_are_read() {
        for value in fixtures()["valid"].as_array().unwrap() {
            let detection = Detection::from_value(value)
                .unwrap_or_else(|e| panic!("{value} was rejected: {e:#}"));
            let bbox: Vec<f64> = value["bbox"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_f64().unwrap())
                .collect();
            assert_eq!(detection.bbox.to_vec(), bbox);
            assert_eq!(detection.class, value["class"].as_str().unwrap());
            assert_eq!(detection.score, value["score"].as_f64().unwrap());
            assert_eq!(detection.id.as_deref(), value["id"].as_str());
            assert_eq!(detection.track_id, value["track_id"].as_u64());
            assert_eq!(detection.parent_track_id, value["parent_track_id"].as_u64());
            let attributes = &value["attributes"];
            assert_eq!(detection.text.as_deref(), attributes["text"].as_str());
            assert_eq!(detection.text_score, attributes["text_score"].as_f64());
            let strings: Vec<(String, String)> = attributes
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                .collect();
            assert_eq!(detection.string_attributes, strings);
        }
    }

    #[test]
    fn invalid_detections_are_rejected_with_the_python_message() {
        for case in fixtures()["invalid"].as_array().unwrap() {
            let error = Detection::from_value(&case["detection"])
                .expect_err(&format!("{} was accepted", case["detection"]));
            assert_eq!(error.to_string(), case["error"].as_str().unwrap());
        }
    }

    #[test]
    fn detections_are_checked_one_by_one() {
        let good = json!({"class": "a", "score": 0.5, "bbox": [0, 0, 1, 1]});
        let meta = json!({"detections": [good, {"class": "b"}]});
        let detections = detections(&meta).unwrap();
        assert_eq!(detections.len(), 2);
        assert_eq!(detections[0].as_ref().unwrap().bbox, [0.0, 0.0, 1.0, 1.0]);
        assert!(detections[1].is_err());

        assert!(super::detections(&json!({"frame_id": 0}))
            .unwrap()
            .is_empty());
        let error = super::detections(&json!({"detections": {}})).unwrap_err();
        assert_eq!(error.to_string(), "detections is not a list");
    }
}
