//! The parts of the JSONL protocol that the binaries read (see the root README).
//!
//! Stages pass lines on as they came in, so these types only hold the fields a
//! binary reads: the others are kept because the line itself is never rewritten.

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

/// One entry of a line's `detections` list
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub id: Option<String>,
    pub class: String,
    /// In [0, 1]
    pub score: f64,
    /// `[x1, y1, x2, y2]` in pixels of the frame in shared memory
    pub bbox: [f64; 4],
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
        if let Some(attributes) = object.get("attributes") {
            ensure!(attributes.is_object(), "attributes is not an object");
        }
        Ok(Self {
            id,
            class: class.to_string(),
            score,
            bbox,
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

    /// Shared with the Python tests (`tests/unit/test_protocol.py`)
    const FIXTURES: &str = include_str!("../../../tests/fixtures/detections.json");

    fn fixtures() -> Value {
        serde_json::from_str(FIXTURES).unwrap()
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
