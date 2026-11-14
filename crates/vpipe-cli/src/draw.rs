//! Draws detections on a copy of a frame: a box, and a `class score` label above it
//! (`class #track_id score` for a tracked object), followed by the values of its
//! string attributes, such as the text read inside the box or a classifier's label,
//! and by those of its children (`parent_track_id`).
//!
//! It also draws [`Shape`]s, lines and polygons given on the command line, over
//! every frame: geometry only, for debugging, with no meaning attached to them.
//!
//! Frames in shared memory are read-only, so this always works on a copy.

use crate::protocol::Detection;
use anyhow::{ensure, Result};
use font8x8::{UnicodeFonts, BASIC_FONTS};
use std::str::FromStr;

pub type Rgb = [u8; 3];

/// Distinct, bright colors. A class always gets the same one (`class_color`).
const PALETTE: [Rgb; 12] = [
    [255, 56, 56],
    [255, 157, 151],
    [255, 112, 31],
    [255, 178, 29],
    [207, 210, 49],
    [72, 249, 10],
    [26, 147, 52],
    [0, 212, 187],
    [44, 153, 168],
    [0, 194, 255],
    [52, 69, 147],
    [203, 56, 255],
];

/// Side of a glyph of `font8x8`, in pixels before scaling
const GLYPH: usize = 8;

/// The color of every [`Shape`]: a yellow that no class gets
pub const SHAPE_COLOR: Rgb = [255, 255, 0];

/// A line through 2 points or more, or a closed polygon of 3 points or more, with
/// points relative to the frame: `(0, 0)` is its top-left corner, `(1, 1)` its
/// bottom-right one. Written `line:X,Y:X,Y[:LABEL]` or `poly:X,Y:X,Y:X,Y[:LABEL]`
/// (no spaces, so that a script can print it as one word).
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// A polygon: its last point joins its first one
    pub closed: bool,
    pub points: Vec<[f64; 2]>,
    /// Drawn at the first point
    pub label: Option<String>,
}

impl FromStr for Shape {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut parts = s.split(':');
        let (closed, min_points) = match parts.next() {
            Some("line") => (false, 2),
            Some("poly") => (true, 3),
            _ => {
                return Err(format!(
                    "{s:?} must start with line: or poly:, e.g. line:0,0.5:1,0.5"
                ))
            }
        };
        let parts: Vec<&str> = parts.collect();
        let mut points = Vec::new();
        let mut label = None;
        for (i, part) in parts.iter().enumerate() {
            if let Some((x, y)) = part.split_once(',') {
                let coordinate = |c: &str| -> Result<f64, String> {
                    c.parse::<f64>()
                        .ok()
                        .filter(|c| (0.0..=1.0).contains(c))
                        .ok_or_else(|| {
                            format!("{part:?} must be a point X,Y with X and Y in [0, 1]")
                        })
                };
                points.push([coordinate(x)?, coordinate(y)?]);
            } else if i + 1 == parts.len() && !part.is_empty() {
                label = Some(part.to_string());
            } else {
                return Err(format!(
                    "{part:?} must be a point X,Y (only the last part can be a label)"
                ));
            }
        }
        if points.len() < min_points {
            let kind = if closed { "a poly" } else { "a line" };
            return Err(format!(
                "{kind} needs {min_points} points or more, in {s:?}"
            ));
        }
        Ok(Self {
            closed,
            points,
            label,
        })
    }
}

/// The text drawn above a box: `car 0.91`, or `car #7 0.91` for a tracked object,
/// then the values of its string attributes, in the order of their keys, such as
/// the text read inside the box (`attributes.text`): `plate #7 0.91 AB123CD`, or a
/// classifier's label: `traffic light #4 1.00 red`. Empty values are skipped
pub fn label(detection: &Detection) -> String {
    let mut label = match detection.track_id {
        Some(id) => format!("{} #{id} {:.2}", detection.class, detection.score),
        None => format!("{} {:.2}", detection.class, detection.score),
    };
    push_values(&mut label, detection);
    label
}

/// Appends the non-empty values of `detection`'s string attributes to `label`
fn push_values(label: &mut String, detection: &Detection) {
    for (_, value) in &detection.string_attributes {
        if !value.is_empty() {
            label.push(' ');
            label.push_str(value);
        }
    }
}

/// The labels of a frame's detections, in order: each one's [`label`], then, for a
/// tracked object, the values of the string attributes of the detections attached
/// to it (their `parent_track_id` is its `track_id`): `car #3 0.91 AB123CD`
pub fn labels(detections: &[Detection]) -> Vec<String> {
    detections
        .iter()
        .map(|detection| {
            let mut label = label(detection);
            let Some(id) = detection.track_id else {
                return label;
            };
            let children = detections
                .iter()
                .filter(|child| child.parent_track_id == Some(id))
                .filter(|child| !std::ptr::eq(*child, detection));
            for child in children {
                push_values(&mut label, child);
            }
            label
        })
        .collect()
}

/// The color of a class, the same in every process and run (FNV-1a hash of the name)
pub fn class_color(class: &str) -> Rgb {
    let hash = class.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    PALETTE[(hash % PALETTE.len() as u64) as usize]
}

/// Black or white, whichever reads better on `background`
fn text_color(background: Rgb) -> Rgb {
    let [r, g, b] = background.map(u32::from);
    // Rec. 601 luma, in thousandths
    if 299 * r + 587 * g + 114 * b > 128_000 {
        [0, 0, 0]
    } else {
        [255, 255, 255]
    }
}

/// An RGB24 image, row by row (the `HWC` / `RGB` layout of the protocol)
pub struct Image<'a> {
    pixels: &'a mut [u8],
    width: usize,
    height: usize,
}

impl<'a> Image<'a> {
    pub fn new(pixels: &'a mut [u8], width: usize, height: usize) -> Result<Self> {
        ensure!(
            width.checked_mul(height).and_then(|n| n.checked_mul(3)) == Some(pixels.len()),
            "{} bytes don't hold a {width}x{height} RGB image",
            pixels.len()
        );
        Ok(Self {
            pixels,
            width,
            height,
        })
    }

    /// Lines and glyphs grow with the frame: 1 pixel up to 719 rows, 3 at 1080p
    fn scale(&self) -> usize {
        (self.width.min(self.height) / 360).max(1)
    }

    /// Fills columns `x0..x1` of rows `y0..y1`, clipped to the image
    fn fill(&mut self, (x0, y0): (usize, usize), (x1, y1): (usize, usize), color: Rgb) {
        let (x1, y1) = (x1.min(self.width), y1.min(self.height));
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * self.width + x) * 3;
                self.pixels[i..i + 3].copy_from_slice(&color);
            }
        }
    }

    /// Draws `text` with its top-left corner at (x, y), `scale` pixels per font pixel.
    /// Characters missing from the font are drawn as `?`.
    fn text(&mut self, (x, y): (usize, usize), text: &str, scale: usize, color: Rgb) {
        for (i, c) in text.chars().enumerate() {
            let glyph = BASIC_FONTS.get(c).or_else(|| BASIC_FONTS.get('?'));
            let left = x + i * GLYPH * scale;
            for (row, bits) in glyph.unwrap_or_default().iter().enumerate() {
                for col in 0..GLYPH {
                    // Bit 0 is the leftmost pixel
                    if bits & (1 << col) != 0 {
                        let (px, py) = (left + col * scale, y + row * scale);
                        self.fill((px, py), (px + scale, py + scale), color);
                    }
                }
            }
        }
    }

    /// The pixels a box covers, `(x0, y0)..(x1, y1)`, or `None` when it is outside
    fn pixel_box(&self, [x1, y1, x2, y2]: [f64; 4]) -> Option<((usize, usize), (usize, usize))> {
        // `as` saturates: negative coordinates become 0
        let left = x1.floor() as usize;
        let top = y1.floor() as usize;
        let right = (x2.ceil() as usize).min(self.width);
        let bottom = (y2.ceil() as usize).min(self.height);
        (left < right && top < bottom).then_some(((left, top), (right, bottom)))
    }

    /// Draws `label` on a background of `color`, its top-left corner at (x, y), moved
    /// left and up as needed to stay in the image
    fn tag(&mut self, (x, y): (usize, usize), label: &str, color: Rgb) {
        let scale = self.scale();
        let pad = scale;
        let width = label.chars().count() * GLYPH * scale + 2 * pad;
        let height = GLYPH * scale + 2 * pad;
        let left = x.min(self.width.saturating_sub(width));
        let top = y.min(self.height.saturating_sub(height));
        self.fill((left, top), (left + width, top + height), color);
        self.text((left + pad, top + pad), label, scale, text_color(color));
    }

    /// Fills a square of side `side` centered on (x, y), clipped to the image
    fn dot(&mut self, (x, y): (usize, usize), side: usize) {
        let (x0, y0) = (x.saturating_sub(side / 2), y.saturating_sub(side / 2));
        self.fill((x0, y0), (x0 + side, y0 + side), SHAPE_COLOR);
    }

    /// Draws the segment from `a` to `b` (Bresenham), `side` pixels thick
    fn segment(&mut self, a: (usize, usize), b: (usize, usize), side: usize) {
        let (mut x, mut y) = (a.0 as i64, a.1 as i64);
        let (x1, y1) = (b.0 as i64, b.1 as i64);
        let (dx, dy) = ((x1 - x).abs(), -(y1 - y).abs());
        let (sx, sy) = ((x1 - x).signum(), (y1 - y).signum());
        let mut error = dx + dy;
        loop {
            // Both ends are in the image, so every point between them is too
            self.dot((x as usize, y as usize), side);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * error;
            if e2 >= dy {
                error += dy;
                x += sx;
            }
            if e2 <= dx {
                error += dx;
                y += sy;
            }
        }
    }

    /// The pixel of a point relative to the image: `(1, 1)` is its last pixel
    fn pixel_of(&self, [x, y]: [f64; 2]) -> (usize, usize) {
        let last = |n: usize| n.saturating_sub(1) as f64;
        // `as` saturates, and the points are in [0, 1]: always in the image
        (
            (x * last(self.width)).round() as usize,
            (y * last(self.height)).round() as usize,
        )
    }

    /// Draws a [`Shape`] in [`SHAPE_COLOR`], twice as thick as the boxes, and its label
    /// at its first point
    pub fn shape(&mut self, shape: &Shape) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let side = 2 * self.scale();
        let points: Vec<_> = shape.points.iter().map(|&p| self.pixel_of(p)).collect();
        for pair in points.windows(2) {
            self.segment(pair[0], pair[1], side);
        }
        if shape.closed {
            if let (Some(&first), Some(&last)) = (points.first(), points.last()) {
                self.segment(last, first, side);
            }
        }
        if let (Some(label), Some(&first)) = (&shape.label, points.first()) {
            self.tag(first, label, SHAPE_COLOR);
        }
    }

    /// Draws every shape, in order
    pub fn shapes(&mut self, shapes: &[Shape]) {
        for shape in shapes {
            self.shape(shape);
        }
    }

    /// Draws a detection's box, and its [`label`] above the box, or inside it when
    /// the box touches the top of the image. A box outside the image is skipped.
    pub fn detection(&mut self, detection: &Detection) {
        self.labeled(detection, &label(detection));
    }

    /// Draws every detection, in order, with its [`labels`]: later ones are drawn
    /// over earlier ones
    pub fn detections(&mut self, detections: &[Detection]) {
        for (detection, label) in detections.iter().zip(labels(detections)) {
            self.labeled(detection, &label);
        }
    }

    fn labeled(&mut self, detection: &Detection, label: &str) {
        let Some(((x0, y0), (x1, y1))) = self.pixel_box(detection.bbox) else {
            return;
        };
        let color = class_color(&detection.class);
        let scale = self.scale();

        let line = scale;
        self.fill((x0, y0), (x1, y0 + line), color);
        self.fill((x0, y1.saturating_sub(line)), (x1, y1), color);
        self.fill((x0, y0), (x0 + line, y1), color);
        self.fill((x1.saturating_sub(line), y0), (x1, y1), color);

        let pad = scale;
        let width = label.chars().count() * GLYPH * scale + 2 * pad;
        let height = GLYPH * scale + 2 * pad;
        let top = y0.checked_sub(height).unwrap_or(y0);
        // Shifted left when it would leave the image on the right
        let left = x0.min(self.width.saturating_sub(width));
        self.fill((left, top), (left + width, top + height), color);
        self.text((left + pad, top + pad), label, scale, text_color(color));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLACK: Rgb = [0, 0, 0];

    fn detection(class: &str, bbox: [f64; 4]) -> Detection {
        Detection {
            id: None,
            class: class.to_string(),
            score: 0.5,
            bbox,
            track_id: None,
            text: None,
            text_score: None,
            parent_track_id: None,
            string_attributes: Vec::new(),
        }
    }

    /// `detection` with the string attributes `pairs`, and `text` if one is named so
    fn with_strings(mut detection: Detection, pairs: &[(&str, &str)]) -> Detection {
        for &(key, value) in pairs {
            if key == "text" {
                detection.text = Some(value.to_string());
            }
            detection
                .string_attributes
                .push((key.to_string(), value.to_string()));
        }
        detection
    }

    fn pixel(pixels: &[u8], width: usize, (x, y): (usize, usize)) -> Rgb {
        let i = (y * width + x) * 3;
        [pixels[i], pixels[i + 1], pixels[i + 2]]
    }

    #[test]
    fn the_buffer_must_hold_the_image() {
        let mut pixels = vec![0; 64 * 48 * 3];
        assert!(Image::new(&mut pixels, 64, 48).is_ok());
        assert!(Image::new(&mut pixels, 48, 48).is_err());
        assert!(Image::new(&mut pixels, usize::MAX, 2).is_err());
    }

    #[test]
    fn a_box_is_an_outline_over_the_pixels_it_covers() {
        let (width, height) = (64, 64);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        // Covers pixels 10..=29 horizontally and 20..=39 vertically
        image.detection(&detection("person", [10.0, 20.0, 29.5, 39.2]));
        let color = class_color("person");

        for corner in [(10, 20), (29, 20), (10, 39), (29, 39)] {
            assert_eq!(pixel(&pixels, width, corner), color, "{corner:?}");
        }
        assert_eq!(pixel(&pixels, width, (20, 30)), BLACK, "the inside stays");
        assert_eq!(pixel(&pixels, width, (30, 30)), BLACK);
        assert_eq!(pixel(&pixels, width, (20, 40)), BLACK);
        assert_eq!(pixel(&pixels, width, (9, 30)), BLACK);
    }

    #[test]
    fn the_label_goes_above_the_box_or_inside_at_the_top() {
        let (width, height) = (200, 100);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.detection(&detection("car", [50.0, 40.0, 150.0, 90.0]));
        // The label is 10 pixels high: 8 for the glyphs, 1 of padding on each side
        assert_eq!(pixel(&pixels, width, (50, 30)), class_color("car"));
        assert_eq!(pixel(&pixels, width, (50, 29)), BLACK);

        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.detection(&detection("car", [50.0, 5.0, 150.0, 90.0]));
        assert_eq!(pixel(&pixels, width, (50, 4)), BLACK);
        assert_eq!(pixel(&pixels, width, (51, 14)), class_color("car"));
    }

    #[test]
    fn the_label_holds_text_in_a_readable_color() {
        let (width, height) = (200, 100);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.detection(&detection("car", [50.0, 40.0, 150.0, 90.0]));

        let background = class_color("car");
        let text = text_color(background);
        assert_ne!(text, background);
        // "car 0.50": 8 glyphs of 8 pixels, plus 1 of padding on each side
        let label: Vec<Rgb> = (30..40)
            .flat_map(|y| (50..116).map(move |x| (x, y)))
            .map(|xy| pixel(&pixels, width, xy))
            .collect();
        assert!(label.contains(&text));
        assert!(label.iter().all(|&p| p == text || p == background));
    }

    #[test]
    fn the_text_read_in_a_box_ends_its_label() {
        let box_ = detection("plate", [0.0, 0.0, 10.0, 10.0]);
        let mut plate = with_strings(box_.clone(), &[("text", "AB123CD")]);
        assert_eq!(label(&plate), "plate 0.50 AB123CD");
        plate.track_id = Some(7);
        assert_eq!(label(&plate), "plate #7 0.50 AB123CD");
        let mut empty = with_strings(box_, &[("text", "")]);
        empty.track_id = Some(7);
        assert_eq!(label(&empty), "plate #7 0.50");
    }

    #[test]
    fn every_string_attribute_ends_the_label_in_the_order_of_their_keys() {
        // As Detection::from_value reads them: string values only, keys sorted
        let mut light = detection("traffic light", [0.0, 0.0, 10.0, 10.0]);
        light.score = 1.0;
        light.track_id = Some(4);
        let light = with_strings(light, &[("kind", "vertical"), ("state", "red")]);
        assert_eq!(label(&light), "traffic light #4 1.00 vertical red");
        let value = serde_json::json!({
            "class": "traffic light", "score": 1, "bbox": [0, 0, 10, 10], "track_id": 4,
            "attributes": {"state": "red", "state_score": 0.97, "kind": "vertical"},
        });
        let read = Detection::from_value(&value).unwrap();
        assert_eq!(label(&read), "traffic light #4 1.00 vertical red");
    }

    #[test]
    fn a_tracked_object_ends_its_label_with_the_text_of_its_children() {
        let mut car = detection("car", [0.0, 0.0, 100.0, 50.0]);
        car.track_id = Some(3);
        let mut unread = detection("plate", [40.0, 30.0, 60.0, 40.0]);
        unread.track_id = Some(8);
        unread.parent_track_id = Some(3);
        let plate = with_strings(unread.clone(), &[("text", "AB123CD")]);
        let mut other = with_strings(unread.clone(), &[("text", "ZZ999ZZ")]);
        other.parent_track_id = Some(4);
        assert_eq!(
            labels(&[plate.clone(), car.clone(), unread, other]),
            [
                "plate #8 0.50 AB123CD",
                "car #3 0.50 AB123CD",
                "plate #8 0.50",
                "plate #8 0.50 ZZ999ZZ",
            ]
        );
        // Its own values come first, then its children's
        let kind = with_strings(car.clone(), &[("kind", "minivan")]);
        assert_eq!(
            labels(&[kind, plate.clone()])[0],
            "car #3 0.50 minivan AB123CD"
        );
        // An untracked object has no children
        car.track_id = None;
        assert_eq!(labels(&[car, plate])[0], "car 0.50");
    }

    #[test]
    fn a_tracked_object_shows_its_track_id() {
        let mut car = detection("car", [0.0, 0.0, 10.0, 10.0]);
        assert_eq!(label(&car), "car 0.50");
        car.track_id = Some(7);
        assert_eq!(label(&car), "car #7 0.50");

        // The label grows by the 3 glyphs of "#7 ", 24 pixels: "car #7 0.50" ends
        // at x = 50 + 11 * 8 + 2
        let (width, height) = (200, 100);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        car.bbox = [50.0, 40.0, 150.0, 90.0];
        image.detection(&car);
        assert_eq!(pixel(&pixels, width, (139, 30)), class_color("car"));
        assert_eq!(pixel(&pixels, width, (140, 30)), BLACK);
    }

    #[test]
    fn boxes_are_clipped_to_the_image() {
        let (width, height) = (64, 48);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        // Long labels and characters missing from the font don't panic either
        image.detection(&detection(
            "a long class name, ünïcödé",
            [-5.0, -5.0, 1e9, 1e9],
        ));
        let color = class_color("a long class name, ünïcödé");
        assert_eq!(pixel(&pixels, width, (63, 47)), color);
        assert_eq!(pixel(&pixels, width, (0, 47)), color);
    }

    #[test]
    fn a_box_outside_the_image_draws_nothing() {
        let (width, height) = (64, 48);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.detections(&[
            detection("a", [64.0, 0.0, 80.0, 10.0]),
            detection("a", [-20.0, -20.0, -1.0, -1.0]),
            detection("a", [10.0, 10.0, 10.0, 20.0]),
        ]);
        assert!(pixels.iter().all(|&p| p == 0));
    }

    #[test]
    fn lines_get_thicker_on_large_frames() {
        let (width, height) = (1920, 1080);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.detection(&detection("a", [100.0, 100.0, 200.0, 200.0]));
        let color = class_color("a");
        assert_eq!(pixel(&pixels, width, (150, 199)), color);
        assert_eq!(pixel(&pixels, width, (150, 197)), color);
        assert_eq!(pixel(&pixels, width, (150, 196)), BLACK);
    }

    #[test]
    fn a_class_keeps_its_color() {
        assert_eq!(class_color("person"), class_color("person"));
        assert_ne!(class_color("person"), class_color("car"));
    }

    #[test]
    fn shapes_are_parsed_from_one_word() {
        assert_eq!(
            "line:0,0.5:1,0.5:count".parse(),
            Ok(Shape {
                closed: false,
                points: vec![[0.0, 0.5], [1.0, 0.5]],
                label: Some("count".to_string()),
            })
        );
        assert_eq!(
            "poly:0.1,0.1:0.5,0.1:0.3,0.4".parse(),
            Ok(Shape {
                closed: true,
                points: vec![[0.1, 0.1], [0.5, 0.1], [0.3, 0.4]],
                label: None,
            })
        );
        // A line can go through more than 2 points
        let polyline: Shape = "line:0,0:0.5,0.5:1,0".parse().unwrap();
        assert_eq!(polyline.points.len(), 3);
    }

    #[test]
    fn bad_shapes_are_refused() {
        for (bad, error) in [
            ("circle:0,0:1,1", "must start with line: or poly:"),
            ("line:0,0", "a line needs 2 points or more"),
            ("poly:0,0:1,1:lot", "a poly needs 3 points or more"),
            (
                "line:0,0:1.5,1",
                "must be a point X,Y with X and Y in [0, 1]",
            ),
            ("line:0,0:-0.1,1", "in [0, 1]"),
            ("line:0,0:x,1", "in [0, 1]"),
            ("line:0,0:label:1,1", "only the last part can be a label"),
            ("line:0,0:1,1:", "only the last part can be a label"),
        ] {
            let result = bad.parse::<Shape>();
            assert!(
                matches!(&result, Err(e) if e.contains(error)),
                "{bad}: {result:?}"
            );
        }
    }

    #[test]
    fn a_line_joins_its_points_across_the_frame() {
        let (width, height) = (64, 48);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.shape(&"line:0,0.5:1,0.5".parse().unwrap());
        // Row round(0.5 * 47) = 24, 2 pixels thick: rows 23 and 24
        for x in [0, 32, 63] {
            assert_eq!(pixel(&pixels, width, (x, 24)), SHAPE_COLOR, "{x}");
            assert_eq!(pixel(&pixels, width, (x, 23)), SHAPE_COLOR, "{x}");
            assert_eq!(pixel(&pixels, width, (x, 22)), BLACK, "{x}");
            assert_eq!(pixel(&pixels, width, (x, 25)), BLACK, "{x}");
        }
    }

    #[test]
    fn a_diagonal_line_has_no_gaps() {
        let (width, height) = (64, 48);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.shape(&"line:0,0:1,1".parse().unwrap());
        // Every column holds the line, at the row Bresenham picks for it
        for x in 0..width {
            assert!(
                (0..height).any(|y| pixel(&pixels, width, (x, y)) == SHAPE_COLOR),
                "column {x}"
            );
        }
        assert_eq!(pixel(&pixels, width, (0, 0)), SHAPE_COLOR);
        assert_eq!(pixel(&pixels, width, (63, 47)), SHAPE_COLOR);
        assert_eq!(pixel(&pixels, width, (63, 0)), BLACK);
    }

    #[test]
    fn a_polygon_is_closed_and_not_filled() {
        let (width, height) = (101, 101);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.shape(&"poly:0.2,0.2:0.8,0.2:0.8,0.8:0.2,0.8".parse().unwrap());
        // The left side joins the last point to the first one
        assert_eq!(pixel(&pixels, width, (20, 50)), SHAPE_COLOR);
        assert_eq!(pixel(&pixels, width, (80, 50)), SHAPE_COLOR);
        assert_eq!(pixel(&pixels, width, (50, 20)), SHAPE_COLOR);
        assert_eq!(pixel(&pixels, width, (50, 50)), BLACK, "not filled");

        // The same points as a line leave the left side open
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.shape(&"line:0.2,0.2:0.8,0.2:0.8,0.8:0.2,0.8".parse().unwrap());
        assert_eq!(pixel(&pixels, width, (20, 50)), BLACK);
    }

    #[test]
    fn a_label_goes_at_the_first_point_and_stays_in_the_frame() {
        let (width, height) = (200, 100);
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.shape(&"line:0.25,0.2:0.75,0.2:north".parse().unwrap());
        // At (50, 20): "north" is 5 glyphs of 8 pixels, plus 1 of padding on each side
        let text = text_color(SHAPE_COLOR);
        let tag: Vec<Rgb> = (20..30)
            .flat_map(|y| (50..92).map(move |x| (x, y)))
            .map(|xy| pixel(&pixels, width, xy))
            .collect();
        assert!(tag.contains(&text));
        assert!(tag.iter().all(|&p| p == text || p == SHAPE_COLOR));
        assert_eq!(pixel(&pixels, width, (92, 25)), BLACK);

        // At the bottom-right corner, the label moves back into the frame
        let mut pixels = vec![0; width * height * 3];
        let mut image = Image::new(&mut pixels, width, height).unwrap();
        image.shape(&"line:1,1:0,1:a long label".parse().unwrap());
        assert_eq!(pixel(&pixels, width, (199, 90)), SHAPE_COLOR);
        assert_eq!(pixel(&pixels, width, (199, 89)), BLACK);
    }

    #[test]
    fn shapes_on_the_borders_stay_in_the_frame() {
        // Corners, a 1-pixel image and large frames don't panic
        for (width, height) in [(64, 48), (1, 1), (1920, 1080)] {
            let mut pixels = vec![0; width * height * 3];
            let mut image = Image::new(&mut pixels, width, height).unwrap();
            image.shapes(&[
                "poly:0,0:1,0:1,1:0,1:corners".parse().unwrap(),
                "line:1,1:0,0:1,1".parse().unwrap(),
            ]);
            assert_eq!(pixel(&pixels, width, (width - 1, height - 1)), SHAPE_COLOR);
        }
    }
}
