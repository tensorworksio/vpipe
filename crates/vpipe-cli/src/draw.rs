//! Draws detections on a copy of a frame: a box, and a `class score` label above it
//! (`class #track_id score` for a tracked object), followed by the text read inside
//! the box, if any, and by the text read in its children (`parent_track_id`).
//!
//! Frames in shared memory are read-only, so this always works on a copy.

use crate::protocol::Detection;
use anyhow::{ensure, Result};
use font8x8::{UnicodeFonts, BASIC_FONTS};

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

/// The text drawn above a box: `car 0.91`, or `car #7 0.91` for a tracked object,
/// then the text read inside the box (`attributes.text`): `plate #7 0.91 AB123CD`
pub fn label(detection: &Detection) -> String {
    let mut label = match detection.track_id {
        Some(id) => format!("{} #{id} {:.2}", detection.class, detection.score),
        None => format!("{} {:.2}", detection.class, detection.score),
    };
    if let Some(text) = detection.text.as_deref().filter(|text| !text.is_empty()) {
        label.push(' ');
        label.push_str(text);
    }
    label
}

/// The labels of a frame's detections, in order: each one's [`label`], then, for a
/// tracked object, the text read in the detections attached to it (their
/// `parent_track_id` is its `track_id`): `car #3 0.91 AB123CD`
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
            for text in children.filter_map(|child| child.text.as_deref()) {
                if !text.is_empty() {
                    label.push(' ');
                    label.push_str(text);
                }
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
        }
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
        let mut plate = detection("plate", [0.0, 0.0, 10.0, 10.0]);
        plate.text = Some("AB123CD".to_string());
        assert_eq!(label(&plate), "plate 0.50 AB123CD");
        plate.track_id = Some(7);
        assert_eq!(label(&plate), "plate #7 0.50 AB123CD");
        plate.text = Some(String::new());
        assert_eq!(label(&plate), "plate #7 0.50");
    }

    #[test]
    fn a_tracked_object_ends_its_label_with_the_text_of_its_children() {
        let mut car = detection("car", [0.0, 0.0, 100.0, 50.0]);
        car.track_id = Some(3);
        let mut plate = detection("plate", [40.0, 30.0, 60.0, 40.0]);
        plate.track_id = Some(8);
        plate.parent_track_id = Some(3);
        plate.text = Some("AB123CD".to_string());
        let mut unread = plate.clone();
        unread.text = None;
        let mut other = plate.clone();
        other.parent_track_id = Some(4);
        other.text = Some("ZZ999ZZ".to_string());
        assert_eq!(
            labels(&[plate.clone(), car.clone(), unread, other]),
            [
                "plate #8 0.50 AB123CD",
                "car #3 0.50 AB123CD",
                "plate #8 0.50",
                "plate #8 0.50 ZZ999ZZ",
            ]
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
}
