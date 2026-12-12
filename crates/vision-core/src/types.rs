//! Core vision types: RGB frames, normalized/pixel bounding boxes, detections, and tracked objects.

use serde::{Deserialize, Serialize};

pub const PERSON_CLASS_ID: i32 = 0;
pub const CHAIR_CLASS_ID: i32 = 56;
pub const COUCH_CLASS_ID: i32 = 57;
pub const DINING_TABLE_CLASS_ID: i32 = 60;

#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    /// Row-major packed RGB24 bytes (`width * height * 3`).
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Self {
        debug_assert_eq!(data.len(), (width as usize) * (height as usize) * 3);
        Self { width, height, data }
    }

    pub fn blank(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; (width as usize) * (height as usize) * 3],
        }
    }
}

/// Pixel-space bounding box `[x1, y1, x2, y2]`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }

    pub fn foot_point(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, self.y2)
    }

    pub fn head_center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, self.y1 + self.height() * 0.16)
    }

    pub fn upper_body_box(&self) -> BBox {
        let w = self.width();
        let h = self.height();
        let pad_x = w * 0.16;
        BBox {
            x1: self.x1 + pad_x,
            y1: self.y1,
            x2: self.x2 - pad_x,
            y2: self.y1 + h * 0.48,
        }
    }

    pub fn norm_foot(&self, frame_w: u32, frame_h: u32) -> (f32, f32) {
        let (fx, fy) = self.foot_point();
        (
            (fx / (frame_w.max(1) as f32)).clamp(0.0, 1.0),
            (fy / (frame_h.max(1) as f32)).clamp(0.0, 1.0),
        )
    }

    pub fn norm_head(&self, frame_w: u32, frame_h: u32) -> (f32, f32) {
        let (hx, hy) = self.head_center();
        (
            (hx / (frame_w.max(1) as f32)).clamp(0.0, 1.0),
            (hy / (frame_h.max(1) as f32)).clamp(0.0, 1.0),
        )
    }

    pub fn iou(&self, other: &BBox) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        if inter <= 0.0 {
            return 0.0;
        }
        let union = self.area() + other.area() - inter;
        if union <= 1e-6 {
            0.0
        } else {
            inter / union
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    pub bbox: BBox,
    pub confidence: f32,
    pub class_id: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackedPerson {
    pub track_id: u64,
    pub bbox: BBox,
    pub confidence: f32,
    pub age_frames: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackingAnchor {
    Head,
    Body,
}
