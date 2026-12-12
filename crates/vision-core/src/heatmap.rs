//! Footpoint density heatmap accumulator and color-mapped PNG overlay renderer.

use std::path::Path;

use anyhow::Result;

use crate::privacy::save_png;
use crate::types::{BBox, RgbFrame};

pub struct FootpointHeatmap {
    pub width: u32,
    pub height: u32,
    grid: Vec<f32>,
    bg_frame: Option<RgbFrame>,
}

impl FootpointHeatmap {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            grid: vec![0.0; (width as usize) * (height as usize)],
            bg_frame: None,
        }
    }

    pub fn ensure_background(&mut self, anonymized_frame: &RgbFrame) {
        if self.bg_frame.is_none()
            && anonymized_frame.width == self.width
            && anonymized_frame.height == self.height
        {
            self.bg_frame = Some(anonymized_frame.clone());
        }
    }

    pub fn accumulate(&mut self, customer_boxes: &[BBox]) {
        let w = self.width as i32;
        let h = self.height as i32;
        let radius: i32 = 20;
        let r2 = (radius * radius) as f32;

        for b in customer_boxes {
            let (fx, fy) = b.foot_point();
            let cx = fx.round() as i32;
            let cy = fy.round() as i32;
            let y_min = (cy - radius).max(0);
            let y_max = (cy + radius).min(h - 1);
            let x_min = (cx - radius).max(0);
            let x_max = (cx + radius).min(w - 1);

            for y in y_min..=y_max {
                let dy = (y - cy) as f32;
                let row_off = (y as usize) * (self.width as usize);
                for x in x_min..=x_max {
                    let dx = (x - cx) as f32;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r2 {
                        let weight = 1.0 - (d2 / r2);
                        self.grid[row_off + (x as usize)] += weight;
                    }
                }
            }
        }
    }

    pub fn render_frame(&self) -> RgbFrame {
        let mut out = self
            .bg_frame
            .clone()
            .unwrap_or_else(|| RgbFrame::blank(self.width, self.height));
        let max_val = self
            .grid
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
            .max(1e-5);

        for (i, &val) in self.grid.iter().enumerate() {
            let norm = (val / max_val).clamp(0.0, 1.0);
            if norm < 0.06 {
                continue;
            }
            let color = turbo_colormap(norm);
            let alpha = (0.25 + 0.50 * norm).clamp(0.0, 0.78);
            let p = i * 3;
            out.data[p] = ((1.0 - alpha) * (out.data[p] as f32) + alpha * (color[0] as f32)) as u8;
            out.data[p + 1] =
                ((1.0 - alpha) * (out.data[p + 1] as f32) + alpha * (color[1] as f32)) as u8;
            out.data[p + 2] =
                ((1.0 - alpha) * (out.data[p + 2] as f32) + alpha * (color[2] as f32)) as u8;
        }
        out
    }

    pub fn write_png(&self, path: &Path) -> Result<()> {
        let rendered = self.render_frame();
        save_png(&rendered, path)
    }
}

fn turbo_colormap(t: f32) -> [u8; 3] {
    if t < 0.33 {
        let k = t / 0.33;
        [
            (30.0 + 40.0 * k) as u8,
            (90.0 + 140.0 * k) as u8,
            (220.0 - 30.0 * k) as u8,
        ]
    } else if t < 0.66 {
        let k = (t - 0.33) / 0.33;
        [
            (70.0 + 175.0 * k) as u8,
            (230.0 - 40.0 * k) as u8,
            (190.0 - 150.0 * k) as u8,
        ]
    } else {
        let k = (t - 0.66) / 0.34;
        [
            245,
            (190.0 - 145.0 * k).max(30.0) as u8,
            (40.0 - 20.0 * k).max(15.0) as u8,
        ]
    }
}
