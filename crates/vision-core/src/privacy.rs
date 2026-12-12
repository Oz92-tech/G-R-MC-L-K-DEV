//! KVKK 6698 head anonymization, lightweight HUD drawing, and JPEG/PNG encoding.

use std::io::Cursor;
use std::path::Path;

use anyhow::Result;
use image::{ImageFormat, RgbImage};

use crate::types::{BBox, RgbFrame, TrackedPerson};

/// Apply KVKK 6698 dynamic box blur to the top `head_ratio` (default 0.28) of every person box.
pub fn blur_person_heads(frame: &mut RgbFrame, boxes: &[BBox], head_ratio: f32) {
    let fw = frame.width as i32;
    let fh = frame.height as i32;
    if fw <= 2 || fh <= 2 {
        return;
    }

    for b in boxes {
        let x1 = (b.x1.floor() as i32).clamp(0, fw - 1);
        let y1 = (b.y1.floor() as i32).clamp(0, fh - 1);
        let x2 = (b.x2.ceil() as i32).clamp(0, fw);
        let head_h = ((b.y2 - b.y1) * head_ratio.clamp(0.15, 0.45)).ceil() as i32;
        let y2 = (y1 + head_h.max(8)).clamp(0, fh);

        let rw = (x2 - x1) as usize;
        let rh = (y2 - y1) as usize;
        if rw < 4 || rh < 4 {
            continue;
        }

        let radius = ((rw.min(rh) / 5).clamp(3, 18)) as i32;
        box_blur_roi(frame, x1 as usize, y1 as usize, rw, rh, radius as usize);
        // Second pass approximates smooth Gaussian blur with O(1) per-pixel cost.
        box_blur_roi(frame, x1 as usize, y1 as usize, rw, rh, radius as usize);
    }
}

fn box_blur_roi(frame: &mut RgbFrame, rx: usize, ry: usize, rw: usize, rh: usize, radius: usize) {
    let stride = (frame.width as usize) * 3;
    let mut tmp = vec![0u8; rw * rh * 3];

    // Horizontal pass
    for y in 0..rh {
        let src_row = (ry + y) * stride;
        let dst_row = y * rw * 3;
        for x in 0..rw {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(rw - 1);
            let count = (hi - lo + 1) as u32;
            let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
            for ix in lo..=hi {
                let p = src_row + (rx + ix) * 3;
                sr += frame.data[p] as u32;
                sg += frame.data[p + 1] as u32;
                sb += frame.data[p + 2] as u32;
            }
            let d = dst_row + x * 3;
            tmp[d] = (sr / count) as u8;
            tmp[d + 1] = (sg / count) as u8;
            tmp[d + 2] = (sb / count) as u8;
        }
    }

    // Vertical pass
    for x in 0..rw {
        for y in 0..rh {
            let lo = y.saturating_sub(radius);
            let hi = (y + radius).min(rh - 1);
            let count = (hi - lo + 1) as u32;
            let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
            for iy in lo..=hi {
                let s = (iy * rw + x) * 3;
                sr += tmp[s] as u32;
                sg += tmp[s + 1] as u32;
                sb += tmp[s + 2] as u32;
            }
            let dst = (ry + y) * stride + (rx + x) * 3;
            frame.data[dst] = (sr / count) as u8;
            frame.data[dst + 1] = (sg / count) as u8;
            frame.data[dst + 2] = (sb / count) as u8;
        }
    }
}

/// Draw clean person bounding outlines & polygon overlays onto an RGB frame.
pub fn render_clean_hud(
    frame: &mut RgbFrame,
    persons: &[TrackedPerson],
    excluded_ids: &[u64],
    polygons: &[(&[(f32, f32)], [u8; 3])],
) {
    let fw = frame.width as f32;
    let fh = frame.height as f32;

    for (poly, color) in polygons {
        if poly.len() >= 3 {
            for i in 0..poly.len() {
                let (x1, y1) = poly[i];
                let (x2, y2) = poly[(i + 1) % poly.len()];
                draw_line(
                    frame,
                    (x1 * fw) as i32,
                    (y1 * fh) as i32,
                    (x2 * fw) as i32,
                    (y2 * fh) as i32,
                    *color,
                );
            }
        }
    }

    for p in persons {
        let is_excl = excluded_ids.contains(&p.track_id);
        let color = if is_excl {
            [139, 92, 246] // Violet for staff/excluded
        } else {
            [79, 93, 138] // Catalox Slate-Indigo for customers
        };
        draw_rect(
            frame,
            p.bbox.x1 as i32,
            p.bbox.y1 as i32,
            p.bbox.x2 as i32,
            p.bbox.y2 as i32,
            color,
            2,
        );
    }
}

pub fn draw_rect(
    frame: &mut RgbFrame,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    color: [u8; 3],
    thickness: i32,
) {
    for t in 0..thickness.max(1) {
        draw_line(frame, x1 + t, y1 + t, x2 - t, y1 + t, color);
        draw_line(frame, x1 + t, y2 - t, x2 - t, y2 - t, color);
        draw_line(frame, x1 + t, y1 + t, x1 + t, y2 - t, color);
        draw_line(frame, x2 - t, y1 + t, x2 - t, y2 - t, color);
    }
}

pub fn draw_line(frame: &mut RgbFrame, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: [u8; 3]) {
    let fw = frame.width as i32;
    let fh = frame.height as i32;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        if x0 >= 0 && x0 < fw && y0 >= 0 && y0 < fh {
            let idx = ((y0 as usize) * (frame.width as usize) + (x0 as usize)) * 3;
            frame.data[idx] = color[0];
            frame.data[idx + 1] = color[1];
            frame.data[idx + 2] = color[2];
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

pub fn encode_jpeg(frame: &RgbFrame, quality: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity((frame.width * frame.height) as usize / 4);
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, quality);
    encoder.encode(
        &frame.data,
        frame.width,
        frame.height,
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(buf)
}

pub fn save_png(frame: &RgbFrame, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let img = RgbImage::from_raw(frame.width, frame.height, frame.data.clone())
        .ok_or_else(|| anyhow::anyhow!("Invalid frame dimensions for PNG"))?;
    img.save_with_format(path, ImageFormat::Png)?;
    Ok(())
}

pub fn save_jpeg(frame: &RgbFrame, path: &Path, quality: u8) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = encode_jpeg(frame, quality)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbFrame> {
    let img = image::load(Cursor::new(bytes), ImageFormat::Jpeg)?.to_rgb8();
    let (w, h) = img.dimensions();
    Ok(RgbFrame::new(w, h, img.into_raw()))
}
