//! Pluggable Object Detector: ONNX Runtime (`ort`) primary engine + real-pixel adaptive motion fallback.

use std::path::{Path, PathBuf};

use anyhow::Result;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use parking_lot::Mutex;
use tracing::{info, warn};

use crate::types::{
    BBox, Detection, RgbFrame, CHAIR_CLASS_ID, COUCH_CLASS_ID, DINING_TABLE_CLASS_ID,
    PERSON_CLASS_ID,
};

pub struct DetectorEngine {
    onnx: Option<Mutex<OnnxSessionWrap>>,
    fallback: Mutex<AdaptiveMotionDetector>,
    label: String,
}

struct OnnxSessionWrap {
    session: Session,
    input_size: u32,
    imagenet_norm: bool,
}

impl DetectorEngine {
    /// Discover `.onnx` model in `models_dir` (e.g. `rfdetr_nano.onnx` or `detector.onnx`);
    /// if absent, use real-pixel `AdaptiveMotionDetector` until user runs `tools/export_onnx.py`.
    pub fn load_or_fallback(models_dir: &Path) -> Self {
        if let Some(onnx_path) = find_first_onnx(models_dir) {
            match Self::try_load_onnx(&onnx_path) {
                Ok((wrap, name)) => {
                    info!("Loaded ONNX Runtime detector: {}", name);
                    return Self {
                        onnx: Some(Mutex::new(wrap)),
                        fallback: Mutex::new(AdaptiveMotionDetector::new()),
                        label: name,
                    };
                }
                Err(err) => {
                    warn!("Failed to load ONNX model {:?}: {:#}. Falling back to adaptive CV.", onnx_path, err);
                }
            }
        }
        Self {
            onnx: None,
            fallback: Mutex::new(AdaptiveMotionDetector::new()),
            label: "Rust Adaptive-CV (Place .onnx in v2/models for ONNX Runtime)".to_string(),
        }
    }

    fn try_load_onnx(path: &Path) -> Result<(OnnxSessionWrap, String)> {
        let env = ort::init()
            .with_name("retail_vision_v2")
            .build()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("detector.onnx");
        let is_rfdetr = fname.to_ascii_lowercase().contains("rfdetr");
        let input_size = if is_rfdetr { 384 } else { 640 };
        Ok((
            OnnxSessionWrap {
                session,
                input_size,
                imagenet_norm: is_rfdetr,
            },
            format!("ONNX Runtime ({})", fname),
        ))
    }

    pub fn model_label(&self) -> &str {
        &self.label
    }

    pub fn is_onnx(&self) -> bool {
        self.onnx.is_some()
    }

    /// Detect persons only (used by ByteTracker & live occupancy pipelines).
    pub fn detect(&self, frame: &RgbFrame, conf_threshold: f32) -> Vec<Detection> {
        self.detect_all(frame, conf_threshold)
            .into_iter()
            .filter(|d| d.class_id == PERSON_CLASS_ID)
            .collect()
    }

    /// Detect persons AND static cafe furniture (`chair`, `couch`, `dining table`) in one ONNX pass
    /// for zero-configuration Auto-Layout Discovery.
    pub fn detect_all(&self, frame: &RgbFrame, conf_threshold: f32) -> Vec<Detection> {
        if let Some(onnx_lock) = &self.onnx {
            let mut guard = onnx_lock.lock();
            match run_onnx_inference(&mut guard, frame, conf_threshold) {
                Ok(dets) => {
                    return suppress_human_conflicts(dets, frame.width, frame.height, conf_threshold);
                }
                Err(err) => {
                    warn!("ONNX inference error (falling back to CV): {:#}", err);
                }
            }
        }
        let dets = self.fallback.lock().detect(frame, conf_threshold);
        suppress_human_conflicts(dets, frame.width, frame.height, conf_threshold)
    }
}

fn find_first_onnx(models_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(models_dir).ok()?;
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("onnx"))
        .collect();
    paths.sort();
    paths.into_iter().next()
}

fn run_onnx_inference(
    wrap: &mut OnnxSessionWrap,
    frame: &RgbFrame,
    conf_threshold: f32,
) -> Result<Vec<Detection>> {
    let sz = wrap.input_size as usize;
    let mut nchw = vec![0.0f32; 3 * sz * sz];
    let plane = sz * sz;
    let fw = frame.width as usize;
    let fh = frame.height as usize;

    let mean = [0.485f32, 0.456f32, 0.406f32];
    let std = [0.229f32, 0.224f32, 0.225f32];

    for y in 0..sz {
        let sy = (y * fh / sz).min(fh.saturating_sub(1));
        for x in 0..sz {
            let sx = (x * fw / sz).min(fw.saturating_sub(1));
            let p = (sy * fw + sx) * 3;
            let idx = y * sz + x;
            let r = (frame.data[p] as f32) / 255.0;
            let g = (frame.data[p + 1] as f32) / 255.0;
            let b = (frame.data[p + 2] as f32) / 255.0;
            if wrap.imagenet_norm {
                nchw[idx] = (r - mean[0]) / std[0];
                nchw[plane + idx] = (g - mean[1]) / std[1];
                nchw[2 * plane + idx] = (b - mean[2]) / std[2];
            } else {
                nchw[idx] = r;
                nchw[plane + idx] = g;
                nchw[2 * plane + idx] = b;
            }
        }
    }

    let input_tensor = Tensor::from_array(([1usize, 3, sz, sz], nchw))?;
    let outputs = wrap.session.run(ort::inputs![input_tensor])?;
    if outputs.len() == 0 {
        return Ok(Vec::new());
    }

    let mut raw_dets = Vec::new();

    // Format A: RF-DETR 2-output format -> dets [1, N, 4] (norm cxcywh) + labels [1, N, 91] (logits)
    if outputs.len() >= 2 {
        let (box_shape, box_data) = outputs[0].try_extract_tensor::<f32>()?;
        let (lbl_shape, lbl_data) = outputs[1].try_extract_tensor::<f32>()?;
        let bdims: Vec<usize> = box_shape.iter().map(|&d| d as usize).collect();
        let ldims: Vec<usize> = lbl_shape.iter().map(|&d| d as usize).collect();
        if bdims.len() == 3 && bdims[2] == 4 && ldims.len() == 3 && ldims[1] == bdims[1] {
            let n = bdims[1];
            let num_classes = ldims[2];
            // In COCO-91 (RF-DETR / DETR): 1=person, 62=chair, 63=couch, 67=dining table.
            let target_classes: &[(usize, i32, f32)] = if num_classes >= 90 {
                &[
                    (1, PERSON_CLASS_ID, conf_threshold),
                    (62, CHAIR_CLASS_ID, (conf_threshold * 0.85).max(0.28)),
                    (63, COUCH_CLASS_ID, (conf_threshold * 0.85).max(0.28)),
                    (67, DINING_TABLE_CLASS_ID, (conf_threshold * 0.85).max(0.28)),
                ]
            } else {
                &[(0, PERSON_CLASS_ID, conf_threshold)]
            };
            let fw_f = frame.width as f32;
            let fh_f = frame.height as f32;
            for i in 0..n {
                let mut best_match: Option<(i32, f32)> = None;
                for &(coco_idx, out_cls, min_prob) in target_classes {
                    if coco_idx >= num_classes {
                        continue;
                    }
                    let logit = lbl_data[i * num_classes + coco_idx];
                    let prob = 1.0 / (1.0 + (-logit).exp());
                    if prob >= min_prob && best_match.is_none_or(|(_, p)| prob > p) {
                        best_match = Some((out_cls, prob));
                    }
                }
                let Some((out_cls, prob)) = best_match else {
                    continue;
                };
                let cx = box_data[i * 4] * fw_f;
                let cy = box_data[i * 4 + 1] * fh_f;
                let bw = box_data[i * 4 + 2] * fw_f;
                let bh = box_data[i * 4 + 3] * fh_f;
                let x1 = (cx - bw * 0.5).clamp(0.0, fw_f);
                let y1 = (cy - bh * 0.5).clamp(0.0, fh_f);
                let x2 = (cx + bw * 0.5).clamp(0.0, fw_f);
                let y2 = (cy + bh * 0.5).clamp(0.0, fh_f);
                if x2 > x1 + 2.0 && y2 > y1 + 2.0 {
                    raw_dets.push(Detection {
                        bbox: BBox { x1, y1, x2, y2 },
                        confidence: prob,
                        class_id: out_cls,
                    });
                }
            }
            return Ok(nms(raw_dets, 0.58));
        }
    }

    let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let scale_x = (frame.width as f32) / (sz as f32);
    let scale_y = (frame.height as f32) / (sz as f32);
    // Support standard exported [1, N, 6] ([x1, y1, x2, y2, score, class_id])
    // and [1, 84, N] (YOLO/RT-DETR transposed COCO-80 format).
    if dims.len() == 3 && dims[2] == 6 {
        let n = dims[1];
        for i in 0..n {
            let base = i * 6;
            let score = data[base + 4];
            if score < conf_threshold {
                continue;
            }
            let cls = data[base + 5].round() as i32;
            let mut x1 = data[base];
            let mut y1 = data[base + 1];
            let mut x2 = data[base + 2];
            let mut y2 = data[base + 3];
            if x2 <= 2.0 && y2 <= 2.0 {
                x1 *= frame.width as f32;
                x2 *= frame.width as f32;
                y1 *= frame.height as f32;
                y2 *= frame.height as f32;
            } else {
                x1 *= scale_x;
                x2 *= scale_x;
                y1 *= scale_y;
                y2 *= scale_y;
            }
            raw_dets.push(Detection {
                bbox: BBox { x1, y1, x2, y2 },
                confidence: score,
                class_id: cls,
            });
        }
    } else if dims.len() == 3 && dims[1] >= 5 && dims[2] > dims[1] {
        let channels = dims[1];
        let anchors = dims[2];
        for a in 0..anchors {
            let cx = data[a] * scale_x;
            let cy = data[anchors + a] * scale_y;
            let w = data[2 * anchors + a] * scale_x;
            let h = data[3 * anchors + a] * scale_y;
            let (mut best_cls, mut best_score) = (0i32, 0.0f32);
            for c in 4..channels {
                let s = data[c * anchors + a];
                if s > best_score {
                    best_score = s;
                    best_cls = (c - 4) as i32;
                }
            }
            if best_score >= conf_threshold {
                raw_dets.push(Detection {
                    bbox: BBox {
                        x1: cx - w * 0.5,
                        y1: cy - h * 0.5,
                        x2: cx + w * 0.5,
                        y2: cy + h * 0.5,
                    },
                    confidence: best_score,
                    class_id: best_cls,
                });
            }
        }
    }

    Ok(nms(raw_dets, 0.45))
}

fn nms(mut dets: Vec<Detection>, iou_thresh: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep: Vec<Detection> = Vec::new();
    for d in dets {
        let overlaps = keep
            .iter()
            .any(|k| k.class_id == d.class_id && k.bbox.iou(&d.bbox) > iou_thresh);
        if !overlaps {
            keep.push(d);
        }
    }
    keep
}

fn suppress_human_conflicts(
    dets: Vec<Detection>,
    frame_w: u32,
    frame_h: u32,
    conf_thresh: f32,
) -> Vec<Detection> {
    let frame_area = (frame_w.max(1) as f32) * (frame_h.max(1) as f32);
    dets.into_iter()
        .filter(|d| {
            if d.class_id != PERSON_CLASS_ID {
                let area_ratio = d.bbox.area() / frame_area;
                return d.confidence >= (conf_thresh * 0.80).max(0.25)
                    && area_ratio >= 0.003
                    && area_ratio <= 0.65;
            }
            if d.confidence < conf_thresh {
                return false;
            }
            let area_ratio = d.bbox.area() / frame_area;
            if area_ratio < 0.001 || area_ratio > 0.75 {
                return false;
            }
            let aspect = d.bbox.width() / d.bbox.height().max(1.0);
            !(aspect > 1.85 && d.confidence < 0.80)
        })
        .collect()
}

/// Real-pixel coarse grid adaptive foreground detector (zero external model weights required).
struct AdaptiveMotionDetector {
    bg_luma: Vec<f32>,
    grid_w: usize,
    grid_h: usize,
    initialized: bool,
}

impl AdaptiveMotionDetector {
    fn new() -> Self {
        Self {
            bg_luma: Vec::new(),
            grid_w: 64,
            grid_h: 36,
            initialized: false,
        }
    }

    fn detect(&mut self, frame: &RgbFrame, conf_threshold: f32) -> Vec<Detection> {
        let gw = self.grid_w;
        let gh = self.grid_h;
        if frame.width < 16 || frame.height < 16 {
            return Vec::new();
        }
        let mut curr = vec![0.0f32; gw * gh];
        let fw = frame.width as usize;
        let fh = frame.height as usize;

        for gy in 0..gh {
            let sy = (gy * fh / gh).min(fh - 1);
            for gx in 0..gw {
                let sx = (gx * fw / gw).min(fw - 1);
                let p = (sy * fw + sx) * 3;
                let luma = 0.299 * (frame.data[p] as f32)
                    + 0.587 * (frame.data[p + 1] as f32)
                    + 0.114 * (frame.data[p + 2] as f32);
                curr[gy * gw + gx] = luma;
            }
        }

        if !self.initialized || self.bg_luma.len() != gw * gh {
            self.bg_luma = curr;
            self.initialized = true;
            return Vec::new();
        }

        let mut mask = vec![false; gw * gh];
        for i in 0..(gw * gh) {
            let diff = (curr[i] - self.bg_luma[i]).abs();
            mask[i] = diff >= 20.0;
            // Slow background update on active cells so seated customers persist briefly
            let alpha = if mask[i] { 0.015 } else { 0.08 };
            self.bg_luma[i] = (1.0 - alpha) * self.bg_luma[i] + alpha * curr[i];
        }

        // Connected-components BFS on 64x36 foreground mask
        let mut visited = vec![false; gw * gh];
        let mut dets = Vec::new();
        let cell_w = (frame.width as f32) / (gw as f32);
        let cell_h = (frame.height as f32) / (gh as f32);

        for gy in 0..gh {
            for gx in 0..gw {
                let idx = gy * gw + gx;
                if !mask[idx] || visited[idx] {
                    continue;
                }
                let mut queue = vec![(gx, gy)];
                visited[idx] = true;
                let (mut min_x, mut max_x, mut min_y, mut max_y) = (gx, gx, gy, gy);
                let mut count = 0usize;

                while let Some((cx, cy)) = queue.pop() {
                    count += 1;
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);

                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let nx = cx as i32 + dx;
                            let ny = cy as i32 + dy;
                            if nx >= 0 && nx < gw as i32 && ny >= 0 && ny < gh as i32 {
                                let nidx = (ny as usize) * gw + (nx as usize);
                                if mask[nidx] && !visited[nidx] {
                                    visited[nidx] = true;
                                    queue.push((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                }

                if (4..=450).contains(&count) {
                    let bbox = BBox {
                        x1: (min_x as f32) * cell_w,
                        y1: (min_y as f32) * cell_h,
                        x2: ((max_x + 1) as f32) * cell_w,
                        y2: ((max_y + 1) as f32) * cell_h,
                    };
                    let conf = (0.45 + (count as f32 / 120.0).min(0.45)).max(conf_threshold);
                    dets.push(Detection {
                        bbox,
                        confidence: conf,
                        class_id: PERSON_CLASS_ID,
                    });
                }
            }
        }
        nms(dets, 0.35)
    }
}
