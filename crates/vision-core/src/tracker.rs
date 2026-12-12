//! Lightweight two-stage ByteTrack multi-object tracker in pure Rust.

use crate::types::{BBox, Detection, TrackedPerson, TrackingAnchor, PERSON_CLASS_ID};

#[derive(Debug, Clone)]
struct TrackSlot {
    id: u64,
    bbox: BBox,
    vx: f32,
    vy: f32,
    confidence: f32,
    age_frames: u32,
    lost_frames: u32,
}

pub struct ByteTracker {
    next_id: u64,
    tracks: Vec<TrackSlot>,
    high_thresh: f32,
    low_thresh: f32,
    min_iou: f32,
    max_lost_frames: u32,
    pub anchor: TrackingAnchor,
}

impl ByteTracker {
    pub fn new(fps: f32, anchor: TrackingAnchor) -> Self {
        let max_lost = ((fps * 12.0).round() as u32).clamp(25, 180);
        Self {
            next_id: 1,
            tracks: Vec::new(),
            high_thresh: 0.35,
            low_thresh: 0.15,
            min_iou: 0.10,
            max_lost_frames: max_lost,
            anchor,
        }
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
    }

    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedPerson> {
        let person_dets: Vec<&Detection> = detections
            .iter()
            .filter(|d| d.class_id == PERSON_CLASS_ID && d.confidence >= self.low_thresh)
            .collect();

        // Predict track positions with smoothed velocity
        for tr in &mut self.tracks {
            tr.bbox.x1 += tr.vx;
            tr.bbox.x2 += tr.vx;
            tr.bbox.y1 += tr.vy;
            tr.bbox.y2 += tr.vy;
            tr.lost_frames += 1;
        }

        let mut high_dets = Vec::new();
        let mut low_dets = Vec::new();
        for d in person_dets {
            if d.confidence >= self.high_thresh {
                high_dets.push(d);
            } else {
                low_dets.push(d);
            }
        }

        let mut matched_tracks = vec![false; self.tracks.len()];
        let mut matched_high = vec![false; high_dets.len()];

        // Stage 1: Associate high-confidence detections
        self.associate_greedy(&high_dets, &mut matched_tracks, &mut matched_high);

        // Stage 2: Associate remaining tracks with low-confidence detections
        let mut matched_low = vec![false; low_dets.len()];
        self.associate_greedy(&low_dets, &mut matched_tracks, &mut matched_low);

        // Spawn new tracks for unmatched high-confidence detections
        for (di, det) in high_dets.iter().enumerate() {
            if !matched_high[di] {
                let id = self.next_id;
                self.next_id += 1;
                self.tracks.push(TrackSlot {
                    id,
                    bbox: det.bbox,
                    vx: 0.0,
                    vy: 0.0,
                    confidence: det.confidence,
                    age_frames: 1,
                    lost_frames: 0,
                });
            }
        }

        // Prune stale tracks (bounded memory for 24/7 streams!)
        let max_lost = self.max_lost_frames;
        self.tracks.retain(|t| t.lost_frames <= max_lost);

        self.tracks
            .iter()
            .filter(|t| t.lost_frames == 0)
            .map(|t| TrackedPerson {
                track_id: t.id,
                bbox: t.bbox,
                confidence: t.confidence,
                age_frames: t.age_frames,
            })
            .collect()
    }

    fn associate_greedy(
        &mut self,
        dets: &[&Detection],
        matched_tracks: &mut [bool],
        matched_dets: &mut [bool],
    ) {
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            if matched_tracks[ti] {
                continue;
            }
            let tr_box = match self.anchor {
                TrackingAnchor::Head => tr.bbox.upper_body_box(),
                TrackingAnchor::Body => tr.bbox,
            };
            for (di, det) in dets.iter().enumerate() {
                if matched_dets[di] {
                    continue;
                }
                let det_box = match self.anchor {
                    TrackingAnchor::Head => det.bbox.upper_body_box(),
                    TrackingAnchor::Body => det.bbox,
                };
                let score = match_score(&tr_box, &det_box);
                if score >= self.min_iou {
                    pairs.push((score, ti, di));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        for (_score, ti, di) in pairs {
            if matched_tracks[ti] || matched_dets[di] {
                continue;
            }
            matched_tracks[ti] = true;
            matched_dets[di] = true;
            let det = dets[di];
            let tr = &mut self.tracks[ti];
            let (old_cx, old_cy) = tr.bbox.center();
            let (new_cx, new_cy) = det.bbox.center();
            tr.vx = 0.6 * tr.vx + 0.4 * (new_cx - old_cx);
            tr.vy = 0.6 * tr.vy + 0.4 * (new_cy - old_cy);
            tr.bbox = det.bbox;
            tr.confidence = det.confidence;
            tr.age_frames += 1;
            tr.lost_frames = 0;
        }
    }
}

fn match_score(a: &BBox, b: &BBox) -> f32 {
    let iou = a.iou(b);
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    let dist = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
    let diag = (a.width().powi(2) + a.height().powi(2)).sqrt().max(24.0);
    let prox = (1.0 - dist / (diag * 1.6)).max(0.0) * 0.25;
    iou.max(prox)
}
