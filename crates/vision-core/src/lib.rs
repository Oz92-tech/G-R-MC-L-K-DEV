//! `vision-core` — Low-memory Rust CV foundation (ONNX Runtime, ByteTrack, KVKK Blur, Heatmap, FFmpeg I/O).

pub mod detector;
pub mod heatmap;
pub mod privacy;
pub mod tracker;
pub mod types;
pub mod video_io;

#[cfg(test)]
mod tests {
    use super::heatmap::FootpointHeatmap;
    use super::privacy::blur_person_heads;
    use super::tracker::ByteTracker;
    use super::types::{BBox, Detection, RgbFrame, TrackingAnchor, PERSON_CLASS_ID};

    #[test]
    fn kvkk_head_blur_modifies_top_region_only() {
        let mut frame = RgbFrame::blank(100, 100);
        // Checkerboard high-frequency pattern inside person box
        for y in 10..90usize {
            for x in 20..60usize {
                let val = if (x + y) % 2 == 0 { 250 } else { 10 };
                let p = (y * 100 + x) * 3;
                frame.data[p] = val;
                frame.data[p + 1] = val;
                frame.data[p + 2] = val;
            }
        }
        let orig_leg = frame.data[(75 * 100 + 40) * 3];
        blur_person_heads(
            &mut frame,
            &[BBox {
                x1: 20.0,
                y1: 10.0,
                x2: 60.0,
                y2: 90.0,
            }],
            0.28,
        );
        let blurred_head = frame.data[(18 * 100 + 40) * 3];
        let after_leg = frame.data[(75 * 100 + 40) * 3];
        assert!(blurred_head > 60 && blurred_head < 200, "Head region must be smoothed");
        assert_eq!(orig_leg, after_leg, "Lower body outside head ratio must remain untouched");
    }

    #[test]
    fn bytetracker_persists_track_ids_across_frames() {
        let mut tracker = ByteTracker::new(10.0, TrackingAnchor::Head);
        let det1 = Detection {
            bbox: BBox { x1: 50.0, y1: 40.0, x2: 110.0, y2: 180.0 },
            confidence: 0.82,
            class_id: PERSON_CLASS_ID,
        };
        let t1 = tracker.update(&[det1]);
        assert_eq!(t1.len(), 1);
        let id1 = t1[0].track_id;

        let det2 = Detection {
            bbox: BBox { x1: 54.0, y1: 41.0, x2: 114.0, y2: 181.0 },
            confidence: 0.79,
            class_id: PERSON_CLASS_ID,
        };
        let t2 = tracker.update(&[det2]);
        assert_eq!(t2.len(), 1);
        assert_eq!(t2[0].track_id, id1);
    }

    #[test]
    fn heatmap_accumulates_and_renders() {
        let mut hm = FootpointHeatmap::new(80, 60);
        hm.accumulate(&[BBox { x1: 30.0, y1: 10.0, x2: 50.0, y2: 50.0 }]);
        let rendered = hm.render_frame();
        assert_eq!(rendered.width, 80);
        assert!(rendered.data.iter().any(|&v| v > 0));
    }
}
