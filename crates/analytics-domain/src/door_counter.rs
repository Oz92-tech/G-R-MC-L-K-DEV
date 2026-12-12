//! Directional 2-point Door Line Counter with ToF / IR sensor fusion reconciliation.

use std::collections::{HashMap, HashSet};

use vision_core::types::TrackedPerson;

use crate::geometry::segment_crossing_sign;
use crate::models::{DoorCounterMetric, DoorLineConfig};

struct TrackGateState {
    last_pt: (f32, f32),
    cooldown_until_sec: f32,
}

pub struct DoorLineCounter {
    cfg: Option<DoorLineConfig>,
    states: HashMap<u64, TrackGateState>,
    camera_entries: u32,
    camera_exits: u32,
    sensor_entries: u32,
    sensor_exits: u32,
}

impl DoorLineCounter {
    pub fn new(cfg: Option<DoorLineConfig>) -> Self {
        Self {
            cfg,
            states: HashMap::new(),
            camera_entries: 0,
            camera_exits: 0,
            sensor_entries: 0,
            sensor_exits: 0,
        }
    }

    pub fn set_config(&mut self, cfg: Option<DoorLineConfig>) {
        self.cfg = cfg;
        self.states.clear();
    }

    pub fn record_tof_sensor_delta(&mut self, entries_delta: u32, exits_delta: u32) {
        self.sensor_entries = self.sensor_entries.saturating_add(entries_delta);
        self.sensor_exits = self.sensor_exits.saturating_add(exits_delta);
    }

    pub fn update(
        &mut self,
        persons: &[TrackedPerson],
        excluded_ids: &HashSet<u64>,
        frame_w: u32,
        frame_h: u32,
        t_sec: f32,
    ) {
        let Some(cfg) = &self.cfg else { return };
        if !cfg.enabled {
            return;
        }

        // Extend endpoints by 10% for doorway edge coverage
        let dx = cfg.end[0] - cfg.start[0];
        let dy = cfg.end[1] - cfg.start[1];
        let a = (cfg.start[0] - 0.10 * dx, cfg.start[1] - 0.10 * dy);
        let b = (cfg.end[0] + 0.10 * dx, cfg.end[1] + 0.10 * dy);
        let in_positive = cfg.in_direction != "right";

        for p in persons {
            if excluded_ids.contains(&p.track_id) {
                continue;
            }
            let anchor = p.bbox.norm_head(frame_w, frame_h);
            if let Some(st) = self.states.get_mut(&p.track_id) {
                if t_sec >= st.cooldown_until_sec {
                    if let Some(sign) = segment_crossing_sign(st.last_pt, anchor, a, b) {
                        let is_entry = if in_positive { sign > 0.0 } else { sign < 0.0 };
                        if is_entry {
                            self.camera_entries += 1;
                        } else {
                            self.camera_exits += 1;
                        }
                        st.cooldown_until_sec = t_sec + 1.5;
                    }
                }
                st.last_pt = anchor;
            } else {
                self.states.insert(
                    p.track_id,
                    TrackGateState {
                        last_pt: anchor,
                        cooldown_until_sec: 0.0,
                    },
                );
            }
        }

        if self.states.len() > 512 {
            let active: HashSet<u64> = persons.iter().map(|p| p.track_id).collect();
            self.states.retain(|id, _| active.contains(id));
        }
    }

    pub fn summary(&self, fusion_enabled: bool) -> DoorCounterMetric {
        let (enabled, name) = match &self.cfg {
            Some(c) => (c.enabled, c.name.clone()),
            None => (false, "Ana Giris Kapisi".to_string()),
        };
        // Weighted sensor fusion: when ToF hardware is reporting pulses, reconcile occlusion undercounts
        let (fused_in, fused_out) = if fusion_enabled && (self.sensor_entries > 0 || self.sensor_exits > 0) {
            let fin = ((0.45 * (self.camera_entries as f32) + 0.55 * (self.sensor_entries as f32))
                .round() as u32)
                .max(self.camera_entries.min(self.sensor_entries));
            let fout = ((0.45 * (self.camera_exits as f32) + 0.55 * (self.sensor_exits as f32))
                .round() as u32)
                .max(self.camera_exits.min(self.sensor_exits));
            (fin, fout)
        } else {
            (self.camera_entries, self.camera_exits)
        };

        DoorCounterMetric {
            enabled,
            name,
            camera_entries: self.camera_entries,
            camera_exits: self.camera_exits,
            sensor_tof_entries: self.sensor_entries,
            sensor_tof_exits: self.sensor_exits,
            fused_entries: fused_in,
            fused_exits: fused_out,
            net_inside: (fused_in as i32) - (fused_out as i32),
        }
    }
}
