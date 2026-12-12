//! Unified `SpatialSession` composing DoorLineCounter, CafeEngine, MarketEngine, and region metrics.

use std::collections::{HashMap, HashSet};

use chrono::Utc;
use vision_core::types::TrackedPerson;

use crate::cafe_profile::{CafeEngine, TableSensorInput};
use crate::door_counter::DoorLineCounter;
use crate::geometry::point_in_polygon;
use crate::market_profile::MarketEngine;
use crate::models::{
    ActuatorAction, AlertEvent, AnalyticsSettings, BusinessProfile, DoorLineConfig, RegionConfig,
    RegionKind, RegionOccupancyMetric, SpatialAnalyticsSnapshot, TimelinePoint,
};

pub struct SpatialSession {
    pub camera_id: String,
    pub camera_name: String,
    pub profile: BusinessProfile,
    pub source_type: String,
    pub has_source_video: bool,
    pub source_video: String,
    pub model_label: String,
    pub settings: AnalyticsSettings,
    regions: Vec<RegionConfig>,
    door: DoorLineCounter,
    cafe: CafeEngine,
    market: MarketEngine,
    processed_frames: u32,
    effective_fps: f32,
    peak_occupancy: u32,
    current_occupancy: u32,
    track_frames: HashMap<u64, u32>,
    region_visitors: HashMap<String, HashMap<u64, u32>>,
    region_current: HashMap<String, u32>,
    region_peak: HashMap<String, u32>,
    timeline: Vec<TimelinePoint>,
    alerts: Vec<AlertEvent>,
    pending_actions: Vec<ActuatorAction>,
}

impl SpatialSession {
    pub fn new(
        camera_id: String,
        camera_name: String,
        profile: BusinessProfile,
        source_type: String,
        has_source_video: bool,
        source_video: String,
        model_label: String,
        effective_fps: f32,
        regions: Vec<RegionConfig>,
        door_line: Option<DoorLineConfig>,
        settings: AnalyticsSettings,
    ) -> Self {
        let cafe = CafeEngine::new(&regions);
        let market = MarketEngine::new(&regions);
        Self {
            camera_id,
            camera_name,
            profile,
            source_type,
            has_source_video,
            source_video,
            model_label,
            settings,
            regions,
            door: DoorLineCounter::new(door_line),
            cafe,
            market,
            processed_frames: 0,
            effective_fps: effective_fps.max(0.001),
            peak_occupancy: 0,
            current_occupancy: 0,
            track_frames: HashMap::new(),
            region_visitors: HashMap::new(),
            region_current: HashMap::new(),
            region_peak: HashMap::new(),
            timeline: Vec::new(),
            alerts: vec![AlertEvent {
                severity: "info".to_string(),
                category: "KVKK 6698".to_string(),
                title: "Cihaz Uzerinde Yuz Anonimlestirme Aktif".to_string(),
                detail: "Tum karelerde bas bolgesi Rust motorunda anlik maskelenmektedir."
                    .to_string(),
                timestamp_label: "0s".to_string(),
            }],
            pending_actions: Vec::new(),
        }
    }

    pub fn regions(&self) -> &[RegionConfig] {
        &self.regions
    }

    pub fn reload_layout(
        &mut self,
        profile: BusinessProfile,
        regions: Vec<RegionConfig>,
        door_line: Option<DoorLineConfig>,
    ) {
        self.profile = profile;
        self.cafe.reload_regions(&regions);
        self.market.reload_regions(&regions);
        self.door.set_config(door_line);
        self.regions = regions;
    }

    pub fn reload_settings(&mut self, settings: AnalyticsSettings) {
        self.settings = settings;
    }

    pub fn record_door_tof(&mut self, entries_delta: u32, exits_delta: u32) {
        self.door.record_tof_sensor_delta(entries_delta, exits_delta);
    }

    pub fn update_table_sensor(&mut self, table_id: &str, input: TableSensorInput) -> bool {
        self.cafe.update_table_sensor(table_id, input)
    }

    pub fn mark_table_cleaned(&mut self, table_id: &str) -> bool {
        if let Some(act) = self.cafe.mark_table_cleaned(table_id) {
            self.pending_actions.push(act);
            return true;
        }
        false
    }

    pub fn drain_pending_actions(&mut self) -> Vec<ActuatorAction> {
        std::mem::take(&mut self.pending_actions)
    }

    pub fn step_frame(
        &mut self,
        persons: &[TrackedPerson],
        frame_w: u32,
        frame_h: u32,
    ) -> HashSet<u64> {
        let dt_sec = 1.0 / self.effective_fps.max(1.0);
        let t_sec = (self.processed_frames as f32) * dt_sec;
        let step_every = (self.effective_fps.round() as u32).max(1);
        let record_point = self.processed_frames % step_every == 0;
        self.step_frame_at(persons, frame_w, frame_h, t_sec, dt_sec, record_point)
    }

    pub fn step_frame_at(
        &mut self,
        persons: &[TrackedPerson],
        frame_w: u32,
        frame_h: u32,
        t_sec: f32,
        dt_sec: f32,
        record_point: bool,
    ) -> HashSet<u64> {
        let safe_dt = dt_sec.clamp(0.05, 60.0);

        let excluded_ids = self.cafe.step(
            persons,
            frame_w,
            frame_h,
            safe_dt,
            &self.settings,
            &mut self.alerts,
            &mut self.pending_actions,
        );

        self.door
            .update(persons, &excluded_ids, frame_w, frame_h, t_sec);

        let customers: Vec<TrackedPerson> = persons
            .iter()
            .filter(|p| !excluded_ids.contains(&p.track_id))
            .cloned()
            .collect();

        self.current_occupancy = customers.len() as u32;
        self.peak_occupancy = self.peak_occupancy.max(self.current_occupancy);
        for c in &customers {
            *self.track_frames.entry(c.track_id).or_insert(0) += 1;
        }

        // Exclude seated table customers from queue candidates in Cafe profile
        let queue_candidates: Vec<TrackedPerson> = if self.profile == BusinessProfile::Cafe {
            customers
                .iter()
                .filter(|c| {
                    let foot = c.bbox.norm_foot(frame_w, frame_h);
                    let head = c.bbox.norm_head(frame_w, frame_h);
                    !self.regions.iter().any(|r| {
                        r.kind == RegionKind::Table
                            && (point_in_polygon(foot, &r.polygon)
                                || point_in_polygon(head, &r.polygon))
                    })
                })
                .cloned()
                .collect()
        } else {
            customers.clone()
        };

        self.market.step(
            &queue_candidates,
            frame_w,
            frame_h,
            safe_dt,
            t_sec,
            &self.settings,
            &mut self.alerts,
            &mut self.pending_actions,
        );

        // Region occupancy & dwell accumulation
        for r in &self.regions {
            if r.kind == RegionKind::Exclusion {
                self.region_current.insert(r.id.clone(), 0);
                continue;
            }
            let mut count = 0u32;
            let vmap = self.region_visitors.entry(r.id.clone()).or_default();
            for c in &customers {
                let foot = c.bbox.norm_foot(frame_w, frame_h);
                let head = c.bbox.norm_head(frame_w, frame_h);
                if point_in_polygon(foot, &r.polygon) || point_in_polygon(head, &r.polygon) {
                    count += 1;
                    *vmap.entry(c.track_id).or_insert(0) += 1;
                }
            }
            self.region_current.insert(r.id.clone(), count);
            let peak = self.region_peak.entry(r.id.clone()).or_insert(0);
            *peak = (*peak).max(count);
        }

        if record_point {
            let m_sum = self.market.build_summary(&self.settings);
            let c_sum = self
                .cafe
                .build_summary(self.settings.expected_table_dwell_sec, None, 0);
            let d_sum = self.door.summary(self.settings.sensor_fusion_enabled);
            let region_counts: std::collections::BTreeMap<String, u32> = self
                .region_current
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect();
            let table_states: std::collections::BTreeMap<String, crate::models::TableStatus> =
                c_sum
                    .tables
                    .iter()
                    .map(|t| (t.table_id.clone(), t.status))
                    .collect();
            let footpoints: Vec<[f32; 2]> = customers
                .iter()
                .map(|c| {
                    let (fx, fy) = c.bbox.norm_foot(frame_w, frame_h);
                    [(fx * 1000.0).round() / 1000.0, (fy * 1000.0).round() / 1000.0]
                })
                .collect();
            let fw_f = frame_w.max(1) as f32;
            let fh_f = frame_h.max(1) as f32;
            let head_boxes: Vec<[f32; 4]> = persons
                .iter()
                .map(|p| {
                    let b = p.bbox;
                    let bw = b.width();
                    let bh = b.height().max(1.0);
                    let aspect = bw / bh;
                    // Seated / counter-occluded persons have taller proportional head region in bbox
                    let head_frac = if aspect >= 0.52 { 0.40 } else { 0.28 };
                    let head_h = (bh * head_frac).max(10.0);
                    let pad_x = bw * 0.12;
                    let x1 = (((b.x1 + pad_x) / fw_f).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                    let y1 = ((b.y1 / fh_f).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                    let x2 = (((b.x2 - pad_x) / fw_f).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                    let y2 = (((b.y1 + head_h) / fh_f).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
                    [x1, y1, x2.max(x1 + 0.025), y2.max(y1 + 0.04)]
                })
                .collect();
            self.timeline.push(TimelinePoint {
                sec: (t_sec * 100.0).round() / 100.0,
                label: format_hms(t_sec),
                total_people: self.current_occupancy,
                queue_len: m_sum.dynamic_queue.current_queue_length,
                tables_occupied: c_sum.tables_occupied,
                door_entries: d_sum.fused_entries,
                region_counts,
                table_states,
                footpoints,
                head_boxes,
                queue_chains: m_sum.dynamic_queue.active_chains_norm,
            });
            if self.timeline.len() > 600 {
                let drain_n = self.timeline.len() - 600;
                self.timeline.drain(0..drain_n);
            }
        }

        if self.alerts.len() > 50 {
            let drain_n = self.alerts.len() - 50;
            self.alerts.drain(0..drain_n);
        }

        self.processed_frames += 1;
        excluded_ids
    }

    pub fn snapshot(
        &self,
        pos_source: &str,
        pos_revenue_try: Option<f32>,
        active_pos_hours: u32,
    ) -> SpatialAnalyticsSnapshot {
        let dt_sec = 1.0 / self.effective_fps.max(0.001);
        let unique_visitors = self.track_frames.len() as u32;
        let avg_dwell_sec = if unique_visitors > 0 {
            let total_f: u32 = self.track_frames.values().sum();
            (((total_f as f32) * dt_sec / (unique_visitors as f32)) * 10.0).round() / 10.0
        } else {
            0.0
        };

        let mut regions_out = Vec::with_capacity(self.regions.len());
        let mut hottest = ("—".to_string(), 0u32);
        for r in &self.regions {
            let vmap = self.region_visitors.get(&r.id);
            let uvis = vmap.map_or(0, |m| m.len() as u32);
            let rdwell = match vmap {
                Some(m) if !m.is_empty() => {
                    let frames: u32 = m.values().sum();
                    (((frames as f32) * dt_sec / (m.len() as f32)) * 10.0).round() / 10.0
                }
                _ => 0.0,
            };
            if r.kind != RegionKind::Exclusion && uvis >= hottest.1 && uvis > 0 {
                hottest = (r.name.clone(), uvis);
            }
            regions_out.push(RegionOccupancyMetric {
                id: r.id.clone(),
                name: r.name.clone(),
                category: r.category.clone(),
                kind: r.kind,
                color_hex: r.color_hex.clone(),
                current_occupancy: *self.region_current.get(&r.id).unwrap_or(&0),
                unique_visitors: uvis,
                peak_occupancy: *self.region_peak.get(&r.id).unwrap_or(&0),
                avg_dwell_sec: rdwell,
                polygon: r.polygon.clone(),
            });
        }

        let cafe_sum = Some(self.cafe.build_summary(
            self.settings.expected_table_dwell_sec,
            pos_revenue_try,
            active_pos_hours,
        ));
        let market_sum = Some(self.market.build_summary(&self.settings));

        SpatialAnalyticsSnapshot {
            camera_id: self.camera_id.clone(),
            camera_name: self.camera_name.clone(),
            profile: self.profile,
            source_type: self.source_type.clone(),
            has_source_video: self.has_source_video,
            source_video: self.source_video.clone(),
            video_url: if self.has_source_video {
                Some(format!("/raw-media/{}", self.source_video))
            } else {
                None
            },
            heatmap_url: format!("/media/heatmap_{}.png", self.camera_id),
            snapshot_url: format!("/api/v1/cameras/{}/snapshot", self.camera_id),
            kvkk_anonymized: true,
            model_label: self.model_label.clone(),
            processed_frames: self.processed_frames,
            effective_fps: self.effective_fps,
            unique_visitors,
            current_occupancy: self.current_occupancy,
            peak_occupancy: self.peak_occupancy,
            avg_dwell_sec,
            hottest_region: hottest.0,
            pos_source: pos_source.to_string(),
            door_counter: self.door.summary(self.settings.sensor_fusion_enabled),
            regions: regions_out,
            timeline: self.timeline.clone(),
            cafe: cafe_sum,
            market: market_sum,
            alerts: self.alerts.clone(),
            pending_actions: self.pending_actions.clone(),
            updated_at: Utc::now().to_rfc3339(),
        }
    }
}

fn format_hms(sec: f32) -> String {
    let total = sec.max(0.0).round() as u32;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{:02}:{:02}:{:02}", h, m, s)
    } else {
        format!("{:02}:{:02}", m, s)
    }
}

/// Starter region presets used ONLY when a brand-new camera is initialized without custom polygons.
pub fn starter_regions(profile: BusinessProfile) -> Vec<RegionConfig> {
    match profile {
        BusinessProfile::Cafe => vec![
            RegionConfig {
                id: "tbl_01".to_string(),
                name: "Masa 01 (Pencere)".to_string(),
                category: "Salon Oturma".to_string(),
                kind: RegionKind::Table,
                color_hex: "#10B981".to_string(),
                capacity_alert: 4,
                polygon: vec![[0.08, 0.25], [0.42, 0.25], [0.42, 0.78], [0.08, 0.78]],
                sensor_node_id: Some("esp32_tbl_01".to_string()),
            },
            RegionConfig {
                id: "tbl_02".to_string(),
                name: "Masa 02 (Orta)".to_string(),
                category: "Salon Oturma".to_string(),
                kind: RegionKind::Table,
                color_hex: "#4F5D8A".to_string(),
                capacity_alert: 4,
                polygon: vec![[0.48, 0.25], [0.78, 0.25], [0.78, 0.78], [0.48, 0.78]],
                sensor_node_id: Some("esp32_tbl_02".to_string()),
            },
            RegionConfig {
                id: "bar_staff".to_string(),
                name: "Barista / Servis Bari".to_string(),
                category: "Personel Dislama".to_string(),
                kind: RegionKind::Exclusion,
                color_hex: "#8B5CF6".to_string(),
                capacity_alert: 0,
                polygon: vec![[0.82, 0.15], [0.98, 0.15], [0.98, 0.88], [0.82, 0.88]],
                sensor_node_id: None,
            },
        ],
        BusinessProfile::Market => vec![
            RegionConfig {
                id: "aisle_01".to_string(),
                name: "Reyon A — Taze & Icecek".to_string(),
                category: "Ana Koridor".to_string(),
                kind: RegionKind::Aisle,
                color_hex: "#4F5D8A".to_string(),
                capacity_alert: 6,
                polygon: vec![[0.06, 0.18], [0.46, 0.18], [0.46, 0.85], [0.06, 0.85]],
                sensor_node_id: None,
            },
            RegionConfig {
                id: "aisle_02".to_string(),
                name: "Reyon B — Atistirmalik".to_string(),
                category: "Orta Koridor".to_string(),
                kind: RegionKind::Aisle,
                color_hex: "#10B981".to_string(),
                capacity_alert: 6,
                polygon: vec![[0.50, 0.18], [0.82, 0.18], [0.82, 0.85], [0.50, 0.85]],
                sensor_node_id: None,
            },
        ],
    }
}
