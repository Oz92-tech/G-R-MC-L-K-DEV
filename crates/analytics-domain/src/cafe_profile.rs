//! Cafe Scenario Engine: 3-state Table Lifecycle (`Empty` -> `Occupied` -> `NeedsCleaning`),
//! decaying heat hysteresis, staff exclusion, waiter wait timer, Next Free Table ETA, and Smart Table sensor fusion.

use std::collections::{HashMap, HashSet};

use vision_core::types::TrackedPerson;

use crate::geometry::point_in_polygon;
use crate::models::{
    ActuatorAction, AlertEvent, AnalyticsSettings, CafeSummary, NextFreeTableEta, RegionConfig,
    RegionKind, TableMetric, TableStatus,
};

#[derive(Debug, Clone, Default)]
pub struct TableSensorInput {
    pub load_grams: Option<f32>,
    pub waiter_call: bool,
}

struct TableRuntime {
    id: String,
    name: String,
    polygon: Vec<[f32; 2]>,
    status: TableStatus,
    heat_score: f32,
    presence_sec: f32,
    absence_sec: f32,
    current_session_sec: f32,
    waiter_wait_sec: f32,
    served_in_session: bool,
    service_alert_fired: bool,
    turnover_count: u32,
    occupied_total_sec: f32,
    visitors: HashSet<u64>,
    current_customers: u32,
    sensor: TableSensorInput,
    last_led_color: String,
}

pub struct CafeEngine {
    tables: Vec<TableRuntime>,
    exclusion_polys: Vec<Vec<[f32; 2]>>,
    staff_hits: HashMap<u64, (u32, u32)>,
    locked_staff: HashSet<u64>,
    confirmed_customers: HashSet<u64>,
    customer_frames: HashMap<u64, u32>,
    total_elapsed_sec: f32,
}

impl CafeEngine {
    pub fn new(regions: &[RegionConfig]) -> Self {
        let mut engine = Self {
            tables: Vec::new(),
            exclusion_polys: Vec::new(),
            staff_hits: HashMap::new(),
            locked_staff: HashSet::new(),
            confirmed_customers: HashSet::new(),
            customer_frames: HashMap::new(),
            total_elapsed_sec: 0.0,
        };
        engine.reload_regions(regions);
        engine
    }

    pub fn reload_regions(&mut self, regions: &[RegionConfig]) {
        self.exclusion_polys = regions
            .iter()
            .filter(|r| r.kind == RegionKind::Exclusion)
            .map(|r| r.polygon.clone())
            .collect();

        let mut next_tables = Vec::new();
        for r in regions.iter().filter(|r| r.kind == RegionKind::Table) {
            if let Some(existing) = self.tables.iter().find(|t| t.id == r.id) {
                next_tables.push(TableRuntime {
                    polygon: r.polygon.clone(),
                    name: r.name.clone(),
                    ..existing.clone_meta()
                });
            } else {
                next_tables.push(TableRuntime {
                    id: r.id.clone(),
                    name: r.name.clone(),
                    polygon: r.polygon.clone(),
                    status: TableStatus::Empty,
                    heat_score: 0.0,
                    presence_sec: 0.0,
                    absence_sec: 0.0,
                    current_session_sec: 0.0,
                    waiter_wait_sec: 0.0,
                    served_in_session: false,
                    service_alert_fired: false,
                    turnover_count: 0,
                    occupied_total_sec: 0.0,
                    visitors: HashSet::new(),
                    current_customers: 0,
                    sensor: TableSensorInput::default(),
                    last_led_color: "green".to_string(),
                });
            }
        }
        self.tables = next_tables;
    }

    pub fn update_table_sensor(&mut self, table_id: &str, input: TableSensorInput) -> bool {
        if let Some(t) = self.tables.iter_mut().find(|t| t.id == table_id) {
            t.sensor = input;
            return true;
        }
        false
    }

    pub fn mark_table_cleaned(&mut self, table_id: &str) -> Option<ActuatorAction> {
        let t = self.tables.iter_mut().find(|t| t.id == table_id)?;
        t.status = TableStatus::Empty;
        t.heat_score = 0.0;
        t.presence_sec = 0.0;
        t.absence_sec = 0.0;
        t.current_session_sec = 0.0;
        t.waiter_wait_sec = 0.0;
        t.sensor.waiter_call = false;
        t.last_led_color = "green".to_string();
        Some(ActuatorAction::SetTableLed {
            table_id: t.id.clone(),
            color: "green".to_string(),
            reason: "Masa temizlendi onaylandi".to_string(),
        })
    }

    pub fn step(
        &mut self,
        persons: &[TrackedPerson],
        frame_w: u32,
        frame_h: u32,
        dt_sec: f32,
        settings: &AnalyticsSettings,
        alerts_out: &mut Vec<AlertEvent>,
        actions_out: &mut Vec<ActuatorAction>,
    ) -> HashSet<u64> {
        self.total_elapsed_sec += dt_sec;

        // 1. Identify staff in exclusion zones (check both foot & head so counter-occluded baristas are caught!)
        let mut frame_excluded: HashSet<u64> = self.locked_staff.clone();
        for p in persons {
            let foot = p.bbox.norm_foot(frame_w, frame_h);
            let head = p.bbox.norm_head(frame_w, frame_h);
            let in_excl = self.exclusion_polys.iter().any(|poly| {
                if point_in_polygon(foot, poly) {
                    return true;
                }
                // Only match by head if the person's bbox bottom (foot.y) terminates at/near the counter,
                // preventing tall customers standing in FRONT of the counter from being excluded!
                let poly_max_y = poly
                    .iter()
                    .map(|p| p[1])
                    .fold(0.0f32, f32::max);
                point_in_polygon(head, poly) && foot.1 <= poly_max_y + 0.08
            });
            let entry = self.staff_hits.entry(p.track_id).or_insert((0, 0));
            entry.1 += 1;
            if in_excl {
                entry.0 += 1;
                if dt_sec >= 5.0 {
                    // Sparse keyframe-seek mode: exclude immediately on this frame
                    frame_excluded.insert(p.track_id);
                }
            }
            if entry.0 >= 3 && (entry.0 * 2 >= entry.1) {
                self.locked_staff.insert(p.track_id);
                frame_excluded.insert(p.track_id);
                self.confirmed_customers.remove(&p.track_id);
            } else if entry.1 >= 3 && !self.locked_staff.contains(&p.track_id) {
                self.confirmed_customers.insert(p.track_id);
                *self.customer_frames.entry(p.track_id).or_insert(0) += 1;
            }
        }

        // 2. Step each table's 3-state machine + decaying heat score + sensor fusion
        let staff_positions: Vec<(f32, f32)> = persons
            .iter()
            .filter(|p| frame_excluded.contains(&p.track_id))
            .map(|p| p.bbox.norm_foot(frame_w, frame_h))
            .collect();

        for t in &mut self.tables {
            let mut present_customers = Vec::new();
            for p in persons {
                if frame_excluded.contains(&p.track_id) {
                    continue;
                }
                let foot = p.bbox.norm_foot(frame_w, frame_h);
                let head = p.bbox.norm_head(frame_w, frame_h);
                if point_in_polygon(foot, &t.polygon) || point_in_polygon(head, &t.polygon) {
                    present_customers.push(p.track_id);
                }
            }

            t.current_customers = present_customers.len() as u32;
            for &cid in &present_customers {
                t.visitors.insert(cid);
            }

            // Exponentially decaying occupancy heat score (hysteresis 0.42 / 0.22)
            let target = if t.current_customers > 0 { 1.0 } else { 0.0 };
            let alpha = (dt_sec / 3.5).clamp(0.05, 0.50);
            t.heat_score = ((1.0 - alpha) * t.heat_score + alpha * target).clamp(0.0, 1.0);

            // Check if a staff member came near the table polygon (waiter service visit)
            let staff_near = staff_positions
                .iter()
                .any(|&sp| near_polygon(sp, &t.polygon, 0.05));

            if t.current_customers > 0 {
                t.presence_sec += dt_sec;
                t.absence_sec = 0.0;
                if t.status != TableStatus::Occupied
                    && (t.presence_sec >= settings.occupy_debounce_sec || t.heat_score >= 0.42)
                {
                    t.status = TableStatus::Occupied;
                    t.current_session_sec = t.presence_sec;
                    t.waiter_wait_sec = 0.0;
                    t.served_in_session = false;
                    t.service_alert_fired = false;
                } else if t.status == TableStatus::Occupied {
                    t.current_session_sec += dt_sec;
                    t.occupied_total_sec += dt_sec;
                }
            } else {
                t.absence_sec += dt_sec;
                t.presence_sec = 0.0;
                if t.status == TableStatus::Occupied {
                    // Keep advancing session timer during brief occlusion debounce
                    t.current_session_sec += dt_sec;
                    t.occupied_total_sec += dt_sec;
                    if t.absence_sec >= settings.vacate_debounce_sec && t.heat_score <= 0.22 {
                        let has_dishes_on_sensor = settings.sensor_fusion_enabled
                            && t.sensor.load_grams.unwrap_or(0.0) >= 80.0;
                        if t.current_session_sec >= settings.min_session_for_clean_sec
                            || has_dishes_on_sensor
                        {
                            t.status = TableStatus::NeedsCleaning;
                            t.turnover_count += 1;
                            alerts_out.push(AlertEvent {
                                severity: "medium".to_string(),
                                category: "Masa Temizlik".to_string(),
                                title: format!("{} temizlenmeli", t.name),
                                detail: format!(
                                    "{:.0} sn oturum tamamlandi; yeni musteri oncesi masa toplanmali.",
                                    t.current_session_sec
                                ),
                                timestamp_label: format!("{:.0}s", self.total_elapsed_sec),
                            });
                        } else {
                            t.status = TableStatus::Empty;
                        }
                        t.current_session_sec = 0.0;
                        t.waiter_wait_sec = 0.0;
                    }
                } else if t.status == TableStatus::Empty
                    && settings.sensor_fusion_enabled
                    && t.sensor.load_grams.unwrap_or(0.0) >= 150.0
                {
                    // Load cell detects uncollected tray/cups left on table
                    t.status = TableStatus::NeedsCleaning;
                }
            }

            // Waiter service wait logic
            if t.status == TableStatus::Occupied {
                if staff_near {
                    t.served_in_session = true;
                    t.waiter_wait_sec = 0.0;
                    t.sensor.waiter_call = false;
                } else if !t.served_in_session {
                    t.waiter_wait_sec += dt_sec;
                    if t.waiter_wait_sec >= settings.service_wait_alert_sec
                        && !t.service_alert_fired
                    {
                        t.service_alert_fired = true;
                        alerts_out.push(AlertEvent {
                            severity: "high".to_string(),
                            category: "Garson Servis".to_string(),
                            title: format!("{} servis bekliyor", t.name),
                            detail: format!(
                                "Musteri {:.0} saniyedir garson servisi bekliyor.",
                                t.waiter_wait_sec
                            ),
                            timestamp_label: format!("{:.0}s", self.total_elapsed_sec),
                        });
                    }
                }
            }

            // Closed-loop physical Smart Table RGB LED color decision
            let target_led = if t.sensor.waiter_call
                || (t.status == TableStatus::Occupied
                    && t.waiter_wait_sec >= settings.service_wait_alert_sec)
            {
                "red"
            } else {
                match t.status {
                    TableStatus::Empty => "green",
                    TableStatus::Occupied => "blue",
                    TableStatus::NeedsCleaning => "amber",
                }
            };
            if target_led != t.last_led_color {
                t.last_led_color = target_led.to_string();
                actions_out.push(ActuatorAction::SetTableLed {
                    table_id: t.id.clone(),
                    color: t.last_led_color.clone(),
                    reason: format!("{} durum degisimi", t.name),
                });
            }
        }

        frame_excluded
    }

    pub fn build_summary(
        &self,
        expected_dwell_sec: f32,
        pos_revenue_try: Option<f32>,
        active_pos_hours: u32,
    ) -> CafeSummary {
        let total = self.tables.len() as u32;
        let mut empty = 0u32;
        let mut occupied = 0u32;
        let mut cleaning = 0u32;
        let mut service = 0u32;
        let mut turnovers = 0u32;
        let mut metrics = Vec::with_capacity(self.tables.len());

        let denom_sec = self.total_elapsed_sec.max(1.0);
        for t in &self.tables {
            match t.status {
                TableStatus::Empty => empty += 1,
                TableStatus::Occupied => occupied += 1,
                TableStatus::NeedsCleaning => cleaning += 1,
            }
            let needs_service =
                t.sensor.waiter_call || (t.status == TableStatus::Occupied && t.service_alert_fired);
            if needs_service {
                service += 1;
            }
            turnovers += t.turnover_count;
            let occ_pct = ((t.occupied_total_sec / denom_sec) * 100.0).clamp(0.0, 100.0);
            let avg_dwell = if !t.visitors.is_empty() {
                (t.occupied_total_sec / (t.visitors.len() as f32)).round()
            } else {
                0.0
            };
            metrics.push(TableMetric {
                table_id: t.id.clone(),
                name: t.name.clone(),
                status: t.status,
                current_customers: t.current_customers,
                customer_count: t.visitors.len() as u32,
                turnover_count: t.turnover_count,
                current_session_sec: (t.current_session_sec * 10.0).round() / 10.0,
                waiter_wait_sec: (t.waiter_wait_sec * 10.0).round() / 10.0,
                needs_service,
                avg_dwell_sec: avg_dwell,
                occupancy_pct: (occ_pct * 10.0).round() / 10.0,
                heat_score: (t.heat_score * 100.0).round() / 100.0,
                sensor_load_grams: t.sensor.load_grams,
                waiter_call_active: t.sensor.waiter_call,
                led_color: t.last_led_color.clone(),
            });
        }

        let occ_ratio = if total > 0 {
            (((occupied as f32) / (total as f32)) * 1000.0).round() / 10.0
        } else {
            0.0
        };

        let next_free = compute_next_free_eta(&metrics, expected_dwell_sec);
        let revpash_try = match (pos_revenue_try, total > 0) {
            (Some(rev), true) if rev > 0.0 => {
                let hrs = active_pos_hours.max(1) as f32;
                Some(((rev / ((total as f32) * hrs)) * 100.0).round() / 100.0)
            }
            _ => None,
        };

        CafeSummary {
            tables_total: total,
            tables_empty: empty,
            tables_occupied: occupied,
            tables_needs_cleaning: cleaning,
            tables_needs_service: service,
            table_occupancy_pct: occ_ratio,
            total_turnovers: turnovers,
            customer_count: self.confirmed_customers.len() as u32,
            excluded_count: self.locked_staff.len() as u32,
            revpash_try,
            next_free_table: next_free,
            tables: metrics,
        }
    }
}

impl TableRuntime {
    fn clone_meta(&self) -> Self {
        Self {
            id: self.id.clone(),
            name: self.name.clone(),
            polygon: self.polygon.clone(),
            status: self.status,
            heat_score: self.heat_score,
            presence_sec: self.presence_sec,
            absence_sec: self.absence_sec,
            current_session_sec: self.current_session_sec,
            waiter_wait_sec: self.waiter_wait_sec,
            served_in_session: self.served_in_session,
            service_alert_fired: self.service_alert_fired,
            turnover_count: self.turnover_count,
            occupied_total_sec: self.occupied_total_sec,
            visitors: self.visitors.clone(),
            current_customers: self.current_customers,
            sensor: self.sensor.clone(),
            last_led_color: self.last_led_color.clone(),
        }
    }
}

fn near_polygon(pt: (f32, f32), poly: &[[f32; 2]], margin: f32) -> bool {
    if point_in_polygon(pt, poly) {
        return true;
    }
    poly.iter()
        .any(|v| ((pt.0 - v[0]).powi(2) + (pt.1 - v[1]).powi(2)).sqrt() <= margin)
}

fn compute_next_free_eta(tables: &[TableMetric], expected_dwell_sec: f32) -> Option<NextFreeTableEta> {
    if let Some(empty) = tables.iter().find(|t| t.status == TableStatus::Empty) {
        return Some(NextFreeTableEta {
            table_id: empty.table_id.clone(),
            name: empty.name.clone(),
            status: TableStatus::Empty,
            eta_sec: 0,
            eta_label: "Hemen musait".to_string(),
            reason: "Masa su an bos".to_string(),
        });
    }
    if let Some(clean) = tables
        .iter()
        .find(|t| t.status == TableStatus::NeedsCleaning)
    {
        return Some(NextFreeTableEta {
            table_id: clean.table_id.clone(),
            name: clean.name.clone(),
            status: TableStatus::NeedsCleaning,
            eta_sec: 90,
            eta_label: "~1.5 dk (Temizlik)".to_string(),
            reason: "Garson topladiktan hemen sonra hazir".to_string(),
        });
    }
    tables
        .iter()
        .filter(|t| t.status == TableStatus::Occupied)
        .max_by(|a, b| {
            a.current_session_sec
                .partial_cmp(&b.current_session_sec)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|longest| {
            let rem = (expected_dwell_sec - longest.current_session_sec).max(60.0) as u32;
            NextFreeTableEta {
                table_id: longest.table_id.clone(),
                name: longest.name.clone(),
                status: TableStatus::Occupied,
                eta_sec: rem,
                eta_label: format!("~{} dk", (rem / 60).max(1)),
                reason: "En uzun suredir oturan masa".to_string(),
            }
        })
}
