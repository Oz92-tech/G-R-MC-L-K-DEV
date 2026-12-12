//! Domain-agnostic spatial analytics DTOs (`Entity`, `Region`, `MetricRule`, `Action`) + Cafe & Market models.

use serde::{Deserialize, Serialize};
use vision_core::types::TrackingAnchor;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BusinessProfile {
    Cafe,
    Market,
}

impl BusinessProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cafe => "cafe",
            Self::Market => "market",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionKind {
    Table,
    Aisle,
    Exclusion,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionConfig {
    pub id: String,
    pub name: String,
    pub category: String,
    pub kind: RegionKind,
    pub color_hex: String,
    #[serde(default = "default_capacity")]
    pub capacity_alert: u32,
    pub polygon: Vec<[f32; 2]>,
    #[serde(default)]
    pub sensor_node_id: Option<String>,
}

fn default_capacity() -> u32 {
    4
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoorLineConfig {
    pub enabled: bool,
    pub name: String,
    pub start: [f32; 2],
    pub end: [f32; 2],
    #[serde(default = "default_in_dir")]
    pub in_direction: String,
    #[serde(default = "default_door_color")]
    pub color_hex: String,
}

fn default_in_dir() -> String {
    "left".to_string()
}

fn default_door_color() -> String {
    "#4F5D8A".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticsSettings {
    pub conf_threshold: f32,
    pub service_wait_alert_sec: f32,
    pub min_session_for_clean_sec: f32,
    pub occupy_debounce_sec: f32,
    pub vacate_debounce_sec: f32,
    pub expected_table_dwell_sec: f32,
    pub queue_wait_alert_sec: f32,
    pub queue_abandon_min_sec: f32,
    pub browse_min_sec: f32,
    pub browse_max_speed_norm: f32,
    pub tracking_anchor: TrackingAnchor,
    pub dynamic_queue_enabled: bool,
    pub queue_distance_norm: f32,
    pub checkout_anchor: Option<[f32; 2]>,
    pub sensor_fusion_enabled: bool,
    /// User-selectable processing FPS for short/medium videos (`0.0` = adaptive automatic).
    #[serde(default)]
    pub analysis_fps: f32,
    /// Number of keyframe-seek samples for long recordings (`> 5 min`, default `160`).
    #[serde(default = "default_long_video_samples")]
    pub long_video_samples: u32,
}

fn default_long_video_samples() -> u32 {
    160
}

impl Default for AnalyticsSettings {
    fn default() -> Self {
        Self {
            conf_threshold: 0.30,
            service_wait_alert_sec: 180.0,
            min_session_for_clean_sec: 45.0,
            occupy_debounce_sec: 2.0,
            vacate_debounce_sec: 3.0,
            expected_table_dwell_sec: 1800.0,
            queue_wait_alert_sec: 90.0,
            queue_abandon_min_sec: 20.0,
            browse_min_sec: 4.0,
            browse_max_speed_norm: 0.08,
            tracking_anchor: TrackingAnchor::Head,
            dynamic_queue_enabled: true,
            queue_distance_norm: 0.58,
            checkout_anchor: None,
            sensor_fusion_enabled: true,
            analysis_fps: 0.0,
            long_video_samples: 160,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableStatus {
    Empty,
    Occupied,
    NeedsCleaning,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableMetric {
    pub table_id: String,
    pub name: String,
    pub status: TableStatus,
    pub current_customers: u32,
    pub customer_count: u32,
    pub turnover_count: u32,
    pub current_session_sec: f32,
    pub waiter_wait_sec: f32,
    pub needs_service: bool,
    pub avg_dwell_sec: f32,
    pub occupancy_pct: f32,
    pub heat_score: f32,
    pub sensor_load_grams: Option<f32>,
    pub waiter_call_active: bool,
    pub led_color: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NextFreeTableEta {
    pub table_id: String,
    pub name: String,
    pub status: TableStatus,
    pub eta_sec: u32,
    pub eta_label: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CafeSummary {
    pub tables_total: u32,
    pub tables_empty: u32,
    pub tables_occupied: u32,
    pub tables_needs_cleaning: u32,
    pub tables_needs_service: u32,
    pub table_occupancy_pct: f32,
    pub total_turnovers: u32,
    pub customer_count: u32,
    pub excluded_count: u32,
    pub revpash_try: Option<f32>,
    pub next_free_table: Option<NextFreeTableEta>,
    pub tables: Vec<TableMetric>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AisleEngagementMetric {
    pub region_id: String,
    pub name: String,
    pub category: String,
    pub total_visitors: u32,
    pub engaged_visitors: u32,
    pub transit_visitors: u32,
    pub engagement_rate_pct: f32,
    pub avg_dwell_sec: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicQueueSnapshot {
    pub enabled: bool,
    pub mode: String,
    pub current_queue_length: u32,
    pub peak_queue_length: u32,
    pub avg_queue_length: f32,
    pub avg_wait_sec: f32,
    pub max_wait_sec: f32,
    pub abandoned_count: u32,
    pub recommended_open_checkouts: u32,
    pub bottleneck_alert: bool,
    pub bottleneck_message: String,
    pub checkout_anchor: Option<[f32; 2]>,
    pub active_chains_norm: Vec<Vec<[f32; 2]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketSummary {
    pub dynamic_queue: DynamicQueueSnapshot,
    pub aisles: Vec<AisleEngagementMetric>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoorCounterMetric {
    pub enabled: bool,
    pub name: String,
    pub camera_entries: u32,
    pub camera_exits: u32,
    pub sensor_tof_entries: u32,
    pub sensor_tof_exits: u32,
    pub fused_entries: u32,
    pub fused_exits: u32,
    pub net_inside: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionOccupancyMetric {
    pub id: String,
    pub name: String,
    pub category: String,
    pub kind: RegionKind,
    pub color_hex: String,
    pub current_occupancy: u32,
    pub unique_visitors: u32,
    pub peak_occupancy: u32,
    pub avg_dwell_sec: f32,
    pub polygon: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertEvent {
    pub severity: String,
    pub category: String,
    pub title: String,
    pub detail: String,
    pub timestamp_label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action_type", rename_all = "snake_case")]
pub enum ActuatorAction {
    SetTableLed {
        table_id: String,
        color: String,
        reason: String,
    },
    SetCheckoutSign {
        recommended_checkouts: u32,
        buzzer: bool,
        message: String,
    },
    VentilationAdvisory {
        co2_ppm: f32,
        occupancy: u32,
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelinePoint {
    pub sec: f32,
    pub label: String,
    pub total_people: u32,
    pub queue_len: u32,
    #[serde(default)]
    pub tables_occupied: u32,
    #[serde(default)]
    pub door_entries: u32,
    #[serde(default)]
    pub region_counts: std::collections::BTreeMap<String, u32>,
    #[serde(default)]
    pub table_states: std::collections::BTreeMap<String, TableStatus>,
    #[serde(default)]
    pub footpoints: Vec<[f32; 2]>,
    #[serde(default)]
    pub head_boxes: Vec<[f32; 4]>,
    #[serde(default)]
    pub queue_chains: Vec<Vec<[f32; 2]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialAnalyticsSnapshot {
    pub camera_id: String,
    pub camera_name: String,
    pub profile: BusinessProfile,
    pub source_type: String,
    pub has_source_video: bool,
    pub source_video: String,
    #[serde(default)]
    pub video_url: Option<String>,
    pub heatmap_url: String,
    pub snapshot_url: String,
    pub kvkk_anonymized: bool,
    pub model_label: String,
    pub processed_frames: u32,
    pub effective_fps: f32,
    pub unique_visitors: u32,
    pub current_occupancy: u32,
    pub peak_occupancy: u32,
    pub avg_dwell_sec: f32,
    pub hottest_region: String,
    pub pos_source: String,
    pub door_counter: DoorCounterMetric,
    pub regions: Vec<RegionOccupancyMetric>,
    pub timeline: Vec<TimelinePoint>,
    pub cafe: Option<CafeSummary>,
    pub market: Option<MarketSummary>,
    pub alerts: Vec<AlertEvent>,
    pub pending_actions: Vec<ActuatorAction>,
    pub updated_at: String,
}
