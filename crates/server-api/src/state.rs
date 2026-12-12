//! Shared `AppState`, live stream registry, WebSocket broadcast bus, and process RAM measurement.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use analytics_domain::engine::SpatialSession;
use analytics_domain::models::BusinessProfile;
use parking_lot::{Mutex, RwLock};
use sensor_hub::SensorHub;
use serde::{Deserialize, Serialize};
use sysinfo::{Pid, ProcessesToUpdate, System};
use tokio::sync::broadcast;
use vision_core::detector::DetectorEngine;
use vision_core::types::RgbFrame;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveStreamStatus {
    pub running: bool,
    pub camera_id: Option<String>,
    pub camera_name: Option<String>,
    pub source: Option<String>,
    pub profile: BusinessProfile,
    pub sample_fps: f32,
    pub processed_frames: u32,
    pub current_occupancy: u32,
    pub inference_ms: f32,
}

impl Default for LiveStreamStatus {
    fn default() -> Self {
        Self {
            running: false,
            camera_id: None,
            camera_name: None,
            source: None,
            profile: BusinessProfile::Cafe,
            sample_fps: 4.0,
            processed_frames: 0,
            current_occupancy: 0,
            inference_ms: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisJobStatus {
    pub job_id: String,
    pub camera_id: String,
    pub camera_name: String,
    pub status: String, // "running" | "completed" | "cancelled" | "failed"
    pub current_frame: u32,
    pub total_frames: u32,
    pub progress_pct: f32,
    pub elapsed_sec: f32,
    pub estimated_total_sec: f32,
    pub remaining_sec: f32,
    pub error: Option<String>,
}

pub struct AnalysisJobEntry {
    pub status: RwLock<AnalysisJobStatus>,
    pub cancel_flag: Arc<AtomicBool>,
}

pub struct LiveSessionControl {
    pub stop_flag: Arc<AtomicBool>,
    pub session: Arc<Mutex<SpatialSession>>,
    pub pushed_frame: Arc<Mutex<Option<RgbFrame>>>,
}

pub struct AppState {
    pub data_dir: PathBuf,
    pub raw_dir: PathBuf,
    pub processed_dir: PathBuf,
    pub db_path: PathBuf,
    pub web_dist_dir: PathBuf,
    pub detector: Arc<DetectorEngine>,
    pub sensor_hub: SensorHub,
    pub live_status: RwLock<LiveStreamStatus>,
    pub live_control: RwLock<Option<LiveSessionControl>>,
    pub latest_jpegs: RwLock<HashMap<String, Vec<u8>>>,
    pub jobs: RwLock<HashMap<String, Arc<AnalysisJobEntry>>>,
    pub ws_tx: broadcast::Sender<String>,
    sys: Mutex<System>,
}

impl AppState {
    pub fn new(base_dir: PathBuf) -> anyhow::Result<Arc<Self>> {
        let data_dir = base_dir.join("data");
        let raw_dir = data_dir.join("raw");
        let processed_dir = data_dir.join("processed");
        let models_dir = base_dir.join("models");
        let web_dist_dir = base_dir.join("web").join("dist");
        std::fs::create_dir_all(&raw_dir)?;
        std::fs::create_dir_all(&processed_dir)?;
        std::fs::create_dir_all(&models_dir)?;

        let db_path = processed_dir.join("retail_vision_v2.db");
        crate::db::init_db(&db_path)?;

        let detector = Arc::new(DetectorEngine::load_or_fallback(&models_dir));
        let sensor_hub = SensorHub::new();
        let (ws_tx, _) = broadcast::channel(128);

        let state = Arc::new(Self {
            data_dir,
            raw_dir,
            processed_dir,
            db_path,
            web_dist_dir,
            detector,
            sensor_hub: sensor_hub.clone(),
            live_status: RwLock::new(LiveStreamStatus::default()),
            live_control: RwLock::new(None),
            latest_jpegs: RwLock::new(HashMap::new()),
            jobs: RwLock::new(HashMap::new()),
            ws_tx,
            sys: Mutex::new(System::new().map_err(|e| anyhow::anyhow!("{e}"))?),
        });

        let weak_state = Arc::downgrade(&state);
        sensor_hub.spawn_optional_mqtt(move |pkt| {
            if let Some(st) = weak_state.upgrade() {
                crate::pipeline_runner::apply_sensor_packet(&st, &pkt);
            }
        });

        Ok(state)
    }

    /// Measure real RSS RAM consumption of this single Rust process in MB.
    pub fn process_ram_mb(&self) -> f32 {
        let pid = Pid::from_u32(std::process::id());
        let mut sys = self.sys.lock();
        sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
        if let Some(proc_info) = sys.process(pid) {
            let mb = (proc_info.memory() as f64) / (1024.0 * 1024.0);
            ((mb * 10.0).round() / 10.0) as f32
        } else {
            0.0
        }
    }

    pub fn broadcast_event(&self, event_type: &str, payload: serde_json::Value) {
        let msg = serde_json::json!({
            "event": event_type,
            "data": payload,
        });
        if let Ok(text) = serde_json::to_string(&msg) {
            let _ = self.ws_tx.send(text);
        }
    }
}
