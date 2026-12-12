//! Unified video & live stream execution pipeline bridging `vision-core`, `analytics-domain`, and `sensor-hub`.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use analytics_domain::auto_layout::auto_discover_layout;
use analytics_domain::cafe_profile::TableSensorInput;
use analytics_domain::engine::{starter_regions, SpatialSession};
use analytics_domain::models::{
    AnalyticsSettings, BusinessProfile, DoorLineConfig, SpatialAnalyticsSnapshot,
};
use analytics_domain::pos_fusion::summarize_pos;
use anyhow::Result;
use parking_lot::Mutex;
use sensor_hub::SensorTelemetryPacket;
use vision_core::heatmap::FootpointHeatmap;
use vision_core::privacy::{blur_person_heads, encode_jpeg, render_clean_hud, save_jpeg};
use vision_core::tracker::ByteTracker;
use vision_core::types::{BBox, Detection, RgbFrame, TrackedPerson, PERSON_CLASS_ID};
use vision_core::video_io::{
    probe_video_duration_sec, read_frame_at_timestamp, FfmpegFrameReader,
};

use crate::db::{self, StoredLayout};
use crate::state::{AnalysisJobEntry, AppState, LiveSessionControl, LiveStreamStatus};

/// Run batch MP4 video analysis in Rust (zero Python runtime!).
pub fn run_video_file_analysis(
    state: &AppState,
    video_path: &Path,
    camera_id: &str,
    camera_name: &str,
    profile: BusinessProfile,
    max_frames: u32,
) -> Result<SpatialAnalyticsSnapshot> {
    run_video_file_analysis_tracked(
        state,
        video_path,
        camera_id,
        camera_name,
        profile,
        max_frames,
        None,
        false,
    )
}

/// Tracked video analysis with real frame-by-frame progress, ETA, and zero-trace cancellation.
pub fn run_video_file_analysis_tracked(
    state: &AppState,
    video_path: &Path,
    camera_id: &str,
    camera_name: &str,
    profile: BusinessProfile,
    max_frames: u32,
    job: Option<Arc<AnalysisJobEntry>>,
    delete_raw_on_cancel: bool,
) -> Result<SpatialAnalyticsSnapshot> {
    let existing = db::get_layout(&state.db_path, camera_id)?;
    let (mut regions, door_line, settings) = match existing {
        Some(l) => (l.regions, l.door_line, l.settings),
        None => (Vec::new(), None, AnalyticsSettings::default()),
    };

    let target_w = 640u32;
    let target_h = 360u32;
    let src_str = video_path.to_string_lossy().to_string();
    let duration_sec = probe_video_duration_sec(&src_str);

    // Adaptive full-duration strategy (2x higher density for tighter KVKK blur & tracking):
    // - Long videos (> 5 min, e.g. 1-hour cafe recordings): 160 fast keyframe-seek samples across 0..duration_sec
    // - Short/medium videos (<= 5 min): full-duration sequential decode at 1-4 FPS (every frame recorded in timeline)
    let use_keyframe_seek = duration_sec.is_some_and(|d| d > 300.0);
    let long_samples = settings.long_video_samples.clamp(40, 320);
    let sample_fps = if use_keyframe_seek {
        let d = duration_sec.unwrap_or(3600.0);
        ((long_samples as f32) / d).max(0.001)
    } else if settings.analysis_fps > 0.0 {
        settings.analysis_fps.clamp(0.5, 12.0)
    } else {
        match duration_sec {
            Some(d) if d > 180.0 => 1.0f32,
            Some(d) if d > 60.0 => 2.0f32,
            _ => 4.0f32,
        }
    };

    let mut tracker = ByteTracker::new(sample_fps.max(0.5), settings.tracking_anchor);
    let mut heatmap = FootpointHeatmap::new(target_w, target_h);

    struct SampledStep {
        t_sec: f32,
        dt_sec: f32,
        record_point: bool,
        frame_w: u32,
        frame_h: u32,
        tracked: Vec<TrackedPerson>,
    }

    let need_auto_layout = regions.is_empty();
    let mut frames_furniture: Vec<Vec<[f32; 4]>> = Vec::new();
    let mut frames_persons: Vec<Vec<[f32; 4]>> = Vec::new();
    let mut sampled_steps: Vec<SampledStep> = Vec::new();

    let mut first_anonymized: Option<RgbFrame> = None;
    let t0 = Instant::now();
    let expected_total: u32 = if use_keyframe_seek {
        long_samples
    } else {
        match duration_sec {
            Some(d) => ((d * sample_fps).ceil() as u32).clamp(1, 900),
            None => max_frames.clamp(120, 480),
        }
    };

    if let Some(j) = &job {
        let mut st = j.status.write();
        st.total_frames = expected_total;
        st.current_frame = 0;
        st.progress_pct = 0.0;
    }

    let mut cancelled = false;
    {
        let mut update_job_progress = |done: u32| {
            if let Some(j) = &job {
                let elapsed = t0.elapsed().as_secs_f32().max(0.01);
                let total = expected_total.max(done.max(1));
                let pct = ((done as f32 / total as f32) * 100.0).clamp(0.0, 99.5);
                let avg_per = elapsed / (done.max(1) as f32);
                let est_total = avg_per * (total as f32);
                let rem = (est_total - elapsed).max(0.0);
                let snap_val = {
                    let mut st = j.status.write();
                    st.current_frame = done;
                    st.total_frames = total;
                    st.progress_pct = (pct * 10.0).round() / 10.0;
                    st.elapsed_sec = (elapsed * 10.0).round() / 10.0;
                    st.estimated_total_sec = (est_total * 10.0).round() / 10.0;
                    st.remaining_sec = (rem * 10.0).round() / 10.0;
                    serde_json::to_value(&*st).ok()
                };
                if let Some(v) = snap_val {
                    state.broadcast_event("job_progress", v);
                }
            }
        };

        let mut process_raw_frame =
            |mut frame: RgbFrame, t_sec: f32, dt_sec: f32, record_point: bool| {
                let all_dets: Vec<Detection> = if need_auto_layout {
                    state.detector.detect_all(&frame, settings.conf_threshold)
                } else {
                    state.detector.detect(&frame, settings.conf_threshold)
                };
                let mut person_dets = Vec::new();
                let mut furn_norm = Vec::new();
                let mut person_norm = Vec::new();
                let fw_f = frame.width.max(1) as f32;
                let fh_f = frame.height.max(1) as f32;

                for d in all_dets {
                    let nb = [
                        (d.bbox.x1 / fw_f).clamp(0.0, 1.0),
                        (d.bbox.y1 / fh_f).clamp(0.0, 1.0),
                        (d.bbox.x2 / fw_f).clamp(0.0, 1.0),
                        (d.bbox.y2 / fh_f).clamp(0.0, 1.0),
                    ];
                    if d.class_id == PERSON_CLASS_ID {
                        person_norm.push(nb);
                        person_dets.push(d);
                    } else {
                        furn_norm.push(nb);
                    }
                }

                let tracked = tracker.update(&person_dets);
                let all_boxes: Vec<BBox> = tracked.iter().map(|t| t.bbox).collect();

                // KVKK 6698: Blur ALL detected persons (staff + customers) BEFORE saving snapshot or heatmap!
                blur_person_heads(&mut frame, &all_boxes, 0.28);
                heatmap.ensure_background(&frame);
                if first_anonymized.is_none() {
                    first_anonymized = Some(frame);
                }

                if need_auto_layout {
                    frames_furniture.push(furn_norm);
                    frames_persons.push(person_norm);
                }
                sampled_steps.push(SampledStep {
                    t_sec,
                    dt_sec,
                    record_point,
                    frame_w: target_w,
                    frame_h: target_h,
                    tracked,
                });
            };

        if use_keyframe_seek {
            let total_dur = duration_sec.unwrap_or(3600.0);
            let num_samples = long_samples;
            let step_sec = total_dur / (num_samples as f32);
            tracing::info!(
                "Long video detected ({:.1}s). Keyframe-seeking {} samples across full duration (step {:.1}s).",
                total_dur,
                num_samples,
                step_sec
            );

            for i in 0..num_samples {
                if job
                    .as_ref()
                    .is_some_and(|j| j.cancel_flag.load(Ordering::Relaxed))
                {
                    cancelled = true;
                    break;
                }
                let t_sec = ((i as f32) * step_sec).min((total_dur - 0.5).max(0.0));
                if let Some(frame) = read_frame_at_timestamp(&src_str, t_sec, target_w, target_h) {
                    process_raw_frame(frame, t_sec, step_sec, true);
                }
                update_job_progress(i + 1);
            }
        } else {
            let mut reader = FfmpegFrameReader::open(&src_str, target_w, target_h, sample_fps)?;
            let frame_limit = match duration_sec {
                Some(d) => ((d * sample_fps).ceil() as u32 + 12).min(900),
                None => max_frames.clamp(120, 480),
            };
            let dt_sec = 1.0 / sample_fps.max(0.1);
            let mut idx = 0u32;

            while idx < frame_limit {
                if job
                    .as_ref()
                    .is_some_and(|j| j.cancel_flag.load(Ordering::Relaxed))
                {
                    cancelled = true;
                    break;
                }
                let Some(frame) = reader.read_next() else {
                    break;
                };
                let t_sec = (idx as f32) * dt_sec;
                process_raw_frame(frame, t_sec, dt_sec, true);
                idx += 1;
                update_job_progress(idx);
            }
        }
    }

    // Zero-trace cleanup if user cancelled processing
    if cancelled {
        if delete_raw_on_cancel {
            let _ = std::fs::remove_file(video_path);
            let _ = std::fs::remove_file(state.processed_dir.join(format!("snapshot_{}.jpg", camera_id)));
            let _ = std::fs::remove_file(state.processed_dir.join(format!("heatmap_{}.png", camera_id)));
            state.latest_jpegs.write().remove(camera_id);
            let _ = db::delete_camera(&state.db_path, camera_id);
        }
        if let Some(j) = &job {
            let snap_val = {
                let mut st = j.status.write();
                st.status = "cancelled".to_string();
                st.remaining_sec = 0.0;
                serde_json::to_value(&*st).ok()
            };
            if let Some(v) = snap_val {
                state.broadcast_event("job_progress", v);
            }
        }
        anyhow::bail!("Islem kullanici tarafindan iptal edildi.");
    }
    let frames_count = sampled_steps.len() as u32;

    // Zero-configuration Auto-Layout Discovery (when camera has no user-drawn regions yet)
    if need_auto_layout {
        let discovered = auto_discover_layout(&frames_furniture, &frames_persons, profile);
        tracing::info!(
            "Auto-Layout Discovery for {} found {} regions (seating + staff).",
            camera_id,
            discovered.len()
        );
        regions = discovered;
        db::save_layout(
            &state.db_path,
            &StoredLayout {
                camera_id: camera_id.to_string(),
                camera_name: camera_name.to_string(),
                profile,
                regions: regions.clone(),
                door_line: door_line.clone(),
                settings: settings.clone(),
            },
        )?;
    }

    let mut session = SpatialSession::new(
        camera_id.to_string(),
        camera_name.to_string(),
        profile,
        "video".to_string(),
        true,
        video_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("upload.mp4")
            .to_string(),
        state.detector.model_label().to_string(),
        sample_fps,
        regions,
        door_line,
        settings.clone(),
    );

    for step in &sampled_steps {
        let excluded = session.step_frame_at(
            &step.tracked,
            step.frame_w,
            step.frame_h,
            step.t_sec,
            step.dt_sec,
            step.record_point,
        );
        let cust_boxes: Vec<BBox> = step
            .tracked
            .iter()
            .filter(|t| !excluded.contains(&t.track_id))
            .map(|t| t.bbox)
            .collect();
        heatmap.accumulate(&cust_boxes);
    }

    let elapsed = t0.elapsed().as_secs_f32().max(0.001);
    state
        .sensor_hub
        .update_observed_fps((frames_count as f32) / elapsed);

    if let Some(snap_frame) = first_anonymized {
        let snap_path = state
            .processed_dir
            .join(format!("snapshot_{}.jpg", camera_id));
        save_jpeg(&snap_frame, &snap_path, 85)?;
        if let Ok(jpg) = encode_jpeg(&snap_frame, 82) {
            state
                .latest_jpegs
                .write()
                .insert(camera_id.to_string(), jpg);
        }
    }

    let hm_path = state
        .processed_dir
        .join(format!("heatmap_{}.png", camera_id));
    heatmap.write_png(&hm_path)?;

    let actions = session.drain_pending_actions();
    state.sensor_hub.dispatch_actions(actions);

    let pos_txs = db::query_pos_transactions(&state.db_path, Some(camera_id)).unwrap_or_default();
    let pos_sum = summarize_pos(&pos_txs, 0, false);
    let rev = if pos_sum.source == "csv" {
        Some(pos_sum.total_revenue_try)
    } else {
        None
    };

    let snapshot = session.snapshot(&pos_sum.source, rev, pos_sum.active_hours);
    db::save_snapshot(&state.db_path, &snapshot)?;
    state.broadcast_event("camera_updated", serde_json::to_value(&snapshot)?);
    if let Some(j) = &job {
        let elapsed_final = (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0;
        let snap_val = {
            let mut st = j.status.write();
            st.status = "completed".to_string();
            st.current_frame = frames_count;
            st.total_frames = frames_count.max(st.total_frames);
            st.progress_pct = 100.0;
            st.elapsed_sec = elapsed_final;
            st.estimated_total_sec = elapsed_final;
            st.remaining_sec = 0.0;
            serde_json::to_value(&*st).ok()
        };
        if let Some(v) = snap_val {
            state.broadcast_event("job_progress", v);
        }
    }
    Ok(snapshot)
}

/// Instant synthetic scenario seed so users can inspect Cafe & Market profiles immediately even with 0 videos.
pub fn seed_demo_scenario(
    state: &AppState,
    profile: BusinessProfile,
) -> Result<SpatialAnalyticsSnapshot> {
    let (camera_id, camera_name) = match profile {
        BusinessProfile::Cafe => ("cafe_demo_floor", "Kafe Merkez Salon (Demo)"),
        BusinessProfile::Market => ("market_demo_floor", "Market Ana Kasa & Reyon (Demo)"),
    };

    let mut settings = AnalyticsSettings::default();
    settings.occupy_debounce_sec = 0.5;
    settings.vacate_debounce_sec = 0.5;
    settings.min_session_for_clean_sec = 1.0;
    if profile == BusinessProfile::Market {
        settings.checkout_anchor = Some([0.86, 0.30]);
    }

    let regions = starter_regions(profile);
    let door_line = Some(DoorLineConfig {
        enabled: true,
        name: "Ana Giris Kapisi".to_string(),
        start: [0.10, 0.14],
        end: [0.40, 0.14],
        in_direction: "left".to_string(),
        color_hex: "#4F5D8A".to_string(),
    });

    db::save_layout(
        &state.db_path,
        &StoredLayout {
            camera_id: camera_id.to_string(),
            camera_name: camera_name.to_string(),
            profile,
            regions: regions.clone(),
            door_line: door_line.clone(),
            settings: settings.clone(),
        },
    )?;

    let w = 640u32;
    let h = 360u32;
    let mut bg = RgbFrame::blank(w, h);
    // Soft clean architectural floor grid background
    for y in 0..h as usize {
        for x in 0..w as usize {
            let grid = (x % 40 == 0) || (y % 40 == 0);
            let base = if grid { 226u8 } else { 242u8 };
            let p = (y * (w as usize) + x) * 3;
            bg.data[p] = base;
            bg.data[p + 1] = base + 3;
            bg.data[p + 2] = base + 8;
        }
    }

    let mut heatmap = FootpointHeatmap::new(w, h);
    heatmap.ensure_background(&bg);

    let mut session = SpatialSession::new(
        camera_id.to_string(),
        camera_name.to_string(),
        profile,
        "simulation".to_string(),
        false,
        "synthetic:floorplan".to_string(),
        state.detector.model_label().to_string(),
        2.0,
        regions,
        door_line,
        settings,
    );

    // Simulate 28 realistic trajectory steps
    for step in 0..28u32 {
        let mut people = Vec::new();
        match profile {
            BusinessProfile::Cafe => {
                // Table 1 occupied throughout; Table 2 occupied early then vacates -> NeedsCleaning!
                people.push(TrackedPerson {
                    track_id: 101,
                    bbox: BBox { x1: 120.0, y1: 110.0, x2: 175.0, y2: 230.0 },
                    confidence: 0.92,
                    age_frames: step + 1,
                });
                if step < 14 {
                    people.push(TrackedPerson {
                        track_id: 102,
                        bbox: BBox { x1: 350.0, y1: 120.0, x2: 405.0, y2: 235.0 },
                        confidence: 0.90,
                        age_frames: step + 1,
                    });
                }
                // Barista in exclusion zone
                people.push(TrackedPerson {
                    track_id: 900,
                    bbox: BBox { x1: 545.0, y1: 95.0, x2: 595.0, y2: 225.0 },
                    confidence: 0.94,
                    age_frames: step + 1,
                });
            }
            BusinessProfile::Market => {
                // 5 customers forming a dynamic checkout queue + 2 browsing aisles
                for q in 0..5u32 {
                    let qx = 525.0 - (q as f32) * 24.0;
                    let qy = 95.0 + (q as f32) * 32.0;
                    people.push(TrackedPerson {
                        track_id: (200 + q) as u64,
                        bbox: BBox { x1: qx, y1: qy, x2: qx + 42.0, y2: qy + 92.0 },
                        confidence: 0.89,
                        age_frames: step + 1,
                    });
                }
                people.push(TrackedPerson {
                    track_id: 301,
                    bbox: BBox { x1: 140.0, y1: 130.0, x2: 186.0, y2: 245.0 },
                    confidence: 0.87,
                    age_frames: step + 1,
                });
            }
        }

        let excluded = session.step_frame(&people, w, h);
        let cust_boxes: Vec<BBox> = people
            .iter()
            .filter(|p| !excluded.contains(&p.track_id))
            .map(|p| p.bbox)
            .collect();
        heatmap.accumulate(&cust_boxes);
    }
    session.record_door_tof(9, 4);

    let snap_path = state
        .processed_dir
        .join(format!("snapshot_{}.jpg", camera_id));
    save_jpeg(&bg, &snap_path, 85)?;
    let hm_path = state
        .processed_dir
        .join(format!("heatmap_{}.png", camera_id));
    heatmap.write_png(&hm_path)?;

    let actions = session.drain_pending_actions();
    state.sensor_hub.dispatch_actions(actions);

    let pos_txs = db::query_pos_transactions(&state.db_path, Some(camera_id)).unwrap_or_default();
    let pos_sum = summarize_pos(&pos_txs, 0, false);
    let rev = if pos_sum.source == "csv" {
        Some(pos_sum.total_revenue_try)
    } else {
        None
    };

    let snapshot = session.snapshot(&pos_sum.source, rev, pos_sum.active_hours);
    db::save_snapshot(&state.db_path, &snapshot)?;
    state.broadcast_event("camera_updated", serde_json::to_value(&snapshot)?);
    Ok(snapshot)
}

/// Start background live stream worker (`raw_video`, `rtsp://...`, or `browser_capture`).
pub fn start_live_worker(
    state: Arc<AppState>,
    source: String,
    camera_id: String,
    camera_name: String,
    profile: BusinessProfile,
    sample_fps: f32,
) -> Result<LiveStreamStatus> {
    stop_live_worker(&state);

    let existing = db::get_layout(&state.db_path, &camera_id)?;
    let (regions, door_line, settings) = match existing {
        Some(l) => (l.regions, l.door_line, l.settings),
        None => {
            let s = AnalyticsSettings::default();
            let regs = Vec::new();
            db::save_layout(
                &state.db_path,
                &StoredLayout {
                    camera_id: camera_id.clone(),
                    camera_name: camera_name.clone(),
                    profile,
                    regions: regs.clone(),
                    door_line: None,
                    settings: s.clone(),
                },
            )?;
            (regs, None, s)
        }
    };

    let resolved_source = if !source.starts_with("rtsp://")
        && !source.starts_with("http://")
        && !source.starts_with("https://")
        && source != "browser_capture"
    {
        let candidate = state.raw_dir.join(&source);
        if candidate.is_file() {
            candidate.to_string_lossy().to_string()
        } else {
            source.clone()
        }
    } else {
        source.clone()
    };

    let fps = sample_fps.clamp(1.0, 12.0);
    let session = Arc::new(Mutex::new(SpatialSession::new(
        camera_id.clone(),
        camera_name.clone(),
        profile,
        "live".to_string(),
        false,
        format!("live:{}", source),
        state.detector.model_label().to_string(),
        fps,
        regions,
        door_line,
        settings,
    )));

    // Persist initial live snapshot immediately so UI can open the live camera on frame 0
    {
        let init_snap = session.lock().snapshot("none", None, 0);
        let _ = db::save_snapshot(&state.db_path, &init_snap);
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let pushed_frame = Arc::new(Mutex::new(None));

    *state.live_control.write() = Some(LiveSessionControl {
        stop_flag: stop_flag.clone(),
        session: session.clone(),
        pushed_frame: pushed_frame.clone(),
    });

    let initial_status = LiveStreamStatus {
        running: true,
        camera_id: Some(camera_id.clone()),
        camera_name: Some(camera_name.clone()),
        source: Some(source.clone()),
        profile,
        sample_fps: fps,
        processed_frames: 0,
        current_occupancy: 0,
        inference_ms: 0.0,
    };
    *state.live_status.write() = initial_status.clone();

    std::thread::spawn(move || {
        let target_w = 640u32;
        let target_h = 360u32;
        let mut tracker = ByteTracker::new(fps, vision_core::types::TrackingAnchor::Head);
        let mut heatmap = FootpointHeatmap::new(target_w, target_h);
        let mut reader = if resolved_source != "browser_capture" {
            FfmpegFrameReader::open(&resolved_source, target_w, target_h, fps).ok()
        } else {
            None
        };

        let frame_interval = Duration::from_secs_f32(1.0 / fps);
        let mut last_db_flush = Instant::now();

        while !stop_flag.load(Ordering::Relaxed) {
            let step_start = Instant::now();
            let next_frame = if resolved_source == "browser_capture" {
                pushed_frame.lock().take()
            } else if let Some(r) = &mut reader {
                match r.read_next() {
                    Some(f) => Some(f),
                    None => {
                        // Loop local simulation video seamlessly
                        reader = FfmpegFrameReader::open(&resolved_source, target_w, target_h, fps).ok();
                        tracker.reset();
                        None
                    }
                }
            } else {
                None
            };

            let Some(mut frame) = next_frame else {
                std::thread::sleep(Duration::from_millis(80));
                continue;
            };

            let conf = session.lock().settings.conf_threshold;
            let dets = state.detector.detect(&frame, conf);
            let tracked = tracker.update(&dets);
            let all_boxes: Vec<BBox> = tracked.iter().map(|t| t.bbox).collect();
            blur_person_heads(&mut frame, &all_boxes, 0.28);
            heatmap.ensure_background(&frame);

            let (excluded, actions, processed_n, curr_occ) = {
                let mut sess = session.lock();
                let excl = sess.step_frame(&tracked, frame.width, frame.height);
                let acts = sess.drain_pending_actions();
                let curr = tracked.len().saturating_sub(excl.len()) as u32;
                let proc_n = sess.snapshot("none", None, 0).processed_frames;
                (excl, acts, proc_n, curr)
            };

            let cust_boxes: Vec<BBox> = tracked
                .iter()
                .filter(|t| !excluded.contains(&t.track_id))
                .map(|t| t.bbox)
                .collect();
            heatmap.accumulate(&cust_boxes);

            let excl_vec: Vec<u64> = excluded.into_iter().collect();
            render_clean_hud(&mut frame, &tracked, &excl_vec, &[]);
            if let Ok(jpg) = encode_jpeg(&frame, 78) {
                state
                    .latest_jpegs
                    .write()
                    .insert(camera_id.clone(), jpg);
            }

            state.sensor_hub.dispatch_actions(actions);
            let infer_ms = step_start.elapsed().as_secs_f32() * 1000.0;
            state
                .sensor_hub
                .update_observed_fps(1000.0 / infer_ms.max(15.0));

            {
                let mut st = state.live_status.write();
                st.processed_frames = processed_n;
                st.current_occupancy = curr_occ;
                st.inference_ms = (infer_ms * 10.0).round() / 10.0;
            }

            if last_db_flush.elapsed() >= Duration::from_secs(1) {
                last_db_flush = Instant::now();
                let hm_path = state
                    .processed_dir
                    .join(format!("heatmap_{}.png", camera_id));
                let _ = heatmap.write_png(&hm_path);
                let snap_path = state
                    .processed_dir
                    .join(format!("snapshot_{}.jpg", camera_id));
                let _ = save_jpeg(&frame, &snap_path, 82);

                let pos_txs =
                    db::query_pos_transactions(&state.db_path, Some(&camera_id)).unwrap_or_default();
                let pos_sum = summarize_pos(&pos_txs, 0, false);
                let rev = if pos_sum.source == "csv" {
                    Some(pos_sum.total_revenue_try)
                } else {
                    None
                };
                let snap = session.lock().snapshot(&pos_sum.source, rev, pos_sum.active_hours);
                let _ = db::save_snapshot(&state.db_path, &snap);
                if let Ok(val) = serde_json::to_value(&snap) {
                    state.broadcast_event("live_telemetry", val);
                }
            }

            if let Some(rem) = frame_interval.checked_sub(step_start.elapsed()) {
                std::thread::sleep(rem);
            }
        }

        state.live_status.write().running = false;
    });

    Ok(initial_status)
}

pub fn stop_live_worker(state: &AppState) -> LiveStreamStatus {
    if let Some(ctrl) = state.live_control.write().take() {
        ctrl.stop_flag.store(true, Ordering::Relaxed);
    }
    let mut st = state.live_status.write();
    st.running = false;
    st.clone()
}

pub fn apply_sensor_packet(state: &AppState, pkt: &SensorTelemetryPacket) {
    state.sensor_hub.ingest_metadata(pkt);
    match pkt {
        SensorTelemetryPacket::DoorTof {
            camera_id,
            entries_delta,
            exits_delta,
            ..
        } => {
            if let Some(ctrl) = state.live_control.read().as_ref() {
                let mut sess = ctrl.session.lock();
                if sess.camera_id == *camera_id {
                    sess.record_door_tof(*entries_delta, *exits_delta);
                }
            }
            if let Ok(Some(mut snap)) = db::get_snapshot(&state.db_path, camera_id) {
                snap.door_counter.sensor_tof_entries += *entries_delta;
                snap.door_counter.sensor_tof_exits += *exits_delta;
                snap.door_counter.fused_entries = ((0.45 * (snap.door_counter.camera_entries as f32)
                    + 0.55 * (snap.door_counter.sensor_tof_entries as f32))
                    .round() as u32)
                    .max(snap.door_counter.camera_entries.min(snap.door_counter.sensor_tof_entries));
                snap.door_counter.fused_exits = ((0.45 * (snap.door_counter.camera_exits as f32)
                    + 0.55 * (snap.door_counter.sensor_tof_exits as f32))
                    .round() as u32)
                    .max(snap.door_counter.camera_exits.min(snap.door_counter.sensor_tof_exits));
                snap.door_counter.net_inside =
                    (snap.door_counter.fused_entries as i32) - (snap.door_counter.fused_exits as i32);
                let _ = db::save_snapshot(&state.db_path, &snap);
                if let Ok(val) = serde_json::to_value(&snap) {
                    state.broadcast_event("camera_updated", val);
                }
            }
        }
        SensorTelemetryPacket::SmartTable {
            camera_id,
            table_id,
            load_grams,
            waiter_call,
            ..
        } => {
            if let Some(ctrl) = state.live_control.read().as_ref() {
                let mut sess = ctrl.session.lock();
                if sess.camera_id == *camera_id {
                    sess.update_table_sensor(
                        table_id,
                        TableSensorInput {
                            load_grams: Some(*load_grams),
                            waiter_call: *waiter_call,
                        },
                    );
                }
            }
            if let Ok(Some(mut snap)) = db::get_snapshot(&state.db_path, camera_id) {
                if let Some(cafe) = &mut snap.cafe {
                    if let Some(t) = cafe.tables.iter_mut().find(|t| t.table_id == *table_id) {
                        t.sensor_load_grams = Some(*load_grams);
                        t.waiter_call_active = *waiter_call;
                        if *waiter_call {
                            t.needs_service = true;
                            t.led_color = "red".to_string();
                        } else if *load_grams >= 150.0
                            && t.status == analytics_domain::models::TableStatus::Empty
                        {
                            t.status = analytics_domain::models::TableStatus::NeedsCleaning;
                            t.led_color = "amber".to_string();
                        }
                    }
                    cafe.tables_needs_cleaning = cafe
                        .tables
                        .iter()
                        .filter(|t| t.status == analytics_domain::models::TableStatus::NeedsCleaning)
                        .count() as u32;
                    cafe.tables_needs_service =
                        cafe.tables.iter().filter(|t| t.needs_service).count() as u32;
                }
                let _ = db::save_snapshot(&state.db_path, &snap);
                if let Ok(val) = serde_json::to_value(&snap) {
                    state.broadcast_event("camera_updated", val);
                }
            }
        }
        SensorTelemetryPacket::EnvironmentPower { .. } => {}
    }

    let sensor_snap = state.sensor_hub.snapshot(0);
    if let Ok(val) = serde_json::to_value(&sensor_snap) {
        state.broadcast_event("sensor_updated", val);
    }
}
