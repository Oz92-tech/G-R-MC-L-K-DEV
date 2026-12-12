//! Market Scenario Engine: Polygon-free Dynamic Queue (Checkout Anchor BFS + Auto-DBSCAN),
//! queue abandonment, aisle Engaged vs. Transit classification, and closed-loop Checkout LED Actuator.

use std::collections::{HashMap, HashSet, VecDeque};

use vision_core::types::TrackedPerson;

use crate::geometry::point_in_polygon;
use crate::models::{
    ActuatorAction, AisleEngagementMetric, AlertEvent, AnalyticsSettings, DynamicQueueSnapshot,
    MarketSummary, RegionConfig, RegionKind,
};

struct QueuePersonState {
    in_queue_sec: f32,
    unseen_sec: f32,
    near_checkout_head: bool,
    last_head_norm: (f32, f32),
    speed_ema: f32,
}

struct AisleVisitorState {
    dwell_sec: f32,
    speed_sum: f32,
    samples: u32,
}

pub struct MarketEngine {
    aisles: Vec<RegionConfig>,
    aisle_visitors: HashMap<String, HashMap<u64, AisleVisitorState>>,
    queue_tracks: HashMap<u64, QueuePersonState>,
    current_queue_len: u32,
    peak_queue_len: u32,
    queue_len_sum: u64,
    queue_steps: u64,
    completed_waits: Vec<f32>,
    abandoned_count: u32,
    active_chains: Vec<Vec<[f32; 2]>>,
    last_recommended_checkouts: u32,
    alert_fired: bool,
}

impl MarketEngine {
    pub fn new(regions: &[RegionConfig]) -> Self {
        let mut engine = Self {
            aisles: Vec::new(),
            aisle_visitors: HashMap::new(),
            queue_tracks: HashMap::new(),
            current_queue_len: 0,
            peak_queue_len: 0,
            queue_len_sum: 0,
            queue_steps: 0,
            completed_waits: Vec::new(),
            abandoned_count: 0,
            active_chains: Vec::new(),
            last_recommended_checkouts: 1,
            alert_fired: false,
        };
        engine.reload_regions(regions);
        engine
    }

    pub fn reload_regions(&mut self, regions: &[RegionConfig]) {
        self.aisles = regions
            .iter()
            .filter(|r| r.kind == RegionKind::Aisle)
            .cloned()
            .collect();
    }

    pub fn step(
        &mut self,
        customers: &[TrackedPerson],
        frame_w: u32,
        frame_h: u32,
        dt_sec: f32,
        t_sec: f32,
        settings: &AnalyticsSettings,
        alerts_out: &mut Vec<AlertEvent>,
        actions_out: &mut Vec<ActuatorAction>,
    ) {
        // 1. Update per-person normalized velocity & aisle dwell
        let mut stationary_candidates: Vec<(u64, (f32, f32), f32)> = Vec::new();
        let active_ids: HashSet<u64> = customers.iter().map(|p| p.track_id).collect();

        for p in customers {
            let head = p.bbox.norm_head(frame_w, frame_h);
            let foot = p.bbox.norm_foot(frame_w, frame_h);
            let body_h_norm = (p.bbox.height() / (frame_h.max(1) as f32)).max(0.06);

            let st = self
                .queue_tracks
                .entry(p.track_id)
                .or_insert(QueuePersonState {
                    in_queue_sec: 0.0,
                    unseen_sec: 0.0,
                    near_checkout_head: false,
                    last_head_norm: head,
                    speed_ema: 0.0,
                });
            let dist = ((head.0 - st.last_head_norm.0).powi(2)
                + (head.1 - st.last_head_norm.1).powi(2))
            .sqrt();
            let inst_speed = dist / dt_sec.max(0.05);
            st.speed_ema = 0.6 * st.speed_ema + 0.4 * inst_speed;
            st.last_head_norm = head;
            st.unseen_sec = 0.0;

            if st.speed_ema <= 0.12 {
                stationary_candidates.push((p.track_id, head, body_h_norm));
            }

            // Aisle Engaged vs. Transit tracking
            for aisle in &self.aisles {
                if point_in_polygon(foot, &aisle.polygon) {
                    let map = self.aisle_visitors.entry(aisle.id.clone()).or_default();
                    let av = map.entry(p.track_id).or_insert(AisleVisitorState {
                        dwell_sec: 0.0,
                        speed_sum: 0.0,
                        samples: 0,
                    });
                    av.dwell_sec += dt_sec;
                    av.speed_sum += st.speed_ema;
                    av.samples += 1;
                }
            }
        }

        // 2. Dynamic Queue Chain Discovery (Anchor BFS or Auto-DBSCAN)
        if !settings.dynamic_queue_enabled {
            self.current_queue_len = 0;
            self.active_chains.clear();
            return;
        }

        let (queued_ids, chains) = discover_queue_chains(
            &stationary_candidates,
            settings.checkout_anchor,
            settings.queue_distance_norm,
        );
        self.current_queue_len = queued_ids.len() as u32;
        self.peak_queue_len = self.peak_queue_len.max(self.current_queue_len);
        self.queue_len_sum += self.current_queue_len as u64;
        self.queue_steps += 1;
        self.active_chains = chains;

        for &qid in &queued_ids {
            if let Some(st) = self.queue_tracks.get_mut(&qid) {
                st.in_queue_sec += dt_sec;
                if let Some(anchor) = settings.checkout_anchor {
                    let d = ((st.last_head_norm.0 - anchor[0]).powi(2)
                        + (st.last_head_norm.1 - anchor[1]).powi(2))
                    .sqrt();
                    if d <= 0.18 && st.in_queue_sec >= 3.0 {
                        st.near_checkout_head = true;
                    }
                } else if st.in_queue_sec >= 8.0 {
                    st.near_checkout_head = true;
                }

                if st.in_queue_sec >= settings.queue_wait_alert_sec && !self.alert_fired {
                    self.alert_fired = true;
                    alerts_out.push(AlertEvent {
                        severity: "high".to_string(),
                        category: "Kasa Darbogazi".to_string(),
                        title: format!("Kasa kuyrugu {} kisiye ulasti", self.current_queue_len),
                        detail: format!(
                            "Kuyruk bekleme suresi {:.0} sn olarak olculdu.",
                            st.in_queue_sec
                        ),
                        timestamp_label: format!("{:.0}s", t_sec),
                    });
                }
            }
        }

        // 3. Detect queue completion vs. abandonment when tracks leave queue
        let mut to_remove = Vec::new();
        for (&tid, st) in &mut self.queue_tracks {
            if !active_ids.contains(&tid) || !queued_ids.contains(&tid) {
                st.unseen_sec += dt_sec;
                if st.unseen_sec >= 2.0 {
                    if st.in_queue_sec >= 2.0 {
                        self.completed_waits.push(st.in_queue_sec);
                        if st.in_queue_sec >= settings.queue_abandon_min_sec
                            && !st.near_checkout_head
                        {
                            self.abandoned_count += 1;
                        }
                    }
                    if !active_ids.contains(&tid) {
                        to_remove.push(tid);
                    } else {
                        st.in_queue_sec = 0.0;
                    }
                }
            }
        }
        for tid in to_remove {
            self.queue_tracks.remove(&tid);
        }

        // 4. Closed-loop physical Checkout LED / Buzzer Actuator decision
        let rec_checkouts = if self.current_queue_len >= 7 {
            3
        } else if self.current_queue_len >= 4 {
            2
        } else {
            1
        };
        if rec_checkouts != self.last_recommended_checkouts {
            self.last_recommended_checkouts = rec_checkouts;
            let msg = if rec_checkouts > 1 {
                format!("{}. Kasayi Acin! (Anlik Kuyruk: {} kisi)", rec_checkouts, self.current_queue_len)
            } else {
                "Tek kasa yeterli — akis normal".to_string()
            };
            actions_out.push(ActuatorAction::SetCheckoutSign {
                recommended_checkouts: rec_checkouts,
                buzzer: rec_checkouts >= 2,
                message: msg,
            });
        }
    }

    pub fn build_summary(&self, settings: &AnalyticsSettings) -> MarketSummary {
        let mode = if !settings.dynamic_queue_enabled {
            "disabled"
        } else if settings.checkout_anchor.is_some() {
            "anchor_chain"
        } else {
            "auto_dbscan"
        };

        let avg_q = if self.queue_steps > 0 {
            (((self.queue_len_sum as f32) / (self.queue_steps as f32)) * 10.0).round() / 10.0
        } else {
            0.0
        };

        let mut all_waits = self.completed_waits.clone();
        for st in self.queue_tracks.values() {
            if st.in_queue_sec >= 1.0 {
                all_waits.push(st.in_queue_sec);
            }
        }
        let avg_wait = if !all_waits.is_empty() {
            ((all_waits.iter().sum::<f32>() / (all_waits.len() as f32)) * 10.0).round() / 10.0
        } else {
            0.0
        };
        let max_wait = all_waits.into_iter().fold(0.0f32, f32::max).round();

        let rec = if self.peak_queue_len >= 7 {
            3
        } else if self.peak_queue_len >= 4 {
            2
        } else {
            1
        };
        let bottleneck = rec >= 2;
        let msg = format!(
            "Anlik Kuyruk: {} kisi · Zirve: {} kisi",
            self.current_queue_len, self.peak_queue_len
        );

        let mut aisles_out = Vec::with_capacity(self.aisles.len());
        for a in &self.aisles {
            let map = self.aisle_visitors.get(&a.id);
            let mut total = 0u32;
            let mut engaged = 0u32;
            let mut dwell_sum = 0.0f32;
            if let Some(visitors) = map {
                for v in visitors.values() {
                    total += 1;
                    dwell_sum += v.dwell_sec;
                    let avg_spd = v.speed_sum / (v.samples.max(1) as f32);
                    if v.dwell_sec >= settings.browse_min_sec
                        && avg_spd <= settings.browse_max_speed_norm
                    {
                        engaged += 1;
                    }
                }
            }
            let transit = total.saturating_sub(engaged);
            let rate = if total > 0 {
                (((engaged as f32) / (total as f32)) * 1000.0).round() / 10.0
            } else {
                0.0
            };
            let avg_dwell = if total > 0 {
                ((dwell_sum / (total as f32)) * 10.0).round() / 10.0
            } else {
                0.0
            };
            aisles_out.push(AisleEngagementMetric {
                region_id: a.id.clone(),
                name: a.name.clone(),
                category: a.category.clone(),
                total_visitors: total,
                engaged_visitors: engaged,
                transit_visitors: transit,
                engagement_rate_pct: rate,
                avg_dwell_sec: avg_dwell,
            });
        }

        MarketSummary {
            dynamic_queue: DynamicQueueSnapshot {
                enabled: settings.dynamic_queue_enabled,
                mode: mode.to_string(),
                current_queue_length: self.current_queue_len,
                peak_queue_length: self.peak_queue_len,
                avg_queue_length: avg_q,
                avg_wait_sec: avg_wait,
                max_wait_sec: max_wait,
                abandoned_count: self.abandoned_count,
                recommended_open_checkouts: rec,
                bottleneck_alert: bottleneck,
                bottleneck_message: msg,
                checkout_anchor: settings.checkout_anchor,
                active_chains_norm: self.active_chains.clone(),
            },
            aisles: aisles_out,
        }
    }
}

fn discover_queue_chains(
    candidates: &[(u64, (f32, f32), f32)],
    anchor: Option<[f32; 2]>,
    dist_norm_factor: f32,
) -> (HashSet<u64>, Vec<Vec<[f32; 2]>>) {
    let mut queued = HashSet::new();
    let mut chains = Vec::new();
    if candidates.is_empty() {
        return (queued, chains);
    }

    let link_dist = |i: usize, j: usize| -> bool {
        let (_, p1, h1) = candidates[i];
        let (_, p2, h2) = candidates[j];
        let avg_h = ((h1 + h2) * 0.5).max(0.08);
        let d = ((p1.0 - p2.0).powi(2) + (p1.1 - p2.1).powi(2)).sqrt();
        d <= 0.14 && (d / avg_h) <= dist_norm_factor
    };

    if let Some(anc) = anchor {
        // Anchor-seeded BFS chain
        let mut visited = vec![false; candidates.len()];
        let mut bfs = VecDeque::new();
        for (idx, &(_, pt, bh)) in candidates.iter().enumerate() {
            let d = ((pt.0 - anc[0]).powi(2) + (pt.1 - anc[1]).powi(2)).sqrt();
            if d / bh.max(0.08) <= 1.65 {
                visited[idx] = true;
                bfs.push_back(idx);
            }
        }
        let mut chain_pts = vec![anc];
        while let Some(curr) = bfs.pop_front() {
            queued.insert(candidates[curr].0);
            chain_pts.push([candidates[curr].1 .0, candidates[curr].1 .1]);
            for next in 0..candidates.len() {
                if !visited[next] && link_dist(curr, next) {
                    visited[next] = true;
                    bfs.push_back(next);
                }
            }
        }
        if chain_pts.len() >= 2 {
            chains.push(chain_pts);
        }
    } else {
        // Auto-DBSCAN connected components: require >= 3 closely spaced stationary people
        // and keep only the single largest dense cluster (prevents summing separate aisles as one queue).
        let mut visited = vec![false; candidates.len()];
        let mut best_comp: Vec<usize> = Vec::new();
        for start in 0..candidates.len() {
            if visited[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(curr) = q.pop_front() {
                comp.push(curr);
                for next in 0..candidates.len() {
                    if !visited[next] && link_dist(curr, next) {
                        visited[next] = true;
                        q.push_back(next);
                    }
                }
            }
            if comp.len() >= 3 && comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }
        if best_comp.len() >= 3 {
            let mut pts = Vec::with_capacity(best_comp.len());
            for idx in best_comp {
                queued.insert(candidates[idx].0);
                pts.push([candidates[idx].1 .0, candidates[idx].1 .1]);
            }
            chains.push(pts);
        }
    }

    (queued, chains)
}
