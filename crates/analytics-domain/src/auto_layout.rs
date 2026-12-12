//! Zero-configuration Auto-Layout Discovery for arbitrary camera angles.
//!
//! Uses temporally stable COCO furniture detections (`chair`, `couch`, `dining table`)
//! to discover seating/table zones, and counter-occluded high-persistence person detections
//! to discover staff/barista exclusion zones automatically.

use std::collections::{HashMap, HashSet};

use crate::geometry::point_in_polygon;
use crate::models::{BusinessProfile, RegionConfig, RegionKind};

const SEATING_PALETTE: &[&str] = &[
    "#10B981", "#4F5D8A", "#0EA5E9", "#F59E0B", "#EC4899", "#14B8A6",
];

/// Automatically discover seating/table zones and staff/barista exclusion zones
/// from per-frame normalized `[x1, y1, x2, y2]` detections.
pub fn auto_discover_layout(
    frames_furniture: &[Vec<[f32; 4]>],
    frames_persons: &[Vec<[f32; 4]>],
    profile: BusinessProfile,
) -> Vec<RegionConfig> {
    let total_frames = frames_furniture.len().max(frames_persons.len()).max(1);
    match profile {
        BusinessProfile::Cafe => {
            let mut regions = discover_seating_zones(frames_furniture, total_frames);
            if let Some(staff_zone) = discover_staff_zone(frames_persons, &regions, total_frames) {
                regions.push(staff_zone);
            }
            regions
        }
        BusinessProfile::Market => discover_market_aisles(frames_persons, total_frames),
    }
}

fn discover_seating_zones(
    frames_furniture: &[Vec<[f32; 4]>],
    total_frames: usize,
) -> Vec<RegionConfig> {
    // Flatten observations as (frame_idx, box)
    let mut obs: Vec<(usize, [f32; 4])> = Vec::new();
    for (fi, boxes) in frames_furniture.iter().enumerate() {
        for &b in boxes {
            let bw = b[2] - b[0];
            let bh = b[3] - b[1];
            if bw >= 0.025 && bh >= 0.03 && (bw * bh) <= 0.45 {
                obs.push((fi, b));
            }
        }
    }
    if obs.is_empty() {
        return Vec::new();
    }

    // Union-Find clustering of spatially nearby/overlapping furniture across frames
    let n = obs.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let margin = 0.018f32;

    for i in 0..n {
        let a = obs[i].1;
        for j in (i + 1)..n {
            let b = obs[j].1;
            if a[0] - margin <= b[2]
                && a[2] + margin >= b[0]
                && a[1] - margin <= b[3]
                && a[3] + margin >= b[1]
            {
                uf_union(&mut parent, i, j);
            }
        }
    }

    let mut groups: HashMap<usize, Vec<(usize, [f32; 4])>> = HashMap::new();
    for i in 0..n {
        let root = uf_find(&mut parent, i);
        groups.entry(root).or_default().push(obs[i]);
    }

    let min_frame_hits = (total_frames / 6).clamp(2, 10);
    let mut candidates: Vec<(usize, [f32; 4])> = Vec::new();

    for items in groups.values() {
        let distinct_frames: HashSet<usize> = items.iter().map(|(fi, _)| *fi).collect();
        if distinct_frames.len() < min_frame_hits {
            continue;
        }

        let mut x1s: Vec<f32> = items.iter().map(|(_, b)| b[0]).collect();
        let mut y1s: Vec<f32> = items.iter().map(|(_, b)| b[1]).collect();
        let mut x2s: Vec<f32> = items.iter().map(|(_, b)| b[2]).collect();
        let mut y2s: Vec<f32> = items.iter().map(|(_, b)| b[3]).collect();

        // Robust 15th..85th percentile bounds so stray outliers don't stretch the polygon
        let rx1 = (percentile(&mut x1s, 0.15) - 0.02).clamp(0.02, 0.96);
        let ry1 = (percentile(&mut y1s, 0.15) - 0.08).clamp(0.02, 0.94);
        let rx2 = (percentile(&mut x2s, 0.85) + 0.02).clamp(0.04, 0.98);
        let ry2 = (percentile(&mut y2s, 0.85) + 0.02).clamp(0.04, 0.98);

        let bw = rx2 - rx1;
        let bh = ry2 - ry1;
        if bw >= 0.06 && bh >= 0.06 && (bw * bh) <= 0.55 {
            candidates.push((distinct_frames.len(), [rx1, ry1, rx2, ry2]));
        }
    }

    // Keep up to 6 strongest clusters, then sort left-to-right for natural numbering
    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    candidates.truncate(6);
    candidates.sort_by(|a, b| {
        let ca = (a.1[0] + a.1[2]) * 0.5;
        let cb = (b.1[0] + b.1[2]) * 0.5;
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });

    candidates
        .into_iter()
        .enumerate()
        .map(|(idx, (_, b))| RegionConfig {
            id: format!("auto_seat_{:02}", idx + 1),
            name: format!("Oturma Alani {} (Oto)", idx + 1),
            category: "Otomatik Mobilya Kesfi".to_string(),
            kind: RegionKind::Table,
            color_hex: SEATING_PALETTE[idx % SEATING_PALETTE.len()].to_string(),
            capacity_alert: 4,
            polygon: vec![[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]],
            sensor_node_id: None,
        })
        .collect()
}

fn discover_staff_zone(
    frames_persons: &[Vec<[f32; 4]>],
    seating_regions: &[RegionConfig],
    total_frames: usize,
) -> Option<RegionConfig> {
    const GW: usize = 12;
    const GH: usize = 8;

    let mut cell_frames = [[0usize; GW]; GH];
    let mut cell_score = [[0.0f32; GW]; GH];

    for boxes in frames_persons {
        let mut seen_this_frame = [[false; GW]; GH];
        for &b in boxes {
            let cx = ((b[0] + b[2]) * 0.5).clamp(0.0, 0.999);
            let cy = ((b[1] + b[3]) * 0.5).clamp(0.0, 0.999);
            let bw = (b[2] - b[0]).max(0.001);
            let bh = (b[3] - b[1]).max(0.001);

            // Skip people sitting inside an already-discovered seating area
            if seating_regions
                .iter()
                .any(|r| point_in_polygon((cx, cy), &r.polygon))
            {
                continue;
            }

            // Counter-occluded barista signature: bottom terminates above floor (y2 < 0.74)
            // and upper-body box is relatively short/wide compared to full standing customer
            let is_counter_occluded = b[3] < 0.74 && (bh < 0.40 || (bw / bh) >= 0.45);
            let weight = if is_counter_occluded { 2.0f32 } else { 0.35f32 };

            let gx = ((cx * GW as f32) as usize).min(GW - 1);
            let gy = ((cy * GH as f32) as usize).min(GH - 1);
            cell_score[gy][gx] += weight;
            if !seen_this_frame[gy][gx] {
                seen_this_frame[gy][gx] = true;
                cell_frames[gy][gx] += 1;
            }
        }
    }

    let min_hits = (total_frames / 6).clamp(2, 12);
    let mut active = [[false; GW]; GH];
    for gy in 0..GH {
        for gx in 0..GW {
            let hits = cell_frames[gy][gx];
            if hits >= min_hits && (cell_score[gy][gx] / (hits as f32)) >= 1.15 {
                active[gy][gx] = true;
            }
        }
    }

    // Largest connected component of staff-candidate cells via BFS
    let mut visited = [[false; GW]; GH];
    let mut best_comp: Vec<(usize, usize)> = Vec::new();

    for gy in 0..GH {
        for gx in 0..GW {
            if !active[gy][gx] || visited[gy][gx] {
                continue;
            }
            let mut queue = vec![(gx, gy)];
            let mut comp = Vec::new();
            visited[gy][gx] = true;
            while let Some((x, y)) = queue.pop() {
                comp.push((x, y));
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0 && nx < GW as i32 && ny >= 0 && ny < GH as i32 {
                            let (ux, uy) = (nx as usize, ny as usize);
                            if active[uy][ux] && !visited[uy][ux] {
                                visited[uy][ux] = true;
                                queue.push((ux, uy));
                            }
                        }
                    }
                }
            }
            if comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }
    }

    if best_comp.is_empty() {
        return None;
    }

    let min_x = best_comp.iter().map(|(x, _)| *x).min().unwrap_or(0);
    let max_x = best_comp.iter().map(|(x, _)| *x).max().unwrap_or(0);
    let min_y = best_comp.iter().map(|(_, y)| *y).min().unwrap_or(0);
    let max_y = best_comp.iter().map(|(_, y)| *y).max().unwrap_or(0);

    let x1 = ((min_x as f32) / (GW as f32) - 0.02).clamp(0.01, 0.95);
    let y1 = ((min_y as f32) / (GH as f32) - 0.04).clamp(0.01, 0.95);
    let x2 = (((max_x + 1) as f32) / (GW as f32) + 0.02).clamp(0.05, 0.99);
    let y2 = (((max_y + 1) as f32) / (GH as f32) + 0.04).clamp(0.05, 0.99);

    let w = x2 - x1;
    let h = y2 - y1;
    let area = w * h;
    // A real counter/barista zone is compact (never a full-width strip of seated café customers!)
    if w > 0.38 || h > 0.42 || !(0.015..=0.16).contains(&area) {
        return None;
    }

    Some(RegionConfig {
        id: "auto_staff_01".to_string(),
        name: "Personel / Tezgah (Oto)".to_string(),
        category: "Otomatik Personel Kesfi".to_string(),
        kind: RegionKind::Exclusion,
        color_hex: "#8B5CF6".to_string(),
        capacity_alert: 0,
        polygon: vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        sensor_node_id: None,
    })
}

/// Discover high-traffic supermarket aisles / corridors automatically from footpoint density.
fn discover_market_aisles(
    frames_persons: &[Vec<[f32; 4]>],
    total_frames: usize,
) -> Vec<RegionConfig> {
    const GW: usize = 6;
    const GH: usize = 4;
    let mut cell_hits = [[0usize; GW]; GH];

    for boxes in frames_persons {
        let mut seen = [[false; GW]; GH];
        for &b in boxes {
            let fx = ((b[0] + b[2]) * 0.5).clamp(0.0, 0.999);
            let fy = b[3].clamp(0.0, 0.999);
            let gx = ((fx * GW as f32) as usize).min(GW - 1);
            let gy = ((fy * GH as f32) as usize).min(GH - 1);
            if !seen[gy][gx] {
                seen[gy][gx] = true;
                cell_hits[gy][gx] += 1;
            }
        }
    }

    let min_hits = (total_frames / 4).clamp(3, 20);
    let mut active = [[false; GW]; GH];
    for gy in 0..GH {
        for gx in 0..GW {
            if cell_hits[gy][gx] >= min_hits {
                active[gy][gx] = true;
            }
        }
    }

    // Group active cells by vertical column-clusters (left / center / right aisles)
    let mut visited = [[false; GW]; GH];
    let mut comps: Vec<(usize, [f32; 4])> = Vec::new();
    for gy in 0..GH {
        for gx in 0..GW {
            if !active[gy][gx] || visited[gy][gx] {
                continue;
            }
            let mut q = vec![(gx, gy)];
            visited[gy][gx] = true;
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (gx, gx, gy, gy);
            let mut score = 0usize;
            while let Some((x, y)) = q.pop() {
                score += cell_hits[y][x];
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                // Prefer vertical aisle grouping (up/down + at most 1 col neighbor if total width <= 2)
                for (dx, dy) in [(0i32, -1i32), (0, 1), (-1, 0), (1, 0)] {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx >= 0 && nx < GW as i32 && ny >= 0 && ny < GH as i32 {
                        let (ux, uy) = (nx as usize, ny as usize);
                        let next_w = max_x.max(ux) - min_x.min(ux) + 1;
                        if active[uy][ux] && !visited[uy][ux] && next_w <= 2 {
                            visited[uy][ux] = true;
                            q.push((ux, uy));
                        }
                    }
                }
            }
            let x1 = ((min_x as f32) / (GW as f32)).clamp(0.02, 0.94);
            let y1 = ((min_y as f32) / (GH as f32)).clamp(0.02, 0.94);
            let x2 = (((max_x + 1) as f32) / (GW as f32)).clamp(0.06, 0.98);
            let y2 = (((max_y + 1) as f32) / (GH as f32)).clamp(0.06, 0.98);
            comps.push((score, [x1, y1, x2, y2]));
        }
    }

    comps.sort_by(|a, b| b.0.cmp(&a.0));
    comps.truncate(3);
    comps.sort_by(|a, b| {
        let ca = (a.1[0] + a.1[2]) * 0.5;
        let cb = (b.1[0] + b.1[2]) * 0.5;
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });

    comps
        .into_iter()
        .enumerate()
        .map(|(idx, (_, b))| RegionConfig {
            id: format!("auto_aisle_{:02}", idx + 1),
            name: format!("Reyon / Koridor {} (Oto)", idx + 1),
            category: "Otomatik Koridor Kesfi".to_string(),
            kind: RegionKind::Aisle,
            color_hex: SEATING_PALETTE[idx % SEATING_PALETTE.len()].to_string(),
            capacity_alert: 6,
            polygon: vec![[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]],
            sensor_node_id: None,
        })
        .collect()
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[ra] = rb;
    }
}

fn percentile(vals: &mut [f32], q: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((vals.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_seating_clusters_and_barista_zone() {
        // 10 frames: 2 chairs clustered on the right (x=0.68..0.84), 1 counter-occluded barista on the left (x=0.05..0.18, y=0.35..0.58)
        let mut furn = Vec::new();
        let mut persons = Vec::new();
        for _ in 0..10 {
            furn.push(vec![[0.68, 0.56, 0.76, 0.78], [0.75, 0.58, 0.84, 0.80]]);
            persons.push(vec![
                [0.06, 0.36, 0.16, 0.58], // counter-occluded barista on left
                [0.35, 0.42, 0.48, 0.90], // full-body standing customer in center
            ]);
        }

        let regions = auto_discover_layout(&furn, &persons, BusinessProfile::Cafe);
        assert!(regions.iter().any(|r| r.kind == RegionKind::Table));
        assert!(regions.iter().any(|r| r.kind == RegionKind::Exclusion));

        let seat = regions.iter().find(|r| r.kind == RegionKind::Table).unwrap();
        assert!(seat.polygon[0][0] >= 0.60, "Seating should be on right side");

        let staff = regions.iter().find(|r| r.kind == RegionKind::Exclusion).unwrap();
        assert!(staff.polygon[1][0] <= 0.30, "Barista should be on left side");
    }
}
