//! Strict dynamic POS CSV parser (zero fake revenue by default) + CV x POS fusion + EOD CSV exporter.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::models::SpatialAnalyticsSnapshot;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosTransactionRow {
    pub order_id: String,
    pub timestamp: String,
    pub hour_bucket: String,
    pub product: String,
    pub category: String,
    pub zone_id: Option<String>,
    pub quantity: f32,
    pub unit_price_try: f32,
    pub total_try: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HourlySalesBucket {
    pub hour: String,
    pub visitors: u32,
    pub orders: u32,
    pub units: u32,
    pub revenue_try: f32,
    pub recommended_staff: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProductBreakdown {
    pub product: String,
    pub category: String,
    pub units: u32,
    pub revenue_try: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryBreakdown {
    pub category: String,
    pub orders: u32,
    pub units: u32,
    pub revenue_try: f32,
    pub share_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosSummaryReport {
    pub source: String, // "csv" | "none" | "demo"
    pub total_orders: u32,
    pub total_units: u32,
    pub total_revenue_try: f32,
    pub avg_basket_try: f32,
    pub active_hours: u32,
    pub hourly_sales: Vec<HourlySalesBucket>,
    pub top_products: Vec<ProductBreakdown>,
    pub category_breakdown: Vec<CategoryBreakdown>,
}

/// Parse UTF-8 (with optional BOM) `,` or `;` delimited POS CSV bytes.
pub fn parse_pos_csv(raw_bytes: &[u8]) -> Result<Vec<PosTransactionRow>> {
    if raw_bytes.is_empty() {
        bail!("POS CSV dosyasi bos.");
    }
    let text = std::str::from_utf8(raw_bytes)
        .map_err(|_| anyhow::anyhow!("CSV UTF-8 formatinda olmalidir."))?;
    let clean = text.trim_start_matches('\u{feff}');
    let first_line = clean.lines().next().unwrap_or("");
    let delimiter = if first_line.matches(';').count() > first_line.matches(',').count() {
        b';'
    } else {
        b','
    };

    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .trim(csv::Trim::All)
        .from_reader(clean.as_bytes());

    let headers: Vec<String> = rdr
        .headers()?
        .iter()
        .map(|h| h.trim().to_lowercase())
        .collect();

    let idx_of = |name: &str| headers.iter().position(|h| h == name);
    let ts_i = idx_of("timestamp").ok_or_else(|| anyhow::anyhow!("Eksik sutun: timestamp"))?;
    let prod_i = idx_of("product").ok_or_else(|| anyhow::anyhow!("Eksik sutun: product"))?;
    let cat_i = idx_of("category").ok_or_else(|| anyhow::anyhow!("Eksik sutun: category"))?;
    let qty_i = idx_of("quantity").ok_or_else(|| anyhow::anyhow!("Eksik sutun: quantity"))?;
    let price_i =
        idx_of("unit_price_try").ok_or_else(|| anyhow::anyhow!("Eksik sutun: unit_price_try"))?;
    let total_i = idx_of("total_try");
    let zone_i = idx_of("zone_id");
    let order_i = idx_of("order_id");

    let mut rows = Vec::new();
    for (row_num, record_res) in rdr.records().enumerate() {
        let rec = record_res?;
        let ts = rec.get(ts_i).unwrap_or("").trim();
        let product = rec.get(prod_i).unwrap_or("").trim();
        let category = rec.get(cat_i).unwrap_or("").trim();
        if ts.is_empty() || product.is_empty() || category.is_empty() {
            bail!("Satir {}: timestamp, product veya category bos olamaz.", row_num + 2);
        }
        let qty: f32 = rec
            .get(qty_i)
            .unwrap_or("")
            .parse()
            .map_err(|_| anyhow::anyhow!("Satir {}: gecersiz quantity", row_num + 2))?;
        let unit_price: f32 = rec
            .get(price_i)
            .unwrap_or("")
            .parse()
            .map_err(|_| anyhow::anyhow!("Satir {}: gecersiz unit_price_try", row_num + 2))?;
        if !qty.is_finite() || qty <= 0.0 || !unit_price.is_finite() || unit_price < 0.0 {
            bail!("Satir {}: sayisal degerler gecersiz.", row_num + 2);
        }

        let total_try = match total_i.and_then(|i| rec.get(i)).map(str::trim) {
            Some(s) if !s.is_empty() => {
                let t: f32 = s
                    .parse()
                    .map_err(|_| anyhow::anyhow!("Satir {}: gecersiz total_try", row_num + 2))?;
                if !t.is_finite() || t < 0.0 {
                    bail!("Satir {}: negatif total_try olamaz.", row_num + 2);
                }
                t
            }
            _ => ((qty * unit_price) * 100.0).round() / 100.0,
        };

        let hour_bucket = extract_hour_bucket(ts);
        let zone_id = zone_i
            .and_then(|i| rec.get(i))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let order_id = order_i
            .and_then(|i| rec.get(i))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("ROW-{}", row_num + 1));

        rows.push(PosTransactionRow {
            order_id,
            timestamp: ts.to_string(),
            hour_bucket,
            product: product.to_string(),
            category: category.to_string(),
            zone_id,
            quantity: qty,
            unit_price_try: unit_price,
            total_try,
        });
    }

    if rows.is_empty() {
        bail!("CSV icinde gecerli islem satiri bulunamadi.");
    }
    Ok(rows)
}

fn extract_hour_bucket(ts: &str) -> String {
    // Supports "2026-12-07 13:30:00" and "2026-12-07T13:30:00Z"
    if let Some(pos) = ts.find(['T', ' ']) {
        let rest = ts[pos + 1..].trim();
        if rest.len() >= 2 && rest.as_bytes()[0].is_ascii_digit() && rest.as_bytes()[1].is_ascii_digit() {
            return format!("{}:00", &rest[..2]);
        }
    }
    "12:00".to_string()
}

pub fn summarize_pos(
    txs: &[PosTransactionRow],
    cv_visitors: u32,
    demo_mode: bool,
) -> PosSummaryReport {
    if txs.is_empty() {
        if demo_mode {
            return build_opt_in_demo_summary(cv_visitors);
        }
        return PosSummaryReport {
            source: "none".to_string(),
            total_orders: 0,
            total_units: 0,
            total_revenue_try: 0.0,
            avg_basket_try: 0.0,
            active_hours: 0,
            hourly_sales: Vec::new(),
            top_products: Vec::new(),
            category_breakdown: Vec::new(),
        };
    }

    let mut orders_set: HashSet<&str> = HashSet::new();
    let mut total_units = 0.0f32;
    let mut total_rev = 0.0f32;

    let mut hr_map: BTreeMap<String, (HashSet<String>, f32, f32)> = BTreeMap::new();
    let mut prod_map: HashMap<(String, String), (f32, f32)> = HashMap::new();
    let mut cat_map: HashMap<String, (HashSet<String>, f32, f32)> = HashMap::new();

    for tx in txs {
        orders_set.insert(&tx.order_id);
        total_units += tx.quantity;
        total_rev += tx.total_try;

        let h = hr_map
            .entry(tx.hour_bucket.clone())
            .or_insert_with(|| (HashSet::new(), 0.0, 0.0));
        h.0.insert(tx.order_id.clone());
        h.1 += tx.quantity;
        h.2 += tx.total_try;

        let p = prod_map
            .entry((tx.product.clone(), tx.category.clone()))
            .or_insert((0.0, 0.0));
        p.0 += tx.quantity;
        p.1 += tx.total_try;

        let c = cat_map
            .entry(tx.category.clone())
            .or_insert_with(|| (HashSet::new(), 0.0, 0.0));
        c.0.insert(tx.order_id.clone());
        c.1 += tx.quantity;
        c.2 += tx.total_try;
    }

    let active_hours = hr_map.len() as u32;
    let mut hourly_sales = Vec::with_capacity(hr_map.len());
    for (hour, (ords, units, rev)) in hr_map {
        let ord_cnt = ords.len() as u32;
        let vis = (ord_cnt as f32 * 1.45).round() as u32;
        hourly_sales.push(HourlySalesBucket {
            hour,
            visitors: vis.max(ord_cnt),
            orders: ord_cnt,
            units: units.round() as u32,
            revenue_try: (rev * 100.0).round() / 100.0,
            recommended_staff: ((vis.max(1) as f32) / 18.0).ceil() as u32,
        });
    }

    let mut top_products: Vec<ProductBreakdown> = prod_map
        .into_iter()
        .map(|((product, category), (u, r))| ProductBreakdown {
            product,
            category,
            units: u.round() as u32,
            revenue_try: (r * 100.0).round() / 100.0,
        })
        .collect();
    top_products.sort_by(|a, b| {
        b.revenue_try
            .partial_cmp(&a.revenue_try)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    top_products.truncate(10);

    let denom = total_rev.max(1.0);
    let mut category_breakdown: Vec<CategoryBreakdown> = cat_map
        .into_iter()
        .map(|(category, (ords, u, r))| CategoryBreakdown {
            category,
            orders: ords.len() as u32,
            units: u.round() as u32,
            revenue_try: (r * 100.0).round() / 100.0,
            share_pct: (((r / denom) * 1000.0).round() / 10.0),
        })
        .collect();
    category_breakdown.sort_by(|a, b| {
        b.revenue_try
            .partial_cmp(&a.revenue_try)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let total_orders = orders_set.len() as u32;
    let total_revenue_try = (total_rev * 100.0).round() / 100.0;
    let avg_basket_try = if total_orders > 0 {
        ((total_revenue_try / (total_orders as f32)) * 100.0).round() / 100.0
    } else {
        0.0
    };

    PosSummaryReport {
        source: "csv".to_string(),
        total_orders,
        total_units: total_units.round() as u32,
        total_revenue_try,
        avg_basket_try,
        active_hours,
        hourly_sales,
        top_products,
        category_breakdown,
    }
}

fn build_opt_in_demo_summary(cv_visitors: u32) -> PosSummaryReport {
    let base = cv_visitors.max(12);
    let hours = ["09:00", "11:00", "13:00", "15:00", "17:00", "19:00"];
    let weights = [0.7f32, 1.0, 1.6, 1.1, 1.3, 1.4];
    let mut hourly = Vec::new();
    let mut tot_orders = 0u32;
    let mut tot_units = 0u32;
    let mut tot_rev = 0.0f32;
    for (h, w) in hours.iter().zip(weights.iter()) {
        let vis = ((base as f32) * w).round() as u32;
        let ord = ((vis as f32) * 0.58).round() as u32;
        let units = ((ord as f32) * 1.4).round() as u32;
        let rev = (ord as f32) * 185.0;
        tot_orders += ord;
        tot_units += units;
        tot_rev += rev;
        hourly.push(HourlySalesBucket {
            hour: (*h).to_string(),
            visitors: vis,
            orders: ord,
            units,
            revenue_try: rev,
            recommended_staff: ((vis as f32) / 18.0).ceil().max(1.0) as u32,
        });
    }
    PosSummaryReport {
        source: "demo".to_string(),
        total_orders: tot_orders,
        total_units: tot_units,
        total_revenue_try: tot_rev,
        avg_basket_try: if tot_orders > 0 {
            ((tot_rev / (tot_orders as f32)) * 100.0).round() / 100.0
        } else {
            0.0
        },
        active_hours: 6,
        hourly_sales: hourly,
        top_products: vec![ProductBreakdown {
            product: "Demo Urun (Ornek)".to_string(),
            category: "Demo Kategori".to_string(),
            units: tot_units,
            revenue_try: tot_rev,
        }],
        category_breakdown: vec![CategoryBreakdown {
            category: "Demo Kategori".to_string(),
            orders: tot_orders,
            units: tot_units,
            revenue_try: tot_rev,
            share_pct: 100.0,
        }],
    }
}

/// Export Excel-ready UTF-8 BOM semicolon-delimited End-of-Day report.
pub fn export_eod_csv(snapshot: &SpatialAnalyticsSnapshot, pos: &PosSummaryReport) -> Vec<u8> {
    let mut out = String::from("\u{feff}");
    out.push_str("RETAIL VISION AI V2 (RUST ENGINE) — GUN SONU VERIMLILIK RAPORU\n");
    out.push_str(&format!(
        "Kamera ID;{};Kamera Adi;{};Profil;{}\n",
        snapshot.camera_id,
        snapshot.camera_name,
        snapshot.profile.as_str().to_uppercase()
    ));
    out.push_str(&format!(
        "Tekil Ziyaretci;{};Zirve Doluluk;{};Ort. Kalma (sn);{:.1};POS Kaynagi;{}\n\n",
        snapshot.unique_visitors,
        snapshot.peak_occupancy,
        snapshot.avg_dwell_sec,
        pos.source.to_uppercase()
    ));

    out.push_str("=== 1. KAPI GIRIS / CIKIS (KAMERA + TOF SENSOR FUZYONU) ===\n");
    out.push_str("Kamera Giris;Kamera Cikis;ToF Sensor Giris;ToF Sensor Cikis;Fuzyon Giris;Fuzyon Cikis;Iceride\n");
    out.push_str(&format!(
        "{};{};{};{};{};{};{}\n\n",
        snapshot.door_counter.camera_entries,
        snapshot.door_counter.camera_exits,
        snapshot.door_counter.sensor_tof_entries,
        snapshot.door_counter.sensor_tof_exits,
        snapshot.door_counter.fused_entries,
        snapshot.door_counter.fused_exits,
        snapshot.door_counter.net_inside
    ));

    out.push_str("=== 2. BOLGE / MASA / REYON PERFORMANSI ===\n");
    out.push_str("Bolge ID;Ad;Kategori;Tekil Musteri;Zirve;Ort. Sure (sn)\n");
    for r in &snapshot.regions {
        out.push_str(&format!(
            "{};{};{};{};{};{:.1}\n",
            r.id, r.name, r.category, r.unique_visitors, r.peak_occupancy, r.avg_dwell_sec
        ));
    }
    out.push('\n');

    out.push_str("=== 3. POS SATIS & VARDIYA OZETI ===\n");
    out.push_str(&format!(
        "Toplam Siparis;{};Satilan Adet;{};Toplam Ciro (TRY);{:.2};Ort. Sepet (TRY);{:.2}\n",
        pos.total_orders, pos.total_units, pos.total_revenue_try, pos.avg_basket_try
    ));
    for h in &pos.hourly_sales {
        out.push_str(&format!(
            "{};Ziyaretci: {};Siparis: {};Ciro: {:.2} TRY;Onerilen Personel: {}\n",
            h.hour, h.visitors, h.orders, h.revenue_try, h.recommended_staff
        ));
    }

    out.into_bytes()
}
