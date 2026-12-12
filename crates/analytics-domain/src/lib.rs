//! `analytics-domain` — Domain-agnostic spatial engine with pluggable Cafe & Market profiles and POS fusion.

pub mod auto_layout;
pub mod cafe_profile;
pub mod door_counter;
pub mod engine;
pub mod geometry;
pub mod market_profile;
pub mod models;
pub mod pos_fusion;

#[cfg(test)]
mod tests {
    use vision_core::types::{BBox, TrackedPerson};

    use crate::engine::{starter_regions, SpatialSession};
    use crate::models::{AnalyticsSettings, BusinessProfile, TableStatus};
    use crate::pos_fusion::{parse_pos_csv, summarize_pos};

    #[test]
    fn pos_summary_is_empty_none_by_default_and_parses_real_csv() {
        let empty = summarize_pos(&[], 25, false);
        assert_eq!(empty.source, "none");
        assert_eq!(empty.total_revenue_try, 0.0);

        let csv = b"timestamp,product,category,quantity,unit_price_try,zone_id,order_id\n\
                    2026-12-10 13:15:00,Iced Latte,Kahve,2,140.0,tbl_01,ORD-1\n";
        let rows = parse_pos_csv(csv).expect("valid CSV");
        assert_eq!(rows.len(), 1);
        let real = summarize_pos(&rows, 25, false);
        assert_eq!(real.source, "csv");
        assert_eq!(real.total_orders, 1);
        assert_eq!(real.total_revenue_try, 280.0);
    }

    #[test]
    fn cafe_table_transitions_empty_to_occupied_to_needs_cleaning() {
        let mut settings = AnalyticsSettings::default();
        settings.occupy_debounce_sec = 0.5;
        settings.vacate_debounce_sec = 0.5;
        settings.min_session_for_clean_sec = 1.0;

        let mut session = SpatialSession::new(
            "cafe_1".into(),
            "Kafe Test".into(),
            BusinessProfile::Cafe,
            "video".into(),
            true,
            "test.mp4".into(),
            "ONNX".into(),
            2.0, // 0.5 sec per step
            starter_regions(BusinessProfile::Cafe),
            None,
            settings,
        );

        // Customer inside tbl_01 ([0.08..0.42, 0.25..0.78]) on 100x100 frame
        let cust = TrackedPerson {
            track_id: 1,
            bbox: BBox { x1: 18.0, y1: 30.0, x2: 32.0, y2: 65.0 },
            confidence: 0.9,
            age_frames: 5,
        };
        for _ in 0..4 {
            session.step_frame(&[cust.clone()], 100, 100);
        }
        let snap1 = session.snapshot("none", None, 0);
        assert_eq!(snap1.cafe.unwrap().tables[0].status, TableStatus::Occupied);

        // Customer leaves -> heat decays & vacate debounce triggers NeedsCleaning
        for _ in 0..16 {
            session.step_frame(&[], 100, 100);
        }
        let snap2 = session.snapshot("none", None, 0);
        assert_eq!(snap2.cafe.unwrap().tables[0].status, TableStatus::NeedsCleaning);

        // Waiter marks cleaned -> Empty
        assert!(session.mark_table_cleaned("tbl_01"));
        let snap3 = session.snapshot("none", None, 0);
        assert_eq!(snap3.cafe.unwrap().tables[0].status, TableStatus::Empty);
    }

    #[test]
    fn market_dynamic_queue_triggers_second_checkout_recommendation() {
        let mut settings = AnalyticsSettings::default();
        settings.checkout_anchor = Some([0.50, 0.25]);
        settings.queue_distance_norm = 1.2;

        let mut session = SpatialSession::new(
            "mkt_1".into(),
            "Market Test".into(),
            BusinessProfile::Market,
            "video".into(),
            true,
            "mkt.mp4".into(),
            "ONNX".into(),
            4.0,
            starter_regions(BusinessProfile::Market),
            None,
            settings,
        );

        // 4 customers lined up from checkout anchor (0.50, 0.25) downwards
        let queue_people: Vec<TrackedPerson> = (0..4)
            .map(|i| {
                let y = 22.0 + (i as f32) * 10.0;
                TrackedPerson {
                    track_id: (i + 1) as u64,
                    bbox: BBox { x1: 45.0, y1: y, x2: 55.0, y2: y + 18.0 },
                    confidence: 0.88,
                    age_frames: 4,
                }
            })
            .collect();

        session.step_frame(&queue_people, 100, 100);
        let snap = session.snapshot("none", None, 0);
        let dq = snap.market.unwrap().dynamic_queue;
        assert_eq!(dq.current_queue_length, 4);
        assert_eq!(dq.recommended_open_checkouts, 2);
        assert!(dq.bottleneck_alert);
    }
}
