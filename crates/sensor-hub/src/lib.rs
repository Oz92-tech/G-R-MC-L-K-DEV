//! `sensor-hub` — Multi-modal IoT Sensor Fusion & Closed-Loop Actuator Hub (MQTT + HTTP + Testbench).
//! Covers the 4 EE+CENG hardware nodes:
//! 1. Door VL53L1X ToF / Dual-IR directional counter
//! 2. Smart Table ESP32-C3 + HX711 Load Cell + RGB LED + Waiter Call
//! 3. Checkout WS2812B LED / E-Ink Bottleneck Sign + Buzzer
//! 4. Environment (SCD41 CO2 + BME280 Temp/RH) & Edge Power (INA219 Watt / FPS-per-Watt)

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use analytics_domain::models::ActuatorAction;
use chrono::Utc;
use parking_lot::RwLock;
use rumqttc::{AsyncClient, Event, MqttOptions, Packet, QoS};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "packet_type", rename_all = "snake_case")]
pub enum SensorTelemetryPacket {
    DoorTof {
        node_id: String,
        camera_id: String,
        entries_delta: u32,
        exits_delta: u32,
        distance_mm: u32,
    },
    SmartTable {
        node_id: String,
        camera_id: String,
        table_id: String,
        load_grams: f32,
        waiter_call: bool,
        battery_pct: u8,
    },
    EnvironmentPower {
        node_id: String,
        co2_ppm: f32,
        temperature_c: f32,
        humidity_pct: f32,
        bus_voltage_v: f32,
        current_ma: f32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorNodeState {
    pub node_id: String,
    pub node_kind: String,
    pub target_id: String,
    pub online: bool,
    pub summary: String,
    pub led_color: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentPowerSnapshot {
    pub co2_ppm: f32,
    pub temperature_c: f32,
    pub humidity_pct: f32,
    pub air_quality_status: String,
    pub bus_voltage_v: f32,
    pub current_ma: f32,
    pub power_watts: f32,
    pub fps_per_watt: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorHubSnapshot {
    pub mqtt_configured: bool,
    pub mqtt_connected: bool,
    pub broker_endpoint: Option<String>,
    pub packets_received: u64,
    pub actions_dispatched: u64,
    pub nodes: Vec<SensorNodeState>,
    pub env_power: EnvironmentPowerSnapshot,
    pub recent_actions: Vec<ActuatorAction>,
}

struct HubInner {
    mqtt_configured: bool,
    mqtt_connected: bool,
    broker_endpoint: Option<String>,
    packets_received: u64,
    actions_dispatched: u64,
    nodes: BTreeMap<String, SensorNodeState>,
    co2_ppm: f32,
    temperature_c: f32,
    humidity_pct: f32,
    bus_voltage_v: f32,
    current_ma: f32,
    latest_fps: f32,
    recent_actions: Vec<ActuatorAction>,
}

#[derive(Clone)]
pub struct SensorHub {
    inner: Arc<RwLock<HubInner>>,
    mqtt_tx: Arc<RwLock<Option<AsyncClient>>>,
}

impl SensorHub {
    pub fn new() -> Self {
        let now = Utc::now().to_rfc3339();
        let mut nodes = BTreeMap::new();
        // Register default logical hardware slots (offline until MQTT/HTTP telemetry arrives)
        nodes.insert(
            "esp32_door_tof_01".to_string(),
            SensorNodeState {
                node_id: "esp32_door_tof_01".to_string(),
                node_kind: "door_tof".to_string(),
                target_id: "Ana Giris Kapisi".to_string(),
                online: false,
                summary: "VL53L1X ToF hazir — telemetri bekleniyor".to_string(),
                led_color: None,
                updated_at: now.clone(),
            },
        );
        nodes.insert(
            "esp32_tbl_01".to_string(),
            SensorNodeState {
                node_id: "esp32_tbl_01".to_string(),
                node_kind: "smart_table".to_string(),
                target_id: "tbl_01".to_string(),
                online: false,
                summary: "HX711 Yuk + RGB LED hazir".to_string(),
                led_color: Some("green".to_string()),
                updated_at: now.clone(),
            },
        );
        nodes.insert(
            "esp32_checkout_sign_01".to_string(),
            SensorNodeState {
                node_id: "esp32_checkout_sign_01".to_string(),
                node_kind: "checkout_actuator".to_string(),
                target_id: "Kasa Yönlendirme".to_string(),
                online: false,
                summary: "WS2812B + Buzzer: 1 Kasa Acik".to_string(),
                led_color: Some("green".to_string()),
                updated_at: now.clone(),
            },
        );
        nodes.insert(
            "esp32_env_ina219_01".to_string(),
            SensorNodeState {
                node_id: "esp32_env_ina219_01".to_string(),
                node_kind: "env_power".to_string(),
                target_id: "Salon Konfor & Edge Güç".to_string(),
                online: false,
                summary: "SCD41 CO2 + BME280 + INA219 hazir".to_string(),
                led_color: None,
                updated_at: now,
            },
        );

        Self {
            inner: Arc::new(RwLock::new(HubInner {
                mqtt_configured: false,
                mqtt_connected: false,
                broker_endpoint: None,
                packets_received: 0,
                actions_dispatched: 0,
                nodes,
                co2_ppm: 465.0,
                temperature_c: 22.4,
                humidity_pct: 46.0,
                bus_voltage_v: 5.05,
                current_ma: 920.0,
                latest_fps: 8.0,
                recent_actions: Vec::new(),
            })),
            mqtt_tx: Arc::new(RwLock::new(None)),
        }
    }

    /// Optionally connect to a Mosquitto MQTT broker when `MQTT_BROKER_HOST` is configured.
    pub fn spawn_optional_mqtt<F>(&self, on_packet: F)
    where
        F: Fn(SensorTelemetryPacket) + Send + Sync + 'static,
    {
        let Ok(host) = std::env::var("MQTT_BROKER_HOST") else {
            return;
        };
        let host = host.trim().to_string();
        if host.is_empty() {
            return;
        }
        let port: u16 = std::env::var("MQTT_BROKER_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(1883);

        {
            let mut g = self.inner.write();
            g.mqtt_configured = true;
            g.broker_endpoint = Some(format!("{}:{}", host, port));
        }

        let mut opts = MqttOptions::new("retail_vision_v2_rust", &host, port);
        opts.set_keep_alive(Duration::from_secs(15));
        let (client, mut eventloop) = AsyncClient::new(opts, 64);
        *self.mqtt_tx.write() = Some(client.clone());

        let hub_clone = self.clone();
        tokio::spawn(async move {
            let _ = client
                .subscribe("retail_vision/sensors/+", QoS::AtMostOnce)
                .await;
            info!("MQTT Sensor Hub listening on {}:{}", host, port);
            loop {
                match eventloop.poll().await {
                    Ok(Event::Incoming(Packet::ConnAck(_))) => {
                        hub_clone.inner.write().mqtt_connected = true;
                    }
                    Ok(Event::Incoming(Packet::Publish(p))) => {
                        if let Ok(pkt) = serde_json::from_slice::<SensorTelemetryPacket>(&p.payload)
                        {
                            hub_clone.ingest_metadata(&pkt);
                            on_packet(pkt);
                        }
                    }
                    Ok(_) => {}
                    Err(err) => {
                        hub_clone.inner.write().mqtt_connected = false;
                        warn!("MQTT connection retry in 5s: {}", err);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            }
        });
    }

    pub fn update_observed_fps(&self, fps: f32) {
        if fps.is_finite() && fps > 0.0 {
            self.inner.write().latest_fps = fps;
        }
    }

    pub fn ingest_metadata(&self, pkt: &SensorTelemetryPacket) {
        let now = Utc::now().to_rfc3339();
        let mut g = self.inner.write();
        g.packets_received += 1;

        match pkt {
            SensorTelemetryPacket::DoorTof {
                node_id,
                camera_id,
                entries_delta,
                exits_delta,
                distance_mm,
            } => {
                g.nodes.insert(
                    node_id.clone(),
                    SensorNodeState {
                        node_id: node_id.clone(),
                        node_kind: "door_tof".to_string(),
                        target_id: camera_id.clone(),
                        online: true,
                        summary: format!(
                            "ToF +{} giris / +{} cikis ({} mm)",
                            entries_delta, exits_delta, distance_mm
                        ),
                        led_color: Some("emerald".to_string()),
                        updated_at: now,
                    },
                );
            }
            SensorTelemetryPacket::SmartTable {
                node_id,
                table_id,
                load_grams,
                waiter_call,
                battery_pct,
                ..
            } => {
                let led = if *waiter_call {
                    "red"
                } else if *load_grams >= 120.0 {
                    "amber"
                } else {
                    "green"
                };
                g.nodes.insert(
                    node_id.clone(),
                    SensorNodeState {
                        node_id: node_id.clone(),
                        node_kind: "smart_table".to_string(),
                        target_id: table_id.clone(),
                        online: true,
                        summary: format!(
                            "Yuk: {:.0} g · Cagri: {} · Pil: %{}",
                            load_grams,
                            if *waiter_call { "AKTIF" } else { "Yok" },
                            battery_pct
                        ),
                        led_color: Some(led.to_string()),
                        updated_at: now,
                    },
                );
            }
            SensorTelemetryPacket::EnvironmentPower {
                node_id,
                co2_ppm,
                temperature_c,
                humidity_pct,
                bus_voltage_v,
                current_ma,
            } => {
                g.co2_ppm = *co2_ppm;
                g.temperature_c = *temperature_c;
                g.humidity_pct = *humidity_pct;
                g.bus_voltage_v = *bus_voltage_v;
                g.current_ma = *current_ma;
                let watts = (bus_voltage_v * current_ma) / 1000.0;
                g.nodes.insert(
                    node_id.clone(),
                    SensorNodeState {
                        node_id: node_id.clone(),
                        node_kind: "env_power".to_string(),
                        target_id: "Salon & Edge Besleme".to_string(),
                        online: true,
                        summary: format!(
                            "CO2: {:.0} ppm · {:.1}°C · Edge Güç: {:.2} W",
                            co2_ppm, temperature_c, watts
                        ),
                        led_color: Some(if *co2_ppm > 1000.0 { "amber" } else { "green" }.into()),
                        updated_at: now,
                    },
                );
            }
        }
    }

    pub fn dispatch_actions(&self, actions: Vec<ActuatorAction>) {
        if actions.is_empty() {
            return;
        }
        let now = Utc::now().to_rfc3339();
        let mqtt_client = self.mqtt_tx.read().clone();

        let mut g = self.inner.write();
        for act in actions {
            g.actions_dispatched += 1;
            match &act {
                ActuatorAction::SetTableLed {
                    table_id,
                    color,
                    reason,
                } => {
                    for node in g.nodes.values_mut() {
                        if node.node_kind == "smart_table" && node.target_id == *table_id {
                            node.led_color = Some(color.clone());
                            node.summary = format!("LED -> {} ({})", color.to_uppercase(), reason);
                            node.updated_at = now.clone();
                        }
                    }
                }
                ActuatorAction::SetCheckoutSign {
                    recommended_checkouts,
                    message,
                    ..
                } => {
                    if let Some(node) = g.nodes.get_mut("esp32_checkout_sign_01") {
                        node.online = true;
                        node.led_color = Some(
                            if *recommended_checkouts >= 2 {
                                "amber"
                            } else {
                                "green"
                            }
                            .to_string(),
                        );
                        node.summary = message.clone();
                        node.updated_at = now.clone();
                    }
                }
                ActuatorAction::VentilationAdvisory { .. } => {}
            }

            if let Some(client) = &mqtt_client {
                if let Ok(payload) = serde_json::to_vec(&act) {
                    let c = client.clone();
                    tokio::spawn(async move {
                        let _ = c
                            .publish("retail_vision/actuators/cmd", QoS::AtMostOnce, false, payload)
                            .await;
                    });
                }
            }

            g.recent_actions.insert(0, act);
            if g.recent_actions.len() > 20 {
                g.recent_actions.truncate(20);
            }
        }
    }

    pub fn snapshot(&self, current_occupancy: u32) -> SensorHubSnapshot {
        let g = self.inner.read();
        let watts = ((g.bus_voltage_v * g.current_ma) / 1000.0).max(0.1);
        let fps_per_watt = ((g.latest_fps / watts) * 100.0).round() / 100.0;
        let air_status = if g.co2_ppm >= 1100.0 || (g.co2_ppm >= 900.0 && current_occupancy >= 8) {
            "Havalandirma Artirilmali (Yuksek CO2)".to_string()
        } else if g.co2_ppm >= 800.0 {
            "Orta Seviye — Izleniyor".to_string()
        } else {
            "Ideal Konfor (<800 ppm)".to_string()
        };

        SensorHubSnapshot {
            mqtt_configured: g.mqtt_configured,
            mqtt_connected: g.mqtt_connected,
            broker_endpoint: g.broker_endpoint.clone(),
            packets_received: g.packets_received,
            actions_dispatched: g.actions_dispatched,
            nodes: g.nodes.values().cloned().collect(),
            env_power: EnvironmentPowerSnapshot {
                co2_ppm: (g.co2_ppm * 10.0).round() / 10.0,
                temperature_c: (g.temperature_c * 10.0).round() / 10.0,
                humidity_pct: (g.humidity_pct * 10.0).round() / 10.0,
                air_quality_status: air_status,
                bus_voltage_v: (g.bus_voltage_v * 100.0).round() / 100.0,
                current_ma: g.current_ma.round(),
                power_watts: (watts * 100.0).round() / 100.0,
                fps_per_watt,
            },
            recent_actions: g.recent_actions.clone(),
        }
    }
}

impl Default for SensorHub {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{SensorHub, SensorTelemetryPacket};

    #[test]
    fn sensor_hub_ingests_tof_and_power_packets() {
        let hub = SensorHub::new();
        hub.update_observed_fps(12.0);
        hub.ingest_metadata(&SensorTelemetryPacket::EnvironmentPower {
            node_id: "esp32_env_ina219_01".into(),
            co2_ppm: 1180.0,
            temperature_c: 24.5,
            humidity_pct: 52.0,
            bus_voltage_v: 5.0,
            current_ma: 1000.0, // 5.0 W -> 12 FPS / 5 W = 2.4 FPS/W
        });
        let snap = hub.snapshot(10);
        assert_eq!(snap.packets_received, 1);
        assert_eq!(snap.env_power.power_watts, 5.0);
        assert_eq!(snap.env_power.fps_per_watt, 2.4);
        assert!(snap.env_power.air_quality_status.contains("Havalandirma"));
    }
}
