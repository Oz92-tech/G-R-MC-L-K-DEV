"""3-Layer Bayesian IoT Sensor Fusion Hub for Retail Vision AI v3.5.

Provides:
1. Heartbeat tracking & exponential stale-data confidence decay (15s timeout -> automatic camera failover).
2. Confidence-weighted Bayesian fusion for Smart Table occupancy (camera + load/mmWave/PIR) & ToF Door counters (VL53L1X).
3. Explicit camera-vs-sensor conflict detection + `/api/v1/sensors/simulate` hardware-in-the-loop test harness.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from threading import Lock
from typing import Any


class SensorHub:
    def __init__(self, stale_timeout_sec: float = 15.0) -> None:
        self._lock = Lock()
        self.stale_timeout_sec = max(5.0, float(stale_timeout_sec))
        self.packets_received = 0
        self.actions_dispatched = 0
        self.observed_fps = 0.0
        self.nodes: dict[str, dict[str, Any]] = {}
        self.recent_actions: list[dict[str, Any]] = []
        self.conflicts: list[dict[str, Any]] = []
        # Cumulative door ToF readings keyed by target_id
        self._door_tof_totals: dict[str, dict[str, Any]] = {}
        # Latest smart_table sensor readings keyed by target_id
        self._table_sensors: dict[str, dict[str, Any]] = {}
        self.env_power = {
            "co2_ppm": 540.0,
            "temperature_c": 22.4,
            "humidity_pct": 46.0,
            "air_quality_status": "Normal",
            "bus_voltage_v": 12.1,
            "current_ma": 780.0,
            "power_watts": 9.44,
            "fps_per_watt": 0.0,
        }

    def _freshness(self, updated_epoch: float, base_conf: float = 0.90, now_epoch: float | None = None) -> tuple[bool, float, str, float]:
        """Compute (is_online, decayed_confidence, health_status, age_sec)."""
        now_t = time.time() if now_epoch is None else now_epoch
        age = max(0.0, now_t - float(updated_epoch))
        if age > self.stale_timeout_sec:
            return False, 0.0, "stale", round(age, 1)
        decay = math.exp(-age / max(4.0, self.stale_timeout_sec * 0.65))
        conf = round(max(0.0, min(1.0, float(base_conf) * decay)), 3)
        status = "online" if age <= (self.stale_timeout_sec * 0.5) else "degraded"
        return True, conf, status, round(age, 1)

    def update_observed_fps(self, fps: float) -> None:
        with self._lock:
            self.observed_fps = max(0.0, float(fps))
            pw = max(0.1, float(self.env_power["power_watts"]))
            self.env_power["fps_per_watt"] = round(self.observed_fps / pw, 2)

    def ingest(self, pkt: dict[str, Any]) -> dict[str, Any]:
        now_epoch = float(pkt.get("_epoch_override") or time.time())
        now_iso = datetime.fromtimestamp(now_epoch, tz=UTC).isoformat()
        with self._lock:
            self.packets_received += 1
            kind = str(pkt.get("kind") or pkt.get("node_kind") or "generic")
            node_id = str(pkt.get("node_id") or f"node_{self.packets_received}")
            target_id = str(pkt.get("table_id") or pkt.get("door_id") or pkt.get("target_id") or "default")
            base_conf = float(pkt.get("confidence", 0.92))

            if kind == "smart_table":
                grams = float(pkt.get("load_grams", 0.0))
                presence_prob = pkt.get("presence_prob")
                if presence_prob is None:
                    # Smooth sigmoid around 80g load threshold -> probability in [0.05, 0.96]
                    presence_prob = 1.0 / (1.0 + math.exp(-(grams - 80.0) / 25.0))
                presence_prob = max(0.02, min(0.98, float(presence_prob)))
                call = bool(pkt.get("waiter_call", False))
                led = "amber" if call else ("blue" if grams >= 80.0 or presence_prob >= 0.6 else "green")
                self._table_sensors[target_id] = {
                    "node_id": node_id,
                    "load_grams": grams,
                    "presence_prob": round(presence_prob, 3),
                    "waiter_call": call,
                    "base_conf": base_conf,
                    "updated_epoch": now_epoch,
                }
                self.nodes[node_id] = {
                    "node_id": node_id,
                    "node_kind": "smart_table",
                    "target_id": target_id,
                    "online": True,
                    "health_status": "online",
                    "confidence": round(base_conf, 3),
                    "presence_prob": round(presence_prob, 3),
                    "summary": f"{grams:.0f} g yuk · P={presence_prob:.2f}" + (" · Garson Cagrisi" if call else ""),
                    "led_color": led,
                    "updated_at": now_iso,
                    "_updated_epoch": now_epoch,
                    "_base_conf": base_conf,
                }
                if call or grams >= 80.0:
                    self.actions_dispatched += 1
                    self.recent_actions.insert(
                        0,
                        {"action": "set_table_led", "table_id": target_id, "color": led, "timestamp": now_iso},
                    )
            elif kind == "door_tof":
                ent = int(pkt.get("entries_delta", 0))
                ex = int(pkt.get("exits_delta", 0))
                prev = self._door_tof_totals.get(target_id) or {"entries": 0, "exits": 0}
                if bool(pkt.get("reset_totals", False)):
                    prev = {"entries": 0, "exits": 0}
                tot_ent = max(0, int(prev["entries"]) + ent)
                tot_ex = max(0, int(prev["exits"]) + ex)
                self._door_tof_totals[target_id] = {
                    "node_id": node_id,
                    "entries": tot_ent,
                    "exits": tot_ex,
                    "base_conf": base_conf,
                    "updated_epoch": now_epoch,
                }
                self.nodes[node_id] = {
                    "node_id": node_id,
                    "node_kind": "door_tof",
                    "target_id": target_id,
                    "online": True,
                    "health_status": "online",
                    "confidence": round(base_conf, 3),
                    "summary": f"Toplam {tot_ent} giris / {tot_ex} cikis (VL53L1X)",
                    "led_color": "blue",
                    "updated_at": now_iso,
                    "_updated_epoch": now_epoch,
                    "_base_conf": base_conf,
                }
            elif kind == "env_power":
                co2 = float(pkt.get("co2_ppm", self.env_power["co2_ppm"]))
                temp = float(pkt.get("temperature_c", self.env_power["temperature_c"]))
                hum = float(pkt.get("humidity_pct", self.env_power["humidity_pct"]))
                v = float(pkt.get("bus_voltage_v", self.env_power["bus_voltage_v"]))
                ma = float(pkt.get("current_ma", self.env_power["current_ma"]))
                watts = round((v * ma) / 1000.0, 2)
                self.env_power.update(
                    {
                        "co2_ppm": round(co2, 1),
                        "temperature_c": round(temp, 1),
                        "humidity_pct": round(hum, 1),
                        "air_quality_status": "Yuksek CO2" if co2 >= 1000 else "Normal",
                        "bus_voltage_v": round(v, 2),
                        "current_ma": round(ma, 1),
                        "power_watts": watts,
                        "fps_per_watt": round(self.observed_fps / max(0.1, watts), 2),
                    }
                )
                self.nodes[node_id] = {
                    "node_id": node_id,
                    "node_kind": "env_power",
                    "target_id": target_id,
                    "online": True,
                    "health_status": "online",
                    "confidence": round(base_conf, 3),
                    "summary": f"{co2:.0f} ppm · {watts:.2f} W",
                    "led_color": "green",
                    "updated_at": now_iso,
                    "_updated_epoch": now_epoch,
                    "_base_conf": base_conf,
                }
            else:
                self.nodes[node_id] = {
                    "node_id": node_id,
                    "node_kind": kind,
                    "target_id": target_id,
                    "online": True,
                    "health_status": "online",
                    "confidence": round(base_conf, 3),
                    "summary": str(pkt.get("summary") or "Aktif"),
                    "led_color": pkt.get("led_color"),
                    "updated_at": now_iso,
                    "_updated_epoch": now_epoch,
                    "_base_conf": base_conf,
                }

            self.recent_actions = self.recent_actions[:20]
        return self.snapshot()

    def fuse_door_counts(
        self,
        cam_entries: int,
        cam_exits: int,
        *,
        target_id: str = "default",
        cam_confidence: float = 0.80,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Confidence-weighted fusion of Camera DoorLineCounter + live VL53L1X ToF beam."""
        with self._lock:
            rec = self._door_tof_totals.get(target_id) or (
                next(iter(self._door_tof_totals.values()), None) if self._door_tof_totals else None
            )
            if rec is None:
                return {
                    "sensor_tof_entries": 0,
                    "sensor_tof_exits": 0,
                    "fused_entries": int(cam_entries),
                    "fused_exits": int(cam_exits),
                    "fusion_mode": "camera_only",
                    "sensor_health": "none",
                    "sensor_weight": 0.0,
                }
            online, s_conf, health, age_sec = self._freshness(rec["updated_epoch"], rec["base_conf"], now_epoch)
            tof_ent = int(rec["entries"])
            tof_ex = int(rec["exits"])
            if not online or s_conf <= 0.05:
                return {
                    "sensor_tof_entries": tof_ent,
                    "sensor_tof_exits": tof_ex,
                    "fused_entries": int(cam_entries),
                    "fused_exits": int(cam_exits),
                    "fusion_mode": "camera_failover_stale_sensor",
                    "sensor_health": health,
                    "sensor_age_sec": age_sec,
                    "sensor_weight": 0.0,
                }

            w_cam = max(0.05, float(cam_confidence))
            w_tof = s_conf
            w_sum = w_cam + w_tof
            fused_ent = int(round((w_cam * cam_entries + w_tof * tof_ent) / w_sum))
            fused_ex = int(round((w_cam * cam_exits + w_tof * tof_ex) / w_sum))
            # Detect meaningful drift (>2 people discrepancy) between camera and ToF beam
            conflict = abs(cam_entries - tof_ent) >= 3 or abs(cam_exits - tof_ex) >= 3
            return {
                "sensor_tof_entries": tof_ent,
                "sensor_tof_exits": tof_ex,
                "fused_entries": fused_ent,
                "fused_exits": fused_ex,
                "fusion_mode": "bayesian_camera_tof",
                "sensor_health": health,
                "sensor_age_sec": age_sec,
                "sensor_weight": round(w_tof / w_sum, 3),
                "conflict_detected": conflict,
            }

    def fuse_table_occupancy(
        self,
        table_id: str,
        cam_occupied: bool,
        *,
        cam_prob: float | None = None,
        cam_confidence: float = 0.78,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Bayesian log-odds fusion of Camera table occupancy + live smart_table weight/mmWave sensor."""
        p_cam = float(cam_prob) if cam_prob is not None else (0.88 if cam_occupied else 0.12)
        p_cam = max(0.02, min(0.98, p_cam))
        with self._lock:
            rec = self._table_sensors.get(table_id)
            if rec is None:
                return {
                    "table_id": table_id,
                    "fused_occupied": bool(cam_occupied),
                    "fused_prob": round(p_cam, 3),
                    "fusion_mode": "camera_only",
                    "sensor_health": "none",
                    "conflict": False,
                }
            online, s_conf, health, age_sec = self._freshness(rec["updated_epoch"], rec["base_conf"], now_epoch)
            if not online or s_conf <= 0.05:
                return {
                    "table_id": table_id,
                    "fused_occupied": bool(cam_occupied),
                    "fused_prob": round(p_cam, 3),
                    "fusion_mode": "camera_failover_stale_sensor",
                    "sensor_health": health,
                    "sensor_age_sec": age_sec,
                    "conflict": False,
                }

            p_sen = max(0.02, min(0.98, float(rec["presence_prob"])))
            # Confidence-weighted log-odds Bayesian update
            lo_cam = math.log(p_cam / (1.0 - p_cam)) * max(0.1, float(cam_confidence))
            lo_sen = math.log(p_sen / (1.0 - p_sen)) * s_conf
            lo_fused = lo_cam + lo_sen
            p_fused = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, lo_fused))))
            fused_occ = p_fused >= 0.55

            conflict = (not cam_occupied) and (p_sen >= 0.75)
            conflict_note = None
            if conflict:
                conflict_note = f"Kamera bos, sensor {rec['load_grams']:.0f}g algiladi (tabak/ortulme kontrolu)"
                self.conflicts.insert(
                    0,
                    {
                        "table_id": table_id,
                        "node_id": rec["node_id"],
                        "note": conflict_note,
                        "fused_prob": round(p_fused, 3),
                        "timestamp": datetime.now(UTC).isoformat(),
                    },
                )
                self.conflicts = self.conflicts[:20]

            return {
                "table_id": table_id,
                "fused_occupied": fused_occ,
                "fused_prob": round(p_fused, 3),
                "fusion_mode": "bayesian_camera_sensor",
                "sensor_health": health,
                "sensor_age_sec": age_sec,
                "sensor_weight": round(s_conf / (s_conf + max(0.1, float(cam_confidence))), 3),
                "conflict": conflict,
                "conflict_note": conflict_note,
            }

    def simulate_scenario(self, scenario: str, target_id: str = "auto_table_3") -> dict[str, Any]:
        """Run a deterministic Hardware-in-the-Loop sensor fusion scenario for QA / live demo."""
        sc = scenario.strip().lower()
        now_t = time.time()
        if sc == "normal_fusion":
            self.ingest({"kind": "door_tof", "node_id": "tof_main_door", "target_id": "default", "entries_delta": 10, "exits_delta": 7, "reset_totals": True, "confidence": 0.94})
            self.ingest({"kind": "smart_table", "node_id": f"tbl_{target_id}", "target_id": target_id, "load_grams": 420.0, "confidence": 0.92})
            door_res = self.fuse_door_counts(cam_entries=11, cam_exits=8, target_id="default")
            tbl_res = self.fuse_table_occupancy(target_id, cam_occupied=True, cam_prob=0.88)
            return {"scenario": sc, "door_fusion": door_res, "table_fusion": tbl_res}

        if sc == "camera_occluded_sensor_takeover":
            self.ingest({"kind": "smart_table", "node_id": f"tbl_{target_id}", "target_id": target_id, "load_grams": 650.0, "confidence": 0.95})
            # Camera is occluded / uncertain (cam_prob=0.35, low confidence=0.35), live sensor rescues occupancy!
            tbl_res = self.fuse_table_occupancy(target_id, cam_occupied=False, cam_prob=0.35, cam_confidence=0.35)
            return {"scenario": sc, "table_fusion": tbl_res}

        if sc == "sensor_disconnect_failover":
            stale_epoch = now_t - (self.stale_timeout_sec + 12.0)
            self.ingest({"kind": "door_tof", "node_id": "tof_main_door", "target_id": "default", "entries_delta": 99, "exits_delta": 99, "reset_totals": True, "_epoch_override": stale_epoch})
            self.ingest({"kind": "smart_table", "node_id": f"tbl_{target_id}", "target_id": target_id, "load_grams": 900.0, "_epoch_override": stale_epoch})
            door_res = self.fuse_door_counts(cam_entries=11, cam_exits=8, target_id="default")
            tbl_res = self.fuse_table_occupancy(target_id, cam_occupied=False, cam_prob=0.10)
            return {"scenario": sc, "door_fusion": door_res, "table_fusion": tbl_res}

        if sc == "table_conflict_plate_left":
            self.ingest({"kind": "smart_table", "node_id": f"tbl_{target_id}", "target_id": target_id, "load_grams": 280.0, "confidence": 0.90})
            tbl_res = self.fuse_table_occupancy(target_id, cam_occupied=False, cam_prob=0.12, cam_confidence=0.82)
            return {"scenario": sc, "table_fusion": tbl_res}

        raise ValueError(f"Unknown scenario: {scenario}")

    def snapshot(self) -> dict[str, Any]:
        now_t = time.time()
        with self._lock:
            nodes_out: list[dict[str, Any]] = []
            online_cnt = 0
            stale_cnt = 0
            for raw in self.nodes.values():
                up_ep = float(raw.get("_updated_epoch", now_t))
                base_c = float(raw.get("_base_conf", 0.90))
                is_on, conf, health, age_sec = self._freshness(up_ep, base_c, now_t)
                if is_on:
                    online_cnt += 1
                else:
                    stale_cnt += 1
                item = {k: v for k, v in raw.items() if not k.startswith("_")}
                item["online"] = is_on
                item["health_status"] = health
                item["confidence"] = conf
                item["age_sec"] = age_sec
                nodes_out.append(item)
            return {
                "mqtt_configured": False,
                "mqtt_connected": False,
                "broker_endpoint": None,
                "stale_timeout_sec": self.stale_timeout_sec,
                "nodes_online": online_cnt,
                "nodes_stale": stale_cnt,
                "packets_received": self.packets_received,
                "actions_dispatched": self.actions_dispatched,
                "nodes": nodes_out,
                "conflicts": list(self.conflicts),
                "env_power": dict(self.env_power),
                "recent_actions": list(self.recent_actions),
            }
