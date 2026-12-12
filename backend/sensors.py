"""IoT / Hardware-in-the-Loop Sensor Hub state for Retail Vision AI v3."""

from __future__ import annotations

from datetime import UTC, datetime
from threading import Lock
from typing import Any


class SensorHub:
    def __init__(self) -> None:
        self._lock = Lock()
        self.packets_received = 0
        self.actions_dispatched = 0
        self.observed_fps = 0.0
        self.nodes: dict[str, dict[str, Any]] = {}
        self.recent_actions: list[dict[str, Any]] = []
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

    def update_observed_fps(self, fps: float) -> None:
        with self._lock:
            self.observed_fps = max(0.0, float(fps))
            pw = max(0.1, float(self.env_power["power_watts"]))
            self.env_power["fps_per_watt"] = round(self.observed_fps / pw, 2)

    def ingest(self, pkt: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self.packets_received += 1
            kind = str(pkt.get("kind") or pkt.get("node_kind") or "generic")
            node_id = str(pkt.get("node_id") or f"node_{self.packets_received}")
            target_id = str(pkt.get("table_id") or pkt.get("door_id") or pkt.get("target_id") or "default")

            if kind == "smart_table":
                grams = float(pkt.get("load_grams", 0.0))
                call = bool(pkt.get("waiter_call", False))
                led = "amber" if call else ("blue" if grams >= 80.0 else "green")
                self.nodes[node_id] = {
                    "node_id": node_id,
                    "node_kind": "smart_table",
                    "target_id": target_id,
                    "online": True,
                    "summary": f"{grams:.0f} g yuk" + (" · Garson Cagrisi" if call else ""),
                    "led_color": led,
                    "updated_at": now,
                }
                if call or grams >= 80.0:
                    self.actions_dispatched += 1
                    self.recent_actions.insert(
                        0,
                        {
                            "action": "set_table_led",
                            "table_id": target_id,
                            "color": led,
                            "timestamp": now,
                        },
                    )
            elif kind == "door_tof":
                ent = int(pkt.get("entries_delta", 0))
                ex = int(pkt.get("exits_delta", 0))
                self.nodes[node_id] = {
                    "node_id": node_id,
                    "node_kind": "door_tof",
                    "target_id": target_id,
                    "online": True,
                    "summary": f"+{ent} giris / +{ex} cikis (VL53L1X)",
                    "led_color": "blue",
                    "updated_at": now,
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
                    "summary": f"{co2:.0f} ppm · {watts:.2f} W",
                    "led_color": "green",
                    "updated_at": now,
                }
            else:
                self.nodes[node_id] = {
                    "node_id": node_id,
                    "node_kind": kind,
                    "target_id": target_id,
                    "online": True,
                    "summary": str(pkt.get("summary") or "Aktif"),
                    "led_color": pkt.get("led_color"),
                    "updated_at": now,
                }

            self.recent_actions = self.recent_actions[:20]
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mqtt_configured": False,
                "mqtt_connected": False,
                "broker_endpoint": None,
                "packets_received": self.packets_received,
                "actions_dispatched": self.actions_dispatched,
                "nodes": list(self.nodes.values()),
                "env_power": dict(self.env_power),
                "recent_actions": list(self.recent_actions),
            }
