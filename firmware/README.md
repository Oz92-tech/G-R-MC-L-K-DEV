# ESP32 Donanım Düğümleri (Firmware)

Bu klasör, **Retail Vision AI v2** Rust sunucusunun `MQTT` (`retail_vision/sensors/+`, `retail_vision/actuators/cmd`) ve `HTTP REST` (`POST /api/v1/sensors/ingest`) uçlarına doğrudan bağlanan gerçek mikrodenetleyici (ESP32) kodlarını içerir.

## Düğümler

### 1. Kafe — Akıllı Masa Düğümü (`kafe_akilli_masa_esp32/`)
- **Giriş (Input):** `HX711` yük hücresi (masa üstü fincan/tabak ağırlığı, gram) + Garson çağrı butonu (`GPIO 18`).
- **Çıkış (Output):** Rust backend'in ürettiği `SetTableLed` komutuna göre masa RGB LED'ini yakar (`YEŞİL: Müsait`, `MAVİ: Dolu`, `SARI: Temizlenmeli`, `KIRMIZI: Servis Çağrısı`).

| Bileşen | ESP32 Pin |
| :--- | :--- |
| HX711 DOUT / SCK | `GPIO 4` / `GPIO 5` |
| Garson Çağrı Butonu | `GPIO 18` (`INPUT_PULLUP`) |
| RGB LED (R / G / B) | `GPIO 25` / `26` / `27` |

### 2. Market — Kapı Lazer Sayacı & Kasa Uyarı Panosu (`market_kapi_ve_kasa_esp32/`)
- **Giriş (Input):** `VL53L1X` ToF lazer mesafe sensörü (kapı geçişlerini sayıp Rust backend'de `%45 Kamera + %55 ToF` füzyonuna iletir).
- **Çıkış (Output):** Rust backend'in ürettiği `SetCheckoutSign` komutuna göre kasa yönlendirme LED'lerini ve sesli uyarı (buzzer) çıkışını tetikler.

| Bileşen | ESP32 Pin |
| :--- | :--- |
| VL53L1X SDA / SCL | `GPIO 21` / `GPIO 22` (I²C) |
| Kasa-2 / Kasa-3 LED | `GPIO 16` / `GPIO 17` |
| Buzzer | `GPIO 19` |

## Gerekli Arduino IDE Kütüphaneleri
- `PubSubClient` (MQTT)
- `ArduinoJson` (v6+)
- `HX711` (Kafe düğümü)
- `VL53L1X` (Market düğümü)
