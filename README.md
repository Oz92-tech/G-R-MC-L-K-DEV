# Retail Vision AI v2 — Rust + ONNX Runtime + IoT Sensör Füzyonu

İşletmelerin (**Kafe / Restoran** ve **Market / Perakende**) kamera görüntüleri, POS satış verileri ve IoT sensör verilerini tek bir yüksek verimli **Rust** motorunda birleştirerek mekân verimliliğini, masa/reyon doluluğunu ve kasa darboğazlarını analiz eden uçtan uca akıllı işletme platformu.

---

## Öne Çıkan Özellikler

- **Yüksek Performanslı Rust + ONNX Runtime Motoru:** Python çalışma zamanına bağımlı olmadan (`~140–200 MB RAM` ile) `RF-DETR Nano (COCO-91)` derin öğrenme modelini CPU üzerinde doğrudan çalıştırır.
- **Sıfır Çizimli Otomatik Alan Keşfi (Auto-Layout Discovery):**
  - **Kafe Profili:** Sabit sandalye/koltuk/masa kümelerinden oturma alanlarını (`Oturma Alanı N`), tezgah arkasındaki kompakt bölgeden de personel/barista dışlama bölgesini (`Personel / Tezgah`) otomatik keşfeder.
  - **Market Profili:** Müşteri ayak izi yoğunluğundan ana koridor/reyon bölgelerini (`Reyon / Koridor N`) otomatik çıkarır; poligonsuz dinamik kuyruk (DBSCAN / BFS) takibi yapar.
- **KVKK 6698 Uyumlu Anlık Yüz Anonimleştirme:** Tüm tespit edilen kişilerin (müşteri + personel) baş bölgesi işleme sırasında maskelenir; video oynatılırken de `60 FPS` senkronlu canlı KVKK Blur katmanı uygulanır.
- **3 Katmanlı Senkronize Görsel Analiz Sahnesi:** Oynayan video üzerinde piksel hizalı **Canlı Isı Haritası (Canvas2D)**, **Bölge & Kişi (Dijital İkiz)** ve **KVKK Blur** katmanları timeline ile paralel çalışır.
- **Bilgisayar Kamerası (Webcam) & RTSP Canlı Modu:** Tarayıcı izniyle bilgisayar kamerasından `4 FPS` veya `8 FPS` canlı kare alıp anlık analiz ve canlı büyüyen timeline sunar.
- **IoT Sensör Füzyonu & Donanım Kontrol Merkezi (HIL Simülatörü):**
  - Giriş kanalları (`MQTT: retail_vision/sensors/+` ve `POST /api/v1/sensors/ingest`): Kapı Lazer Kişi Sayacı (ToF) + Kafe Akıllı Masa Ağırlık/Çağrı.
  - Çıkış aktüatörleri (`MQTT: retail_vision/actuators/cmd`): `SetTableLed` ve `SetCheckoutSign`.
  - Fiziksel donanım olmadan sunum yapılabilmesi için gerçek backend uçlarına bağlı oynatılabilir mock zaman çizelgesi simülatörü içerir.
- **POS Satış Füzyonu & Ürün Yerleşim Danışmanı:** Gerçek kasa `.csv` dosyalarını (veya hazır Kafe/Market örnek CSV'lerini) SQLite'a işler; kamera yoğunluk bölgeleriyle birleştirerek ürün yerleşimi, raf stratejisi ve vardiya önerileri üretir.

---

## Sistem Gereksinimleri

| Bileşen | Minimum Sürüm | Açıklama |
| :--- | :--- | :--- |
| **Rust & Cargo** | `1.80+` | Workspace derlemesi (`vision-core`, `analytics-domain`, `sensor-hub`, `server-api`) |
| **C++ Derleme Araçları** | Windows: Visual Studio Build Tools (MSVC)<br>Linux/macOS: `build-essential` / Xcode CLT | `ort` (ONNX Runtime) ve `rusqlite` native bağlamaları için |
| **Node.js & npm** | `20+` | `web/` (Vite + Preact) arayüz derlemesi için |
| **FFmpeg** | `5.0+` (`PATH` veya `FFMPEG_BIN`) | Video çözme, keyframe-seek ve RTSP akışı için |
| **Python *(Opsiyonel)*** | `3.10+` | Yalnızca `models/rfdetr_nano.onnx` dosyasını sıfırdan dışa aktarmak için (`tools/export_onnx.py`) |

---

## Proje Dizin Yapısı

```text
.
├── Cargo.toml                 # Rust Cargo Workspace tanımı
├── crates/
│   ├── vision-core/           # RF-DETR ONNX çıkarımı, ByteTracker, FFmpeg I/O, KVKK Blur, Heatmap
│   ├── analytics-domain/      # Auto-Layout Discovery, Kafe/Market profilleri, Kapı Füzyonu, POS
│   ├── sensor-hub/            # MQTT + HTTP sensör girişi & aktüatör çıkış dağıtıcısı
│   └── server-api/            # Axum REST, WebSocket, MJPEG, 4 GB akışlı yükleme, SQLite
├── web/                       # Vite + Preact + TypeScript (~31 KB gzip) Daylight SaaS arayüzü
├── data/
│   ├── sample_pos_kafe.csv    # Hazır Kafe POS örnek veri seti
│   └── sample_pos_market.csv  # Hazır Market POS örnek veri seti
├── models/                    # .onnx derin öğrenme ağırlıkları (rfdetr_nano.onnx)
├── tools/
│   └── export_onnx.py         # RF-DETR Nano -> ONNX dışa aktarım betiği
├── videos/                    # Test & sunum için örnek Kafe / Market videoları
└── run_v2.bat                 # Windows tek tıkla başlatma betiği
```

---

## Kurulum ve Çalıştırma

### 1. ONNX Modelini Hazırlama (`models/rfdetr_nano.onnx`)
Eğer `models/rfdetr_nano.onnx` mevcut değilse tek seferlik dışa aktarın (model yoksa motor otomatik olarak yedek adaptif CV dedektörüne düşer):

```bash
pip install rfdetr onnx onnxscript
python -c "from rfdetr import RFDETRNano; RFDETRNano().export(output_dir='models', output_name='rfdetr_nano.onnx', opset_version=17)"
```

### 2. Web Arayüzünü Derleme (`web/`)
```bash
cd web
npm install
npm run build
cd ..
```

### 3. Rust Sunucusunu Derleme ve Başlatma
```bash
cargo build --release -p server-api
./target/release/retail-vision-v2
```
*(Geliştirme modu için `cargo run -p server-api` veya Windows'ta `run_v2.bat` kullanılabilir.)*

Sunucu varsayılan olarak **`http://127.0.0.1:8080`** adresinde açılır.

### 4. Birim Testlerini Çalıştırma
```bash
cargo test
```

---

## Ortam Değişkenleri (Opsiyonel)

| Değişken | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `PORT` | `8080` | HTTP / WebSocket sunucu portu |
| `FFMPEG_BIN` | `PATH` otomatik | Özel `ffmpeg` ikili dosya yolu |
| `MQTT_BROKER_HOST` | *(kapalı)* | Gerçek ESP32/Mosquitto broker IP/host adresi |
| `MQTT_BROKER_PORT` | `1883` | MQTT broker portu |

---

## Temel API Uçları

- `GET  /api/v1/health` — Motor, RAM ve ONNX model durumu
- `POST /api/v1/analyze` — 4 GB'a kadar akışlı video yükleme ve tam süreli analiz
- `POST /api/v1/live/start` / `/stop` / `/push-frame` — Webcam (`4/8 FPS`) ve RTSP canlı akış kontrolü
- `GET  /api/v1/live/stream/{id}` — KVKK bulanıklaştırılmış canlı MJPEG akışı
- `POST /api/v1/sensors/ingest` — Sensör telemetri girişi (`door_tof`, `smart_table`, `environment_power`)
- `POST /api/v1/pos/upload` & `GET /api/v1/pos/summary` — POS CSV yükleme ve verimlilik analizi
- `GET  /ws/telemetry` — Gerçek zamanlı WebSocket telemetri akışı
