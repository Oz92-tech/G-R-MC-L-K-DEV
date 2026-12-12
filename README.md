# Retail Vision AI v3 — Akıllı İşletme Görüntü İşleme & Sensör Füzyon Platformu

**Retail Vision AI v3**, kafe ve market işletmelerinde kamera görüntülerinden müşteri yoğunluğu, masa doluluk/temizlik döngüsü, dinamik kasa kuyruğu, kapı giriş/çıkış sayımı, KVKK (6698) uyumlu cihaz üzeri yüz anonimleştirme, IoT sensör füzyonu (ESP32) ve POS CSV satış analitiğini tek portta birleştiren hafif ve modüler bir sistemdir.

---

## Mimari Özeti
- **Görüntü İşleme Motoru (`cv_engine/`):** Python + PyTorch **RF-DETR Nano**, **HeadTrack ByteTrack**, `human_filter`, `cafe_mode`, `dynamic_queue`, `line_counter`, `auto_zones` ve kare-bazlı **OpenCV GaussianBlur KVKK** + Supervision ısı haritası + Clean HUD (`annotated_*.mp4` H.264).
- **Tek Port Backend (`backend/`):** FastAPI + SQLite (`http://127.0.0.1:8080`) — 1 MB parçalı streaming video yükleme, kare bazlı gerçek ilerleme çubuğu/ETA, iz bırakmayan iptal, WebSocket telemetri, canlı webcam akışı, sensör hub ve POS CSV analizi.
- **Hafif Arayüz (`web/`):** Vite + Preact + TypeScript (~33 KB gzip, Catalox Daylight SaaS tasarımı; ağır Next.js sunucusu gerektirmez).
- **Donanım Firmware (`firmware/`):** Kafe Akıllı Masa (HX711 + Çağrı Butonu + RGB LED) ve Market Kapı/Kasa (VL53L1X ToF + Kasa Tabelası) için ESP32 Arduino C++ kodları.
- **Örnek POS Verileri (`pos_csvs/`):** Kafe ve market senaryoları için hazır POS CSV dosyaları.

---

## Gereksinimler
- **Python 3.11 – 3.13**
- **Node.js 20+** (yalnızca frontend build için)
- **8 GB+ RAM** (CPU üzerinde çalışabilir; CUDA GPU varsa otomatik hızlanır)

---

## Kurulum ve Çalıştırma

### 1. Python Sanal Ortamı ve Bağımlılıklar
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Frontend Derleme (`web/`)
```bash
cd web
npm install
npm run build
cd ..
```

### 3. Sunucuyu Başlatma (Tek Port: `8080`)
```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8080
```
Tarayıcıdan **http://127.0.0.1:8080** adresini açın.

*(Windows'ta `run_v3.bat` dosyasını da kullanabilirsiniz.)*

---

## Notlar
- Büyük `.mp4` test videoları, SQLite veritabanı (`*.db`), işlenmiş medya çıktıları (`data/processed/*`) ve model ağırlık dosyaları (`*.pth`, `*.onnx`) GitHub 100 MB dosya limiti nedeniyle `.gitignore` ile hariç tutulmuştur. RF-DETR Nano ağırlıkları ilk analiz çalıştırıldığında otomatik indirilir.
- KVKK 6698 gereği tüm işlenen videolarda yüz/baş bölgeleri cihaz üzerinde anlık bulanıklaştırılır.
