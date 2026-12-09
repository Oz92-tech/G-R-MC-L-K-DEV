# Retail Vision AI (V4 — %100 Apache-2.0 / MIT)

Kafe, restoran ve market CCTV kameraları için **KVKK 6698 uyumlu**, sıfır ek donanım gerektiren gerçek zamanlı video analitiği SaaS platformu.

## Temel Mimari & Özellikler

- **CV Çekirdeği (`cv_engine/`):**
  - **RF-DETR (`nano`/`small`/`medium`, Apache-2.0)** + **ByteTrack (`trackers`, Apache-2.0)** — sıfır AGPL / `ultralytics` bağımlılığı.
  - **KVKK Yüz Bulanıklaştırma (`privacy.py`):** Ham akışta tüm baş/yüz alanları otomatik anonimleştirilir.
  - **Kafe Modu (`cafe_mode.py`):** 3 durumlu masa yaşam döngüsü (`BOŞ` → `DOLU` → `TEMİZLENMELİ`), **Zamanla Soğuyan Canlı Isı Haritası** (`160×90` üstel soğumalı ızgara + histerezis), garson servis bekleme uyarısı ve **Sıradaki Boşalacak Masa (ETA)** tahmini.
  - **Market Modu (`dynamic_queue.py`):** Poligonsuz dinamik kuyruk zinciri (Kasa Çıpalı BFS + Otomatik DBSCAN), perspektif-ölçekli mesafe, kuyruktan vazgeçme, reyon etkileşim vs. geçiş (`engaged/transit`) ayrımı ve **"2. Kasayı Açın!"** darboğaz motoru.
  - **Otomatik Bölge Keşfi & Canlı Kalibrasyon (`auto_zones.py`):** Medyan arka plan + CLAHE + çok-kareli zamansal oylama (`discover_from_frames`), tek tıkla canlı akış hot-reload (`POST /api/v1/live/auto-calibrate`).
  - **Kapı Giriş/Çıkış Sayacı (`line_counter.py`):** Üst-gövde çapalı yönlü 2 nokta kapı çizgisi.
- **Backend API (`backend/`):** FastAPI + SQLite (WAL), canlı MJPEG + tarayıcı ekran yakalama (`live_manager.py`), POS CSV füzyonu, Gün Sonu CSV dışa aktarma, opsiyonel **Telegram Personel Bildirimi** (`notifier.py`).
- **SaaS Arayüzü (`frontend_saas/`):** Next.js 15 + Tailwind CSS — **Canlı Salon Dijital İkiz Haritası (`FloorPlanMap.tsx`)**, **Canlı Market Dijital İkiz Haritası (`MarketFloorMap.tsx`)**, interaktif **Poligon & Kasa Çıpası Editörü**, **Canlı Takip (MJPEG)** ve **Ayarlar** paneli.

---

## Hızlı Kurulum (Ekip Arkadaşları İçin)

### 1. Repoyu Klonla
```bash
git clone https://github.com/Oz92-tech/G-R-MC-L-K-DEV.git
cd G-R-MC-L-K-DEV
```

### 2. Python Backend Ortamını Kur (Python 3.12 Önerilir)
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
# NVIDIA GPU varsa CUDA destekli PyTorch kurun (CPU ile de çalışır):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
*(RF-DETR model ağırlıkları ilk çalıştırmada otomatik indirilir; repo içinde ağırlık/video/DB tutulmaz.)*

### 3. Next.js Frontend'i Kur
```bash
cd frontend_saas
npm install
npm run build
cd ..
```

### 4. Sistemi Başlat
- **Terminal 1 (FastAPI Backend — `http://127.0.0.1:8000`):**
  ```bash
  uvicorn backend.app:app --host 127.0.0.1 --port 8000
  ```
- **Terminal 2 (Next.js SaaS — `http://localhost:3000`):**
  ```bash
  cd frontend_saas
  npm run start
  ```
*(Windows'ta doğrudan `run_saas.bat` ile de başlatabilirsiniz. Test videolarınızı `data/raw/` içine koyabilir veya arayüzden **"Yeni Video Analiz Et"** ile yükleyebilirsiniz.)*

---

## Kalite Kapıları & Testler
Değişiklik push'lamadan önce tüm kontrollerin geçtiğini doğrulayın:
```bash
ruff check cv_engine backend tests/unit
pytest tests/unit/ -v
cd frontend_saas && npm run typecheck && npm run build
```

## Ekip Çalışma Akışı (Git)
```bash
git pull origin main
git checkout -b feat/ozellik-adi
# ... geliştirme & testler ...
git add .
git commit -m "feat: kisa aciklama"
git push -u origin feat/ozellik-adi
```
