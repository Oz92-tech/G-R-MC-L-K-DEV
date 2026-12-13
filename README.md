# Retail Vision AI v3.6 — KVKK Uyumlu Akıllı İşletme Görüntü İşleme, 3B Derinlik ve Öz-Öğrenen Analitik Platformu

[![Lisans: Apache-2.0 / MIT / BSD-3](https://img.shields.io/badge/Modeller-Apache--2.0%20%7C%20MIT%20%7C%20BSD--3-0d9488.svg)](#5-kullanılan-açık-kaynak-modeller-lisanslar-ve-donanım-bütçesi)
[![KVKK 6698 Uyumlu](https://img.shields.io/badge/Gizlilik-KVKK%206698%20Cihaz%20%C3%9Czeri%20Anonimle%C5%9Ftirme-1e3a5f.svg)](#7-yaygın-etki-kvkk-6698-uyumluluğu-ve-ticarileşme-potansiyeli)
[![Kalite Kapısı](https://img.shields.io/badge/Otomatik%20QA-100%25%20PASS%20(V3.6)-16a34a.svg)](#6-gerçek-cctv-videolarında-deneysel-bulgular-ve-öncesi--sonrası-doğrulama)

> **TÜBİTAK 1002 Raporlama Notu:** Bu `README.md` dokümanı, projenin **Özgün Değer**, **Amaç ve Kapsam**, **Yöntem (Matematiksel Modeller & Sistem Mimarisi)**, **Deneysel Bulgular (Öncesi–Sonrası Ölçümler & Görsel Kanıtlar)**, **Yaygın Etki** ve **Akademik Kaynakça** bölümlerini doğrudan **TÜBİTAK 1002 — Hızlı Destek Programı** rapor formatına aktarılabilecek açıklıkta ve doğrulanmış gerçek ölçümlerle sunmak üzere hazırlanmıştır.

---

## 1. Proje Özeti ve Özgün Değer

**Retail Vision AI v3.6**, kafe ve perakende (market) işletmelerindeki standart tek açılı (monoküler) güvenlik kameralarından (CCTV / MP4 / RTSP / tek kare fotoğraf);

- **Gerçek zamanlı müşteri yoğunluğu ve benzersiz ziyaretçi sayımı**,
- **Yan yana / arka arkaya dizili masalarda sıfır taşmalı 3B masa doluluk, oturma süresi ve temizlik/servis takibi**,
- **Uzun/kısa boylu (çocuk/yetişkin) ve kısmen örtülmüş müşterileri koparmadan algılayan dinamik kasa kuyruğu analizi**,
- **3-çapalı çift yönlü kapı giriş–çıkış sayımı**,
- **1 saat ve üzeri uzun kayıtları kesintisiz ölçen gerçek zaman damgalı uzun video motoru**,
- **KVKK 6698 uyumlu cihaz üzeri anlık yüz anonimleştirme (GaussianBlur)**,
- **3 seviyeli yerel kendi kendine öğrenme (*Self-Learning*)** ve
- **İsteğe bağlı donanım bağlanırsa devreye giren teorik/opsiyonel 3 katmanlı Bayesyen IoT sensör füzyonu hazırlığını**

tek bir hafif yerel web sunucusunda (`http://127.0.0.1:8080`, bulut bağımlılığı olmadan) birleştiren uçtan uca bir yapay zeka sistemidir.

### Temel Özgün Katkılar (Literatürdeki Standart Sistemlerden Farkları)
1. **Eğik Kamera Masa Taşması Çözümü (Üst-Gövde / Dirsek-Bilek Çapası + 3B Derinlik Kapısı):** Standart 2B kutu/ayak eşleştirmesi eğik kafe kameralarında arka masada oturan kişinin sarkan diz/ayaklarını ön sıradaki boş masaya yazar. Bu projede **RTMPose-m**'in dirsek/bilek/üst-gövde eklemleri ile **Depth Anything V2 Small** monoküler 3B derinlik haritası birleştirilerek ön/arka masa karışması sıfırlanmıştır.
2. **Boy-Bağımsız ve Perspektif Uyarlamalı Kuyruk Zinciri:** Kuyruk mesafesi bireysel kişi boyuna (`bh`) bölünmek yerine derinliğe bağlı beklenen yetişkin boyu $H_{\text{exp}}(y)$ ile normalize edilir; **Weighted Boxes Fusion (WBF) Bölgesel SAHI**, 3B derinlik bariyeri ve kasa akış yönü vektörü ile yetişkinlerin arasındaki kısa çocuklar/müşteriler kuyruktan düşmeden takip edilir.
3. **Sıfır Ek VRAM ile 3 Seviyeli KVKK-Uyumlu Öz-Öğrenme:** Kamera açısına özgü statik sahte tespit hafızası, saatlik normal yoğunluk/anomali öğrenimi, KVKK yüzü bulanık zor örnek (*Hard-Example*) veri seti toplayıcısı ve otomatik dolaşan personel/garson ayrımı yerel SQLite + RTX 5060 üzerinde çalışır.
4. **Tamamı Ticari Kullanıma Uygun Açık Lisanslı (AGPL'siz) Yığın:** AGPL-3.0 kısıtlı `ultralytics`/YOLO yerine tamamı **Apache-2.0 / MIT / BSD-3** lisanslı modern Transformer ve ONNX modelleri (**RF-DETR-Medium**, **RTMPose-m**, **Depth Anything V2 Small**, **OSNet-x0.25**, **SAM 2.1 Tiny**) kullanılmıştır; toplam zirve GPU bellek tüketimi yalnızca **`524.9 MB`**'tır.

---

## 2. Amaç, Kapsam ve Çözülen 9 Temel Mühendislik Problemi

| # | Tespit Edilen Gerçek Dünya Problemi | Kök Neden | Uygulanan Çözüm (V3.1 → V3.6) |
| :-: | :--- | :--- | :--- |
| **1** | **Düşük CPU Hızı (`5.8 FPS`)** | GPU mevcutken CPU-only PyTorch ve sabit Nano model kullanımı | `torch 2.11+cu128` CUDA FP16 + `onnxruntime-gpu 1.23.2` (`CUDAExecutionProvider`) + **RF-DETR-Medium** (`28.1 FPS` saf çıkarım) |
| **2** | **Kapı Giriş–Çıkış Sayacının Çalışmaması** | Canlı oturumun SQLite kapı/bölge verisini okumaması ve tek çapada geçiş kaçırması | **3-çapalı (`upper+head+foot`)** geçiş algılama, `%20` uç uzatma, `2.5 px` ölü bant, canlı hot-reload ve tek tık `⇄ Giriş Yönü` çevirme |
| **3** | **Poligonların Silinmeden Düzenlenememesi** | Arayüzde yalnızca silip baştan çizme bulunması | İnteraktif poligon editörü: köşe sürükleme, `+` ara nokta ekleme, çift/sağ tıkla silme, komple taşıma ve silmeden ad/tip değiştirme |
| **4** | **Yan Yana / Arka Arkaya Masalarda Karışma** | Duvar koltuğunun sahte masa üretmesi + eğik kamerada arka masa bacaklarının ön masaya düşmesi (`Masa 3 → Masa 4`) | `couch` sınıfının oturma destekçisine ayrılması + **RTMPose Dirsek/Bilek + Üst-Gövde Çapası** + **Depth V2** 3B kapısı (`|ΔZ| ≤ 0.16`) + **SAM 2.1** genişlik kilidi (`>= %85`) |
| **5** | **Market Kuyruğunda Uzun/Kısa Boy Kaybı** | Kuyruk mesafesinin bireysel boya bölünmesi ve son karede uzak müşteriye sıçrama | Perspektif ölçek $H_{\text{exp}}(y)$ + **WBF Bölgesel SAHI** + 3B derinlik bariyeri (`|ΔZ| > 0.19`) + yönlü koridor/U-dönüş budaması + **Akış Yönü Vektörü** |
| **6** | **Örtülmede Yüksek ID Parçalanması (`30–51` ID)** | Kare-0 geçici ID çakışması ve raf/garson arkasında takip kopması | **OSNet-x0.25 (512-D, ONNX GPU)** + CIE-Lab/HSV + 3B derinlik kapılı `ReIDTrackStabilizer` (`-%70.6` ID şişmesi azalması) |
| **7** | **1 Saatlik Videonun `42 sn` Algılanması** | `long_video_samples` gizli `320` kare kesme tavanı ve `1000` noktalı zaman çizgisi silinmesi | 320 kare sınırı kaldırıldı; **`Hızlı (0.5) / Tam Süre (1.0) / Dengeli (1.5 FPS)`** seçimi, `cap.grab()` hızlı atlama, gerçek saat damgası, dakikalık özetleme ve timelapse MP4 |
| **8** | **Sistemin Öğrenmemesi ve Geçmiş Kaybı** | Her analizin sıfırdan başlaması, `camera_runs` tek satır ezmesi ve RTSP kopma korumasının olmaması | **3 Seviyeli Öz-Öğrenme** (`camera_memory`, KVKK zor örnek toplayıcı, otomatik garson ayrımı), `analysis_history`, `alerts_history` ve **RTSP Auto-Reconnect Watchdog** |
| **9** | **Sensör Entegrasyonu (Opsiyonel / Teorik)** | Fiziksel IoT sensör bağlandığında kamerayla tutarlı birleştirme ve arıza koruması ihtiyacı | **Varsayılan `%100 Kamera`**; fiziksel `VL53L1X ToF` veya akıllı masa sensörü bağlanırsa devreye giren 3 katmanlı Bayesyen füzyon + `15 sn` Heartbeat / otomatik kamera yedeği hazırlığı |

---

## 3. Sistem Mimarisi ve Klasör Yapısı

```mermaid
flowchart LR
    IN["CCTV / MP4 / RTSP / JPG"] --> DET["RF-DETR-Medium (CUDA FP16)\n+ WBF Bolgesel SAHI"]
    IN --> DEP["Depth Anything V2 Small\n(CUDA FP16, 3B Derinlik)"]
    DET --> TRK["HeadTrack ByteTrack +\nOSNet-x0.25 GPU ReID"]
    TRK --> POSE["RTMPose-m (ONNX GPU)\n17 Eklem: Dirsek/Bilek/Kalca/Ayak"]
    POSE --> CAFE["Kafe 3B Masa Motoru\n(Ust-Govde Capasi + SAM 2.1)"]
    DEP --> CAFE
    POSE --> QUEUE["Yonlu & 3B Market Kuyrugu\n(H_exp + Akis Vektoru + Homografi)"]
    DEP --> QUEUE
    TRK --> DOOR["3-Capali Kapi Sayaci\n+ Statik Hayalet Bastirici"]
    POSE --> SL["3 Seviyeli KVKK Oz-Ogrenme\n(Kamera Hafizasi + Zor Ornek + Garson)"]
    IOT["Opsiyonel / Teorik IoT SensorHub\n(Baglanirsa: ToF + Akilli Masa + 15sn Failover)"] -.->|"Varsayilan: %100 Kamera"| API
    CAFE --> API["FastAPI + SQLite + WebSocket (:8080)\n(History + Alerts + RTSP Watchdog)"]
    QUEUE --> API
    DOOR --> API
    SL --> API
    API --> UI["Catalox Preact UI\n(Poligon/Kapi/Homografi + Uzun Video Modu)"]
```

### Proje Dizin Yapısı
```text
G-R-MC-L-K-DEV/
├── backend/
│   ├── app.py                # FastAPI ana sunucu, WebSocket, RTSP Watchdog, REST API uçları
│   ├── pipeline.py           # Uzun video motoru (1 saat+), tek kare analiz, H.264/KVKK işleme
│   ├── db.py                 # SQLite şeması (camera_runs, layouts, camera_memory, analysis_history, alerts_history, POS)
│   ├── sensors.py            # Opsiyonel/teorik 3 katmanlı Bayesyen IoT SensorHub (varsayılan pasif)
│   └── pos.py                # POS CSV satış verisi birleştirme
├── cv_engine/
│   ├── detector.py           # RF-DETR-Medium/Small/Nano (CUDA FP16) + Weighted Boxes Fusion (WBF) Bölgesel SAHI
│   ├── pose_estimator.py     # RTMPose-m (ONNX GPU birincil) + KeypointRCNN yedek, 17 eklem + duruş + dirsek/bilek
│   ├── depth_estimator.py    # Depth Anything V2 Small (CUDA FP16) monoküler 3B derinlik haritası
│   ├── reid_tracker.py       # OSNet-x0.25 (512-D ONNX GPU) + CIE-Lab/HSV + 3B derinlik kapılı ID sabitleyici
│   ├── sam2_zones.py         # Tek seferlik SAM 2.1 Tiny masa poligon kontur iyileştirici (canlıda 0 MB VRAM)
│   ├── auto_zones.py         # Medyan arka plan + zamansal oylamalı masa/koltuk/kasa otomatik keşfi
│   ├── cafe_mode.py          # 3B derinlik + üst-gövde/dirsek çapalı masa yaşam döngüsü (BOŞ/DOLU/SERVİS/TEMİZLE)
│   ├── dynamic_queue.py      # Boy-bağımsız H_exp(y), yönlü koridor, akış yönü vektörü, 4-nokta/oto homografi
│   ├── line_counter.py       # 3-çapalı (upper+head+foot) çift yönlü kapı giriş–çıkış sayacı
│   ├── self_learning.py      # 3 seviyeli KVKK-uyumlu kendi kendine öğrenme (hafıza, zor örnek, oto personel)
│   ├── pipeline_core.py      # Ana kare işleme boru hattı + Statik Hayalet/Yansıma Bastırıcı + Clean HUD
│   ├── onnx_runtime_utils.py # Windows/Linux PyTorch CUDA12 ↔ ONNX Runtime GPU DLL köprüsü
│   ├── human_filter.py       # Geometrik insan filtresi ve otomatik GPU/CPU seçimi
│   └── privacy.py            # KVKK 6698 cihaz üzeri anlık GaussianBlur yüz/baş anonimleştirme
├── scripts/
│   └── finetune_rfdetr.py    # Toplanan KVKK-bulanık zor örneklerle yerel RTX 5060 RF-DETR ince ayar aracı
├── web/                      # Catalox Preact + Vite + TypeScript (~37 KB gzip) hafif arayüz
├── firmware/                 # Opsiyonel ESP32 Arduino C++ sensör donanım kodları (HX711, VL53L1X ToF)
├── pos_csvs/                 # Örnek kafe ve market POS CSV dosyaları
└── docs/images/              # Doğrulanmış Öncesi–Sonrası görsel kanıtlar
```

---

## 4. Yöntem ve Algoritmik Katkılar

### 4.1 Kafe 3B Masa Etkileşim Modeli (`cv_engine/cafe_mode.py`)
Eğik açılı CCTV kameralarında oturan bir müşterinin bacakları perspektifte ön sıradaki boş masanın içine düşer. Sistem, oturan (`posture == "seated"`) müşterilerde ayak puanını sıfırlar, kutu örtüşmesini üst `%68` gövdeyle sınırlar ve **dirsek/bilek + üst gövde** etkileşim noktası $\mathbf{p}_{\text{el/gövde}}$ ile **Depth Anything V2** derinlik tutarlılığını birleştirir:

$$S(i, m) = 1.15\,\mathbb{I}(\mathbf{p}_{\text{el/gövde}} \in P_m) + 0.45\,\mathbb{I}(\mathbf{p}_{\text{gövde}} \in P_m) + 0.25\,\mathbb{I}(\mathbf{p}_{\text{kalça}} \in P_m) + 0.85\,d_{\text{iç}} + 0.55\,\text{IoU}_{0.68} - 1.65\,|Z_i - Z_m| + 0.30\,\mathbb{I}_{\text{kilit}}$$

Ön ve arka masa arasında $|Z_i - Z_m| > 0.16$ derinlik sıçraması varsa eşleşme doğrudan reddedilir; ayakta yürüyen yayalar (`posture == "standing"` ve $v_{\text{EMA}} > 0.055$) elenir.

### 4.2 Boy-Bağımsız Perspektif Kuyruk Modeli ve Yönlü Koridor (`cv_engine/dynamic_queue.py`)
Görüntü 3 dikey derinlik bandına bölünerek satır bazlı beklenen yetişkin boyu $H_{\text{exp}}(y)$ hesaplanır. Böylece `185 cm` bir yetişkinin arkasındaki `120 cm` bir çocuk kendi küçük kutu boyu yerine bulunduğu derinliğin ölçeğiyle değerlendirilir:

$$H_{\text{exp}}(y) = \text{clip}\!\left(h_0 + s\,(y_{\text{norm}} - y_0),\; 28,\; 0.72\,H_{\text{img}}\right), \qquad \text{scale}_h = \max\!\left(bh,\; 0.85\,H_{\text{exp}}(y)\right)$$

$$d_{\text{norm}}(a, b) = \frac{\min\!\Big(\|\mathbf{g}_a - \mathbf{g}_b\|_2,\; \sqrt{(h_{x,a}-h_{x,b})^2 + (0.55\,(h_{y,a}-h_{y,b}))^2}\Big)}{\tfrac{1}{2}(\text{scale}_{h,a} + \text{scale}_{h,b})}$$

Ek olarak iki kişi arasında 3B derinlik bariyeri ($|Z_a - Z_b| > 0.19 \Rightarrow \infty$), U-dönüş budaması ($\cos\theta < -0.42$) ve kasadan uzaklaşan yayaları eleyen **Kuyruk Akış Yönü Vektörü** ($\cos\phi < -0.35$) uygulanır.

### 4.3 Uzun Video Motoru (1 Saat+ Kesintisiz Ölçüm, `backend/pipeline.py`)
Eski sistemdeki `320` kare kesme sınırı (`1 saat → 42.7 sn` hatası) ve `1000` nokta zaman çizgisi silinmesi tamamen kaldırılmıştır:
- Kısa videolar (`≤ 2 dk`): Tam hassasiyet (`stride = 2`), `2 Hz` senkron zaman çizgisi.
- Uzun kayıtlar (`> 2 dk`, örn. `1 saat = 3600 sn`): Kullanıcı seçimine göre **`Hızlı (0.5 FPS)`**, **`Tam Süre (1.0 FPS — Varsayılan)`** veya **`Dengeli (1.5 FPS)`** modunda `cap.grab()` hızlı atlama + gerçek video saat damgası (`cur_src / src_fps`) ile **`00:00 → 60:00`** kesintisiz taranır; zaman çizgisi **1 dakikalık paketler** (`60` nokta/saat) halinde özetlenir ve disk şişmesini önlemek için hafif bir **timelapse MP4** üretilir.

### 4.4 3 Seviyeli KVKK-Uyumlu Kendi Kendine Öğrenme (`cv_engine/self_learning.py`)
1. **Seviye 1 — Kalıcı Kamera Hafızası (*Online Self-Calibration*):** Statik yansıma/manken noktalarını (`motion_std < 1.4 px`) ve saatlik normal yoğunluk/kuyruk EMA profillerini SQLite `camera_memory` tablosunda kalıcı öğrenir; normalin `%45+` üstüne çıkıldığında **Anomali Uyarısı** üretir.
2. **Seviye 2 — Aktif Öğrenme (*Active Learning*) Zor Örnek Toplayıcı:** Dedektörün tereddüt ettiği (`0.22–0.42`) ancak `RTMPose` ile doğrulanan kareleri **KVKK yüzü bulanık** olarak `data/self_learning/` altına YOLO formatında biriktirir; `scripts/finetune_rfdetr.py` ile yerel RTX 5060 üzerinde mağazaya özel ince ayar (*fine-tuning*) yapılabilir.
3. **Seviye 3 — Otomatik Personel / Garson Ayrımı:** Oturmadan `>= 3` farklı masayı düzenli gezen ayakta kişileri `OSNet` kimlik sürekliliğiyle otomatik personel olarak işaretler.

### 4.5 Opsiyonel / Teorik Sensör Füzyonu Hazırlığı (*Sensör Bağlanırsa*, `backend/sensors.py`)
Sistem varsayılan olarak **%100 kamera görüntüsü** ile çalışır. İleride fiziksel donanım (ESP32 + `VL53L1X` kapı ToF lazeri veya `HX711` akıllı masa yük sensörü) `/api/v1/sensors/ingest` ucundan bağlanırsa, **3 katmanlı Bayesyen Log-Odds Füzyonu** devreye girer:
- Her sensörün güven ağırlığı son kalp atışından (*heartbeat*) geçen süreye göre üstel sönümlenir ($w_s(\Delta t) = c_s e^{-\Delta t / 9.75}$).
- `15 saniye` boyunca yeni paket gelmezse $w_s = 0$ atanır ve sistem kesintisiz biçimde **%100 kamera yedeğine (*failover*)** döner.

---

## 5. Kullanılan Açık Kaynak Modeller, Lisanslar ve Donanım Bütçesi

Test donanımı: **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, CUDA 12.8 / 13.4)**, Python 3.12, Windows 11.

| Katman | Model / Bileşen | Lisans | Çalışma Birimi | Ölçülen Hız / Maliyet |
| :--- | :--- | :---: | :---: | :--- |
| Ana Nesne Dedektörü | **RF-DETR-Medium** + WBF Bölgesel SAHI | Apache-2.0 | CUDA FP16 | `35.6 ms/kare` (`28.1 FPS` saf) |
| 17-Eklem Poz / İskelet | **RTMPose-m** (SimCC ONNX, `rtmlib`) | Apache-2.0 | ONNX CUDA EP | `47.1 ms / 4 kişi` (2 karede 1) |
| 3B Monoküler Derinlik | **Depth Anything V2 Small** | Apache-2.0 | CUDA FP16 | `42.8 ms` (4 karede 1 ≈ `11 ms`) |
| Derin Kimlik (ReID) | **OSNet-x0.25** (512-D, MSMT17 ONNX) | MIT | ONNX CUDA EP | `25.0 ms / 16 kişi` (amortize `~6 ms`) |
| Tek Seferlik Masa Konturu | **SAM 2.1 Hiera Tiny** | Apache-2.0 | CUDA (kurulumda) | Canlı akışta **`0 MB` VRAM / `0 ms`** |
| V3.5–V3.6 Hafif Algoritmalar | Üst-Gövde Çapa + Akış Vektörü + Hayalet Filtresi + Öz-Öğrenme | Proje İçi | CPU | Toplam **`< 2 ms/kare`**, **`0 MB` VRAM** |
| **Toplam Zirve GPU Belleği** | **Tüm yığın aynı anda aktifken** | — | RTX 5060 8 GB | **`524.9 MB`** (kartın `%6.4`'ü) |

---

## 6. Gerçek CCTV Videolarında Deneysel Bulgular ve Öncesi–Sonrası Doğrulama

### 6.1 Sürümler Arası Nicel Gelişim Tablosu (V2 → V3.6)

| Test Videosu & Metrik | Başlangıç (`V2 Nano CPU`) | V3.2 (`Small + KeypointRCNN`) | V3.3 (`RTMPose CPU + Depth V2`) | V3.4 (`Medium + OSNet GPU`) | **V3.6 FİNAL (Tam Paket)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Saf Dedektör Hızı (`960×540`)** | `5.8 FPS` (`172.6 ms`) | `28.9 FPS` (`34.6 ms`) | `28.9 FPS` | `28.1 FPS` (`35.6 ms`) | **`28.1 FPS` (Medium FP16)** |
| **Kafe:** Otomatik Masa Sayısı | `5` *(sahte koltuk)* | `5` *(sahte koltuk)* | `4` | `4` | **`4`** *(sıfır sahte masa)* |
| **Kafe:** İlk Kare (`00:00`) Kişi / Dolu Masa | `0 / 0` | `8 / 2` | `8 / 2` | `9 / 2` *(M3→M4 kayma)* | **`9 / 2` (`M2 & M3` DOLU, `M4` BOŞ)** |
| **Kafe:** `Masa 3` Kesintisiz Doluluk | Karışık | Karışık | `%100.0` | `%76.7` | **`%100.0`** |
| **Kafe:** Boş `Masa 1` / `Masa 4` Yanlış Alarm | Yüksek | Geçici alarm | `M1:%0 / M4:%66.7` | `M1:%0 / M4:%100` | **`M1: %0.0 / M4: %40.0` (gerçek)** |
| **Kafe:** Benzersiz ID / Video Süresi (60 kare) | — | `30` ID / `11.54 sn` | `14` ID / `11.79 sn` | `15` ID / `19.69 sn` | **`15` ID (`-%50`) / `9.28 sn` (`6.47 FPS`!)** |
| **Market:** Sıcak Tek Kare Süresi | `~1500 ms` | `501 ms` | `377 ms` | `295–331 ms` | **`269–331 ms`** |
| **Market:** Benzersiz ID (320 Kare) | — | `51` | `19` | `15` | **`15` (`-%70.6` ID parçalanması azalması!)** |
| **Market:** Zirve Kuyruk / Son Kare Koridor | `4` / Kopuk | `5` / Hatalı sıçrama | `5` / `%100` Kilitli | `5` / `%100` Kilitli | **`5` / `%100` Kasa Koridorunda** |
| **Market:** Kapı Sayacı (`Giren / Çıkan`) | `8 / 6` | `9 / 4` | `10 / 6` | `11 / 8` | **`11 / 8`** |
| **Uzun Video (`360s` / 6 dk Testi)** | `42.7 sn` kesme | `42.7 sn` kesme | `42.7 sn` kesme | `42.7 sn` kesme | **`360.0 sn` tam süre + `6` dk paketi (`PASS`)** |
| **3 Seviye Öz-Öğrenme + DB Geçmişi** | Yok | Yok | Yok | Yok | **Hafıza + KVKK COCO + Anomali + Oto Personel (`PASS`)** |

### 6.2 Görsel Kanıtlar (Öncesi vs. Sonrası)

#### Kafe İlk Kare (`00:00`) — `Masa 3` Kazanıldı, Boş `Masa 4` Artık `BOS`
![Kafe İlk Kare Öncesi vs Sonrası](docs/images/cafe_f0_before_after.jpg)

#### Kafe `%35` Kare — Eğik Kamera `Masa 3 → Masa 4` Taşmasının Kesin Çözümü
![Kafe %35 Kare Öncesi vs Sonrası](docs/images/cafe_35_before_after.jpg)

#### Market Son Kare (`%95`) — Boy-Bağımsız Kuyruk, OSNet ve Akış Yönü Vektörü
![Market Son Kare Öncesi vs Sonrası](docs/images/market_end_before_after.jpg)

---

## 7. Yaygın Etki, KVKK 6698 Uyumluluğu ve Ticarileşme Potansiyeli

- **Tam KVKK 6698 Uyumu:** Tüm video işleme, canlı akış, ısı haritası ve aktif öğrenme zor örnek toplama süreçleri **yalnızca yerel cihazda** çalışır; hiçbir görüntü buluta gönderilmez ve kaydedilen tüm görsellerde insan baş/yüz bölgeleri OpenCV GaussianBlur ile anlık anonimleştirilir.
- **Düşük Donanım Maliyeti:** Tüm 5 modern yapay zeka modeli aynı anda yalnızca **`524.9 MB` VRAM** tükettiğinden, mevcut giriş/orta seviye yerel GPU'lar (veya GPU yoksa otomatik `RF-DETR-Nano` CPU yedek modu) üzerinde ek bulut sunucu kirası olmadan işletilebilir.
- **Yerli & Açık Lisanslı Ürünleşme:** AGPL kısıtlı bağımlılık içermemesi sayesinde KOBİ ölçeğindeki kafe, restoran, market ve zincir mağazalarda yasal engel olmadan ticarileştirilebilir; personel vardiyası, kasa açma/kapama zamanlaması ve masa devir hızı (*RevPASH*) doğrudan veriye dayalı yönetilebilir.

---

## 8. Kurulum, Çalıştırma ve API Uçları

### Gereksinimler
- **Python 3.11 – 3.12** (RTX/CUDA GPU önerilir; CPU yedekli)
- **Node.js 20+** (yalnızca arayüz derlemek için)

### 1. Python Sanal Ortamı ve Paketler
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# (İsteğe bağlı NVIDIA CUDA GPU için önce PyTorch CUDA ve ONNX GPU kurun:)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# pip install onnxruntime-gpu==1.23.2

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

### 4. Yerel Aktif Öğrenme İnce Ayarı (Opsiyonel)
```bash
# Toplanan KVKK-bulanık zor örnekleri COCO formatına çevir ve kontrol et:
python scripts/finetune_rfdetr.py --dry-run
# Yeterli örnek biriktiğinde yerel GPU'da ince ayar başlat:
python scripts/finetune_rfdetr.py --epochs 5
```

### Başlıca REST & WebSocket Uçları
- `GET /api/v1/health` — Sistem, GPU/ONNX ve hazır kamera sağlığı
- `POST /api/v1/analyze-image` — Tekil JPG/PNG fotoğraf üzerinde sıfır gecikmeli (`~270 ms`) anlık analiz
- `POST /api/v1/live/start` — Canlı webcam, kayıtlı video veya **RTSP IP kamera** (otomatik yeniden bağlanma korumalı) akışı
- `PUT /api/v1/cameras/{id}/layout` & `PUT /api/v1/cameras/{id}/settings` — Poligon/kapı/homografi/tarama modu canlı hot-reload
- `GET /api/v1/cameras/{id}/history` — Çoklu analiz geçmişi ve zaman içi karşılaştırma
- `GET /api/v1/alerts/history` — Kalıcı anomali, kuyruk ve temizlik uyarı geçmişi
- `GET /api/v1/self-learning/status` — Kamera hafızası ve toplanan KVKK-uyumlu aktif öğrenme veri seti durumu
- `POST /api/v1/sensors/ingest` & `POST /api/v1/sensors/simulate` — *(Opsiyonel / Sensör Bağlanırsa)* IoT sensör füzyonu uçları

---

## 9. Akademik Kaynakça

1. Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. ICLR 2026. `arXiv:2511.09554`.
2. Zhao, Y., Lv, W., Xu, S., et al. (2024). *DETRs Beat YOLOs on Real-time Object Detection (RT-DETR)*. CVPR 2024. `arXiv:2304.08069`.
3. Peng, Y., Li, H., Wu, P., et al. (2025). *D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement*. ICLR 2025. `arXiv:2410.13842`.
4. Zhang, Y., Sun, P., Jiang, Y., et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV 2022. `arXiv:2110.06864`.
5. Cao, J., Pang, J., Weng, X., Khirodkar, R., & Kitani, K. (2023). *Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking (OC-SORT)*. CVPR 2023. `arXiv:2203.14360`.
6. Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*. `arXiv:2206.14651`.
7. Akyon, F. C., Altinuc, S. O., & Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)*. IEEE ICIP 2022. `arXiv:2202.06934`.
8. Solovyev, R., Wang, W., & Gabruseva, T. (2021). *Weighted Boxes Fusion: Ensembling Boxes from Different Object Detection Models*. Image and Vision Computing. `arXiv:1910.13302`.
9. Jiang, T., Lu, P., Zhang, L., et al. (2023). *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose*. `arXiv:2303.07399`.
10. Yang, L., Kang, B., Huang, Z., et al. (2024). *Depth Anything V2*. NeurIPS 2024. `arXiv:2406.09414`.
11. Ravi, N., Gabeur, V., Hu, Y.-T., et al. (2024). *SAM 2: Segment Anything in Images and Videos*. `arXiv:2408.00714`.
12. Zhou, K., Yang, Y., Cavallaro, A., & Xiang, T. (2019). *Omni-Scale Feature Learning for Person Re-Identification (OSNet)*. IEEE ICCV 2019. `arXiv:1905.00953`.
13. Yang, M., Han, G., Yan, B., et al. (2024). *Hybrid-SORT: Weak Cues Matter for Online Multi-Object Tracking*. AAAI 2024. `arXiv:2308.00783`.
14. Shao, S., Zhao, Z., Li, B., et al. (2018). *CrowdHuman: A Benchmark for Detecting Human in a Crowd*. `arXiv:1805.00123`.
15. Wijaya, A. B. M., Henderson, P., & Mahmoud, M. (2026). *CrowdTraj: A Benchmark for Dense Crowd Trajectory Prediction in Realistic Crowded Environments*. `arXiv:2609.07685`.
