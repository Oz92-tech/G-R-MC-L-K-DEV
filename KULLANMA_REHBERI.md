# Retail Vision AI (SaaS v2.0) — Kullanma & Canlı Demo Rehberi

Bu rehber, **`retail_vision_mvp`** projesinde şu an kurulu olan bileşenleri, **hangilerinin gerçek veriyle hangilerinin projeksiyon/örnek veriyle çalıştığını** ve yarın ekip/hoca sunumunda sistemi adım adım nasıl göstereceğinizi açıklar.

---

## 1. Şu An Sistemde Neler Var ve Nasıl Başlatılır?

### Tek Tıkla Başlatma
Proje klasöründeki **`run_saas.bat`** dosyasına çift tıklayın:
- **Ana SaaS Arayüzü (Next.js 15 + Recharts + Poligon Editörü):** `http://localhost:3000`
- **FastAPI v2.0 Backend & Swagger API Dokümantasyonu:** `http://127.0.0.1:8000/docs`
- **Korunan Aşama 1 Hızlı Arayüzü (Yedek):** `http://127.0.0.1:8000`

### Hazır Teslimat Dosyaları
- **Girişimcilik Sunumu (9 Slayt Türkçe `.pptx`):** `deliverables/Retail_Vision_AI_Pitch_Deck.pptx`
- **Örnek POS CSV Dosyası (Canlı Yükleme İçin):** `data/sample_pos.csv`
- **İşlenmiş Test Videoları & Isı Haritaları:** `data/processed/`
- **Kalıcı Veritabanı (SQLite WAL):** `data/processed/retail_analytics.db`

---

## 2. Şeffaflık Tablosu: Ne %100 Gerçek Veri, Ne Projeksiyon/Örnek?

Ekip arkadaşların veya hocan *"Bu sayılar gerçekten kameradan mı geliyor?"* diye sorduğunda vereceğin net tablo:

| Özellik / Ekran | Durum | Gerçekte Nasıl Çalışıyor? |
| :--- | :--- | :--- |
| **Kişi Tespiti, Tekil Ziyaretçi, Anlık Doluluk** | ✅ **%100 Gerçek CV** | `YOLO11n` + `ByteTrack` seçili MP4 videosunu kare kare işler. Kendi telefonunla çektiğin videoyu yüklesen bile gerçek kişileri sayar. |
| **Bölge Doluluğu & Kalma Süresi (`Dwell Time`)** | ✅ **%100 Gerçek CV** | `Supervision PolygonZone`, her kişinin ayak noktasını (bottom-center) poligonlarla kesiştirip saniye bazlı gerçek kalma süresi hesaplar. |
| **Isı Haritası (`Heatmap`) & Video İçi Kişi Akışı** | ✅ **%100 Gerçek CV** | Kişilerin yürüdüğü/beklediği piksel koordinatlarından üretilir; statik sahte görsel değildir. |
| **KVKK 6698 Yüz Bulanıklaştırma** | ✅ **%100 Gerçek CV** | `cv_engine/privacy.py` her karede tespit edilen kişilerin kafa/yüz bölgesine anlık Gaussian Blur uygular. |
| **Poligon Bölge Editörü (Çiz / Kaydet / Sıfırla)** | ✅ **%100 Gerçek DB** | Fareyle çizilen çokgenler `configs/zones_config.json` + SQLite veritabanına kalıcı yazılır; **"Kaydet & Yeniden Analiz Et"** dediğinde video o yeni bölgelerle gerçekten baştan işlenir. |
| **YOLO-World Ürün Tespiti (Kafe Modu)** | ✅ **%100 Gerçek AI** | `yolov8s-worldv2.pt` + `CLIP` ile yazdığın İngilizce etiketleri (`coffee cup, bottle, cake, laptop`) eğitim yapmadan karelerde gerçek olarak arar. |
| **Masa Doluluğu, Personel Ayrımı & Toplanmamış Masa** | ✅ **Gerçek Motor** *(Kafe videosu önerilir)* | `cv_engine/cafe_mode.py` motoru gerçek çalışır (`staff` bölgesindeki kişi personel sayılır; müşteri kalkıp bardak kalırsa `Toplanmamis Masa` uyarısı atar). Mevcut `Kamera 2` mağaza koridoru videosu olduğu için, kafe masalı 20 sn'lik gerçek bir video yüklerseniz tüm kafe senaryosu canlı parlar. |
| **POS CSV Yükleme & Ciro/Ürün Raporu** | ✅ **%100 Gerçek DB** | `POS CSV & Birleşik Rapor` sekmesinden `.csv` yüklendiğinde tüm satırlar doğrulanıp SQLite'a işlenir (bozuk/eksik CSV'yi reddeder). Yükleme yapılmazsa varsayılan `mock_pos.json` kullanılır. |
| **Saatlik Yoğunluk (08:00–21:00) & Dönüşüm Hunisi** | ⚡ **Hibrit (CV × Projeksiyon)** | Test videoları 20–30 saniyelik kısa klipler olduğu için 14 saatlik tam gün trafiği, gerçek CV bölge oranları × günlük ağırlık profili ile projekte edilir; gerçek POS CSV yüklendiğinde sipariş ve ciro sütunları doğrudan gerçek CSV'den okunur. |

---

## 3. 5 Dakikalık Canlı Demo Akışı (Ekibe / Hocaya Sunarken)

1. **Dakika 1 — Genel Bakış (`http://localhost:3000`):**
   - Üstteki **KVKK 6698 Anonimleştirme Aktif** rozetini göster ve işlenmiş videoda müşteri yüzlerinin bulanık olduğunu vurgula.
   - Videonun sağ üstündeki **`Isı Haritası`** butonuna tıkla; müşterilerin en çok hangi reyonda oyalandığını göster.
   - Aşağı kaydırıp **Saatlik Yoğunluk**, **En Çok Tüketilen Kategoriler** ve **Dönüşüm Hunisi** grafiklerini anlat.
2. **Dakika 2 — Poligon Bölge Editörü (`Poligon Bölge Editörü` sekmesi):**
   - *"Her işletmenin kamerası farklı açıda; işletmeci kendi reyonlarını veya masalarını tarayıcıdan 10 saniyede çizebiliyor"* de.
   - **`Yeni Bölge Çiz`** → kamera görüntüsü üstünde 4 köşeye tıkla → **`Poligonu Tamamla`** → **`Bölgeleri Kaydet`** → sayfayı yenile (`F5`) ve bölgenin silinmediğini göster. *(İstersen sonra `Varsayılana Sıfırla` ile temizle.)*
3. **Dakika 3 — Kafe Modu & YOLO-World (`Kafe Modu & YOLO-World` sekmesi):**
   - Üstteki seçiciden **Kamera 2**'yi seç.
   - Metin kutusunu göster: *"Modeli yeniden eğitmeden sadece `coffee cup, cake, bottle, laptop` yazarak sıfır-eğitim nesne tespiti yapıyoruz. Personel bölgesinden çıkan garsonları müşteriden ayırıyor, müşteri kalkıp fincan kalırsa `Toplanmamış Masa` uyarısı veriyoruz."*
4. **Dakika 4 — Gerçek POS CSV Yükleme (`POS CSV & Birleşik Rapor` sekmesi):**
   - `data/sample_pos.csv` dosyasını seçip **`POS CSV Yükle`** butonuna bas.
   - Rozetin **`Gercek POS CSV (SQLite)`** olarak değiştiğini, gerçek ciro/sipariş/kategori grafiğinin güncellendiğini göster.
5. **Dakika 5 — Canlı Video Yükleme & Sunum Slaytları:**
   - İstersen sağ üstten **`Yeni Video Analiz Et`** ile ekip arkadaşının telefonundan çektiği 10–15 sn'lik kısa bir videoyu yükle (işlenmesi ~20–30 sn sürer).
   - İş modeli, **V-Count** rakip kıyası ve **KVKK 6698** savunması için `deliverables/Retail_Vision_AI_Pitch_Deck.pptx` sunumunu aç.

---

## 4. Kendi Verilerinizi Nasıl Eklersiniz?

### Kendi Kafe / Market Videonuzu Test Etme
- **En Kolay Yol:** `http://localhost:3000` sağ üstteki **`Yeni Video Analiz Et`** butonundan `.mp4` seçin (10–30 saniyelik, sabit açılı, üstten/çaprazdan bakan videolar en net sonucu verir).
- **Öneri (Kafe Demosu İçin):** Pexels/Pixabay'den `"overhead cafe"` veya telefonunuzla bir masaya bardak koyup kalkılan 15 sn'lik kısa bir klip çekip **Kafe Modu** ile yükleyin; `Poligon Bölge Editörü`nden masayı `table`, barı `staff` seçip **`Kaydet & Yeniden Analiz Et`** butonuna basın.

### Kendi POS / Kasa CSV Dosyanızı Hazırlama
UTF-8 formatında virgül (`,`) veya noktalı virgül (`;`) ayraçlı CSV dosyası hazırlayın:
```csv
timestamp,product,category,quantity,unit_price_try,total_try,zone_id,order_id
2026-12-07 12:15:00,Iced Latte,Sicak Icecek & Tatli,2,150.00,300.00,coffee_bar,ORD-201
2026-12-07 13:30:00,Cheesecake,Sicak Icecek & Tatli,1,195.00,195.00,coffee_bar,ORD-202
```
- **Zorunlu sütunlar:** `timestamp`, `product`, `category`, `quantity`, `unit_price_try`
- **Opsiyonel sütunlar:** `total_try` (boş bırakılırsa otomatik hesaplanır), `zone_id`, `order_id`

---

## 5. Faydalı Terminal Komutları

- **Tüm birim testlerini çalıştırma (20 test):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/unit/ -v
  ```
- **Sunum `.pptx` dosyasını yeniden üretme:**
  ```powershell
  python scripts/build_pitch_deck.py
  ```
- **Yapılandırılmış demo videolarını sıfırdan yeniden işleme:**
  ```powershell
  .\.venv\Scripts\python.exe cv_engine\analyzer.py
  ```
