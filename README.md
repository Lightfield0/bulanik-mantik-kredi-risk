# Bulanık Mantık ile Banka Kredi Risk Değerlendirme

Bulanık Mantık dersi dönem projesi. **Mamdani tipi** bulanık çıkarım sistemi; **4 giriş + 1 çıkış**, **30 IF-THEN kuralı** ve **centroid** durulaştırma ile kredi riski hesaplar. Interaktif arayüz **Streamlit** ile sunulmaktadır.

> Detaylı proje raporu için: [**RAPOR.md**](RAPOR.md)

---

## Proje Özeti

| | |
|---|---|
| Problem | Banka kredi başvurularının risk değerlendirmesi |
| Giriş değişkenleri | Aylık Gelir, Borç/Gelir Oranı, Kredi Skoru, İş Süresi |
| Çıkış | Risk Skoru (0–100) + 5 kategori + karar metni |
| Çıkarım | Mamdani (min t-norm, max s-norm) |
| Durulaştırma | Centroid (ağırlık merkezi) |
| Kural sayısı | **30** (ödev şartı: ≥15) |
| Arayüz | Streamlit (slider'lar, anlık grafik) |

---

## Kurulum

Python 3.9+ önerilir.

```bash
# 1) (İsteğe bağlı) sanal ortam
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Bağımlılıkları kur
pip install -r requirements.txt
```

---

## Kullanım

### Interaktif arayüz (Streamlit)

```bash
streamlit run app.py
```

Tarayıcıda otomatik açılır (`http://localhost:8501`). Sidebar'daki 4 slider'ı oynatarak risk skorunu anlık görebilirsiniz. Üç sekme vardır:

| Sekme | İçerik |
|---|---|
| **Sonuç** | Risk skoru, kategori, karar metni, renkli gauge |
| **Üyelik Fonksiyonları** | 4 giriş + 1 çıkış için tüm dilsel terimlerin grafiği (mevcut değer kırmızı çizgi) |
| **Aktif Kurallar & Durulaştırma** | Ateşleyen kuralların listesi (ateşleme derecesiyle) ve centroid grafiği |

### Otomatik senaryo testleri

```bash
python test_scenarios.py
```

6 farklı müşteri profili için sonuçları tablo halinde terminale basar, `test_sonuclari.csv` dosyasına kaydeder ve `test_sonuclari.png` grafiğini üretir.

### Hızlı duman testi

```bash
python fuzzy_controller.py
```

Tek bir örnek profili (`gelir=45.000, borç=20%, skor=1650, iş=8 yıl`) test eder.

---

## Dosya Yapısı

```
bulanik-mantik-kredi-risk/
├── fuzzy_controller.py     # Bulanık sistem — üyelik fn, kurallar, çıkarım, durulaştırma
├── app.py                  # Streamlit arayüzü — slider'lar, 3 sekme, grafikler
├── test_scenarios.py       # 6 senaryonun otomatik testi (pandas tablo + CSV)
├── requirements.txt        # Python bağımlılıkları
├── README.md               # Bu dosya
├── RAPOR.md                # Detaylı proje raporu (Türkçe, ödev formatında)
├── .gitignore
├── test_sonuclari.csv      # Test çıktısı CSV (test_scenarios.py çalıştırılınca oluşur)
└── test_sonuclari.png      # Test çıktısı grafik (test_scenarios.py çalıştırılınca oluşur)
```

---

## Nasıl Çalışır? (Özet)

```
Crisp Giriş        Bulanıklaştırma       Kural Ateşleme       Agregasyon         Durulaştırma
──────────         ───────────────       ──────────────       ──────────         ─────────────
gelir=45000   →    Düşük=0.0       →     R4 firing=0.6    →   Max-min      →    Centroid
borç=20            Orta=0.45             R6 firing=0.3        agregasyon         risk = 27.4
skor=1650          Yüksek=0.75           ...
iş=8               Çok Yüksek=0.0
```

Daha detaylı matematik ve sistem mimarisi için → [RAPOR.md, Bölüm 2](RAPOR.md#2-sistem-tasarımı)

---

## Kullanılan Kütüphaneler

`scikit-fuzzy` · `numpy` · `scipy` · `matplotlib` · `streamlit` · `pandas` · `networkx`

---

## Ödev Gereksinimleri Karşılama Tablosu

| # | Gereksinim | Karşılama |
|---|---|---|
| 1 | ≥3 giriş değişkeni | Evet — 4 giriş |
| 2 | ≥3 dilsel tanımlama / değişken | Evet — 3–5 terim / değişken |
| 3 | ≥15 IF-THEN kuralı | Evet — 30 kural |
| 4 | Centroid durulaştırma | Evet |
| 5 | Slider ile giriş alma | Evet — 4 slider (Streamlit sidebar) |
| 6 | Üyelik fonksiyonu grafikleri | Evet — tüm 5 değişken |
| 7 | Aktif kural listesi | Evet — ateşleme dereceleriyle |
| 8 | Sayısal + grafiksel çıkış | Evet — metric + gauge + centroid grafiği |
| 9 | "Hesapla" butonu | Evet — sidebar'da; slider değişikliklerinde otomatik güncellenir |
| 10 | Test senaryoları + tablo | Evet — 6 senaryo, %100 başarı |

---

## Lisans

Bu çalışma akademik amaçlıdır. Eğitim/öğretim amacıyla serbestçe incelenebilir, çalıştırılabilir.

---

*Bulanık Mantık Dersi — Dönem Projesi · Mehmet Furkan Güneş (22430070005) · Bilişim Sistemleri ve Teknolojileri · Mayıs 2026*
