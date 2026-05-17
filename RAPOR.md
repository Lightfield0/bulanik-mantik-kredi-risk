# Bulanık Mantık Dönem Projesi — Banka Kredi Risk Değerlendirme

**Öğrenci:** Mehmet Furkan Güneş
**Öğrenci Numarası:** 22430070005
**Bölüm:** Bilişim Sistemleri ve Teknolojileri
**Ders:** Bulanık Mantık
**Proje Türü:** Bireysel Dönem Projesi
**Tarih:** Mayıs 2026
**Teslim Tarihi:** 21.05.2026
**Programlama Dili / Kütüphaneler:** Python · scikit-fuzzy · NumPy · Matplotlib · Streamlit · Pandas

---

## İçindekiler

1. [Giriş ve Problem Tanımı](#1-giriş-ve-problem-tanımı)
2. [Sistem Tasarımı](#2-sistem-tasarımı)
3. [Uygulama Detayları](#3-uygulama-detayları)
4. [Test Sonuçları ve Analiz](#4-test-sonuçları-ve-analiz)
5. [Sonuç ve Değerlendirme](#5-sonuç-ve-değerlendirme)
6. [Kaynakça](#6-kaynakça)

---

## 1. Giriş ve Problem Tanımı

### 1.1 Bulanık Mantığa Giriş

Klasik (Boolean) mantık her önermeyi `0` veya `1` (yanlış / doğru) olarak değerlendirir. Gerçek dünyadaki birçok kavram ise bu kadar keskin değildir: "genç", "yüksek gelir", "yakın", "sıcak" gibi sözel ifadeler kişiden kişiye, bağlamdan bağlama değişir. **Lotfi A. Zadeh** 1965'te yayımladığı *Fuzzy Sets* makalesiyle bu belirsizliği matematiksel olarak modelleyebilen **bulanık küme** kavramını ortaya attı. Bir öğenin bir kümeye üyeliği artık `{0,1}` değil, `[0,1]` aralığında reel bir sayıdır.

**Mamdani tipi bulanık çıkarım** ise 1975'te Ebrahim H. Mamdani'nin buhar makinesi kontrolü için önerdiği, bugün hâlâ en yaygın kullanılan bulanık kontrol şemasıdır:

```
   Giriş  →  Bulanıklaştırma  →  Kural Değerlendirme  →  Agregasyon  →  Durulaştırma  →  Çıkış
   (crisp)     (membership)         (min/max)              (max)         (centroid)       (crisp)
```

### 1.2 Problem: Banka Kredi Risk Değerlendirme

**Senaryo.** Bir banka, kredi başvurusunda bulunan müşterinin geri ödeme riskini değerlendirip kredi kararı vermek istiyor. Klasik kural tabanlı sistemler keskin eşikler kullanır:

> "Eğer aylık gelir < 10.000 TL ise REDDET; aksi takdirde ONAYLA."

Bu yaklaşımın iki büyük zaafı vardır:

1. **Sınır vakalarında haksızlık:** 9.999 TL gelirli müşteri reddedilirken 10.001 TL gelirli müşteri onaylanır — pratikte iki müşteri arasında neredeyse hiç fark yoktur.
2. **Tek boyutlu karar:** Sadece geliri değerlendirir, kredi sicili veya borç durumu gibi diğer faktörlerin yumuşak etkileşimini modelleyemez.

**Bulanık mantığın katkısı.** Bulanık mantık, uzman bilgisini doğal dile yakın **dilsel kurallarla** ("EĞER gelir Yüksek VE borç oranı Düşük İSE risk Düşüktür") modeller. Birden fazla kural aynı anda farklı derecelerde ateşler ve sonuçları yumuşak biçimde birleştirilir; böylece sınır vakalar sürekli, gerçekçi geçişlerle ele alınır.

### 1.3 Giriş ve Çıkış Değişkenleri

| Tür | Değişken | Birim | Aralık |
|---|---|---|---|
| Giriş | Aylık Gelir | TL | 0 – 100.000 |
| Giriş | Borç / Gelir Oranı | % | 0 – 100 |
| Giriş | Kredi Skoru (Findeks benzeri) | puan | 0 – 1.900 |
| Giriş | İş Süresi | yıl | 0 – 30 |
| Çıkış | Risk Skoru | % | 0 – 100 |

Risk skorunun yorumu (durulaştırma sonrası):

| Risk | Kategori | Karar |
|---|---|---|
| 0 – 20 | Çok Düşük | ONAY — standart faiz, hızlı süreç |
| 20 – 40 | Düşük | ONAY — düşük faizli kredi |
| 40 – 60 | Orta | KOŞULLU ONAY — yüksek faizli kredi |
| 60 – 80 | Yüksek | ŞARTLI — teminat / kefil talep et |
| 80 – 100 | Çok Yüksek | RED — kredi başvurusu reddedildi |

### 1.4 Bulanık Mantığın Bu Probleme Uygunluğu

- **Belirsizlik var:** "Yüksek gelir" tek bir sayıyla tanımlanamaz; banka uzmanları "Yüksek" derken aşağı yukarı 50–80 bin aralığını kasteder ama bunun keskin bir sınırı yoktur.
- **Çok değişkenli etkileşim:** Riski belirleyen tek bir faktör yok — gelir, borç, sicil ve iş süresi birlikte yorumlanır. Bulanık kural tabanı tam da bunu kolayca ifade eder.
- **Uzman bilgisi mevcut:** Banka uzmanları kararlarını "EĞER ... İSE ..." kalıbında anlatabilir; bulanık mantık bu bilgiyi doğrudan kodlamamıza izin verir.
- **Açıklanabilir:** Karar ağacı veya regresyondan farklı olarak çıktı, hangi kuralların hangi ateşleme derecesiyle aktif olduğunu gösterir — bankacılık gibi regülasyona tabi sektörlerde **açıklanabilirlik** kritiktir.

---

## 2. Sistem Tasarımı

### 2.1 Dilsel Değişkenler ve Üyelik Fonksiyonları

Tüm değişkenlerde **üçgen (`trimf`)** üyelik fonksiyonları temel, uçlarda ise **yamuk (`trapmf`)** kullanılmıştır. Yamuk uçlar, evrenin sınırlarında "doygunluk" sağlar (örneğin 80.000 TL ile 100.000 TL arasındaki gelirleri benzer derecede "Çok Yüksek" sayar).

#### 2.1.1 Aylık Gelir (4 terim)
| Terim | Tip | Parametreler |
|---|---|---|
| Düşük | trapmf | [0, 0, 5.000, 15.000] |
| Orta | trimf | [10.000, 25.000, 40.000] |
| Yüksek | trimf | [30.000, 50.000, 70.000] |
| Çok Yüksek | trapmf | [60.000, 80.000, 100.000, 100.000] |

#### 2.1.2 Borç / Gelir Oranı (3 terim)
| Terim | Tip | Parametreler |
|---|---|---|
| Düşük | trapmf | [0, 0, 15, 35] |
| Orta | trimf | [25, 50, 75] |
| Yüksek | trapmf | [60, 80, 100, 100] |

#### 2.1.3 Kredi Skoru (5 terim)
| Terim | Tip | Parametreler |
|---|---|---|
| Çok Düşük | trapmf | [0, 0, 400, 700] |
| Düşük | trimf | [600, 900, 1.100] |
| Orta | trimf | [1.000, 1.300, 1.500] |
| İyi | trimf | [1.400, 1.600, 1.750] |
| Çok İyi | trapmf | [1.700, 1.850, 1.900, 1.900] |

#### 2.1.4 İş Süresi (3 terim)
| Terim | Tip | Parametreler |
|---|---|---|
| Kısa | trapmf | [0, 0, 1, 4] |
| Orta | trimf | [2, 7, 14] |
| Uzun | trapmf | [10, 18, 30, 30] |

#### 2.1.5 Risk Skoru — Çıkış (5 terim)
| Terim | Tip | Parametreler |
|---|---|---|
| Çok Düşük | trapmf | [0, 0, 10, 25] |
| Düşük | trimf | [15, 30, 45] |
| Orta | trimf | [35, 50, 65] |
| Yüksek | trimf | [55, 70, 85] |
| Çok Yüksek | trapmf | [75, 90, 100, 100] |

> Tüm üyelik fonksiyonları, Streamlit arayüzünün **"Üyelik Fonksiyonları"** sekmesinde anlık olarak görüntülenir; ayrıca kullanıcının girdiği değer kırmızı kesik çizgiyle işaretlenir.

### 2.2 Kural Tabanı (30 IF-THEN kuralı)

Ödevin asgari koşulu 15 kural olmakla birlikte, dört giriş × farklı terim sayıları sonucunda oluşan kombinasyonların makul bir kapsamasını sağlamak için **30 kural** tanımlanmıştır. Kurallar 5 çıkış kategorisine göre gruplanmıştır:

| Grup | Kural No |
|---|---|
| ÇOK DÜŞÜK | R1, R2, R3 |
| DÜŞÜK | R4 – R13 |
| ORTA | R14 – R20 |
| YÜKSEK | R21 – R26 |
| ÇOK YÜKSEK | R27 – R30 |

Aşağıda örnek kurallar:

```text
R1 : EĞER Gelir=Çok Yüksek VE Borç Oranı=Düşük VE Kredi Skoru=Çok İyi
     İSE Risk = Çok Düşük

R11: EĞER Gelir=Orta VE Borç Oranı=Orta VE Kredi Skoru=İyi
     İSE Risk = Düşük

R14: EĞER Gelir=Orta VE Borç Oranı=Orta VE Kredi Skoru=Orta
     İSE Risk = Orta

R21: EĞER İş Süresi=Kısa VE Gelir=Düşük
     İSE Risk = Yüksek

R28: EĞER Kredi Skoru=Çok Düşük
     İSE Risk = Çok Yüksek
```

Kuralların tamamı [`fuzzy_controller.py`](fuzzy_controller.py) dosyasındaki `_kural_tabani` metodunda listelenmiştir. Tüm kurallarda yalnızca **AND** bağlacı kullanılmıştır — t-norm olarak **minimum** seçilmiştir (Mamdani'nin orijinal önerisi).

### 2.3 Çıkarım Motoru — Mamdani

Çıkarım dört adımdan oluşur:

1. **Bulanıklaştırma.** Crisp giriş değerleri, ilgili evrendeki tüm dilsel terimler için üyelik derecelerine çevrilir. (`fuzz.interp_membership` kullanıldı.)
2. **Kural ateşleme.** Her kuralın *antecedent*'inin doğruluk derecesi, antecedent terimlerinin üyelik derecelerinin **minimumu**dur:
   $$\alpha_k = \min\bigl(\mu_{A_1}(x_1),\;\mu_{A_2}(x_2),\;\ldots\bigr)$$
3. **İmplikasyon (clip).** Her kuralın *consequent* terimi, kuralın ateşleme derecesinde tepesi kesilir: $\tilde{C}_k(y) = \min(\alpha_k,\;\mu_{C_k}(y))$.
4. **Agregasyon.** Aynı çıkış terimine yönelen birden fazla kural varsa en yükseği baz alınır; tüm çıkış terimlerinin kesilmiş halleri **maksimum** ile birleştirilir:
   $$\mu_{\text{agg}}(y) = \max_{\text{terimler}} \tilde{C}_t(y)$$

### 2.4 Durulaştırma — Ağırlık Merkezi (Centroid)

Bulanık çıkış kümesi $\mu_{\text{agg}}(y)$ tek bir crisp risk değerine indirgenir. Ödevin gerektirdiği biçimde **centroid** (ağırlık merkezi) yöntemi kullanıldı:

$$
\text{risk}^{*} = \frac{\displaystyle\int \mu_{\text{agg}}(y)\cdot y\,dy}{\displaystyle\int \mu_{\text{agg}}(y)\,dy}
$$

Pratikte `scikit-fuzzy` kütüphanesinin `fuzz.defuzz(universe, agg, 'centroid')` çağrısı yapılır; bu fonksiyon trapezoidal kuralla integralleri sayısal olarak hesaplar.

### 2.5 Sistem Mimarisi

```
+--------------------------------------+
|         Streamlit Arayüzü            |
|  (slider → giriş, sekmeli görünüm)   |
+--------------------------------------+
                  |
                  v
+--------------------------------------+
|        KrediRiskSistemi              |
|  - _uyelik_fonksiyonlari()           |
|  - _kural_tabani()                   |
|  - hesapla()  ←  Mamdani 4 adımı     |
+--------------------------------------+
                  |
                  v
+--------------------------------------+
|         HesapSonucu (DTO)            |
|  risk_skoru, kategori, karar,        |
|  aktif_kurallar, aggregated, ...     |
+--------------------------------------+
                  |
                  v
+--------------------------------------+
|  Görselleştirme (Matplotlib)         |
|  - Üyelik fonksiyonu grafikleri      |
|  - Risk gauge                        |
|  - Aktif kural listesi               |
|  - Durulaştırma grafiği + centroid   |
+--------------------------------------+
```

---

## 3. Uygulama Detayları

### 3.1 Klasör Yapısı

| Dosya | İçerik |
|---|---|
| [`fuzzy_controller.py`](fuzzy_controller.py) | Bulanık sistem — üyelik fonksiyonları, 30 kural, Mamdani çıkarım, centroid durulaştırma. |
| [`app.py`](app.py) | Streamlit GUI — 4 slider, 3 sekme, tüm grafikler. |
| [`test_scenarios.py`](test_scenarios.py) | 6 senaryonun otomatik testi, tablo + CSV çıktısı. |
| [`requirements.txt`](requirements.txt) | Bağımlılıklar. |
| [`README.md`](README.md) | Kurulum ve kullanım. |
| [`RAPOR.md`](RAPOR.md) | Bu dosya — proje raporu. |
| `test_sonuclari.csv` | `test_scenarios.py` çıktısı (çalıştırma sonrası). |

### 3.2 Kullanılan Kütüphaneler

| Kütüphane | Versiyon | Kullanım |
|---|---|---|
| `numpy` | ≥ 1.24 | Evren dizileri, vektörel işlemler. |
| `scikit-fuzzy` (`skfuzzy`) | ≥ 0.4.2 | `trimf`, `trapmf`, `interp_membership`, `defuzz`. |
| `matplotlib` | ≥ 3.7 | Üyelik / durulaştırma grafikleri, gauge. |
| `streamlit` | ≥ 1.30 | Web tabanlı interaktif arayüz. |
| `pandas` | ≥ 2.0 | Test senaryolarının tablosu, CSV. |
| `scipy` / `networkx` | — | `scikit-fuzzy`'nin transitif bağımlılıkları. |

### 3.3 Mimari Notlar

- **Saf-Mamdani uygulaması:** `scikit-fuzzy`'nin `ControlSystem` modülü yerine, üyelik / çıkarım / agregasyon adımlarını **manuel** olarak yazdık (`fuzz` matematiksel primitiflerini kullanarak). Bunun nedeni eğitim değeri ve **her kuralın ateşleme derecesini şeffaf biçimde raporlayabilmek**: arayüz, ateşleme derecesine göre azalan sırada tüm aktif kuralları tek tek listeler.
- **Cache'leme:** `@st.cache_resource` ile `KrediRiskSistemi` nesnesi tek kez kurulur; her slider hareketinde yeniden inşa edilmez.
- **Görselleştirme:** Üç ana grafik tipi kullanıldı:
  1. **Üyelik fonksiyonu grafiği:** Tüm terimler + mevcut giriş için dikey çizgi.
  2. **Risk gauge:** Yatay renk bantları (yeşil → kırmızı) üzerinde risk konumu.
  3. **Durulaştırma grafiği:** Kesilmiş çıkış kümeleri (renkli dolgular), birleşik küme (siyah çizgi), centroid (kırmızı çizgi).

### 3.4 Arayüz Tasarımı (Ödev Şartlarıyla Karşılaştırma)

| Ödev Gereksinimi | Karşılama |
|---|---|
| Slider / metin kutusu ile giriş | Evet — 4 slider (sidebar) |
| Üyelik fonksiyonlarının grafik gösterimi | Evet — "Üyelik Fonksiyonları" sekmesi (4 giriş + 1 çıkış) |
| Aktif kural listesi | Evet — "Aktif Kurallar & Durulaştırma" sekmesi, ateşleme dereceleriyle |
| Durulaştırma — sayısal + grafiksel | Evet — "Sonuç" sekmesinde metric + gauge; "Durulaştırma" sekmesinde centroid grafiği |
| "Hesapla" butonu | Evet — Sidebar'da; ayrıca slider değişikliklerinde de otomatik güncellenir |
| ≥3 giriş | Evet — 4 giriş |
| ≥3 dilsel tanımlama | Evet — Her değişkende ≥3 (en çok 5) |
| ≥15 IF-ELSE kural | Evet — 30 kural |

---

## 4. Test Sonuçları ve Analiz

`test_scenarios.py` betiği 6 farklı müşteri profili için sistemin verdiği kararı raporlar ve beklenen kategoriyle karşılaştırır.

### 4.1 Senaryo Tablosu

| # | Senaryo | Gelir (TL) | Borç (%) | Skor | İş (yıl) | Risk Skoru | Kategori | Beklenen | Eşleşme |
|---|---|---|---|---|---|---|---|---|---|
| 1 | İdeal müşteri | 80.000 | 10 | 1.850 | 15 | **9,29** | Çok Düşük | Çok Düşük | BAŞARILI |
| 2 | Yüksek riskli müşteri | 8.000 | 85 | 350 | 1 | **81,73** | Çok Yüksek | Çok Yüksek | BAŞARILI |
| 3 | Genç çalışan | 25.000 | 45 | 1.550 | 2 | **39,72** | Düşük | Düşük | BAŞARILI |
| 4 | Yüksek gelir / kötü sicil | 70.000 | 30 | 600 | 10 | **78,73** | Yüksek | Yüksek | BAŞARILI |
| 5 | Düşük gelir / temiz sicil | 9.000 | 20 | 1.750 | 20 | **30,00** | Düşük | Düşük | BAŞARILI |
| 6 | Sınır vakası | 35.000 | 50 | 1.300 | 8 | **50,00** | Orta | Orta | BAŞARILI |

**Başarı oranı: 6 / 6 (%100)** — Sistem, uzman bilgisiyle uyumlu kararlar üretmektedir.

`python test_scenarios.py` çalıştırıldığında yukarıdaki tablo terminale basılır, `test_sonuclari.csv` dosyasına yazılır ve `test_sonuclari.png` grafiği üretilir:

![Senaryo test sonuçları](test_sonuclari.png)

Grafikte arka plan bantları karar kategorilerini (Çok Düşük → Çok Yüksek), çubuk renkleri ise her senaryonun düştüğü kategoriyi gösterir.

### 4.2 Senaryo Yorumları

**1) İdeal müşteri (risk ≈ 9,3).** Tüm faktörler en iyi seviyede. R1 kuralı ("Gelir Çok Yüksek VE Borç Düşük VE Skor Çok İyi") tam 1,0 ateşlemeyle "Çok Düşük" risk verir; centroid Çok Düşük üyelik fonksiyonunun ağırlık merkezine yakın çıkar. Banka standart faizle hızlı onaylar.

**2) Yüksek riskli müşteri (risk ≈ 81,7).** Üç kural birden ateşlenir: R28 (Çok Düşük Kredi Skoru → Çok Yüksek Risk) tam 1,0; R21 (Kısa İş + Düşük Gelir → Yüksek) 0,7; R27 (Düşük Gelir + Yüksek Borç → Çok Yüksek) 0,7. Birleşik küme ağırlıklı olarak Çok Yüksek tarafına yığılır → centroid 81 civarı → **RED**.

**3) Genç çalışan (risk ≈ 39,7).** İlginç bir vaka: R11 (Orta Gelir + Orta Borç + İyi Skor → Düşük) 0,75 ateşlemeyle baskın çıkıyor; ancak R19 (Orta Gelir + İyi Skor + Kısa İş → Orta) da 0,67 ile devrede. İki kural birbirini dengeleyerek risk ~40 sınırında "Düşük" kalır. Bu, bulanık sistemin **çoklu kuralların yumuşak entegrasyonunu** sergilediği en güzel örnektir; klasik kural sistemi muhtemelen ya "kısa iş süresi" diye reddederdi ya da "iyi skor" diye sorgusuz onaylardı.

**4) Yüksek gelir / kötü sicil (risk ≈ 78,7).** Gelir 70.000 TL olmasına rağmen 600 puanlık skor çok ağır basıyor. R28 ve R24 (Çok Yüksek Gelir + Çok Düşük Skor → Yüksek) birlikte ateşler. Sonuç: **kredi skoru tek başına geliri domine edebilir** — bu da bankacılık pratiğiyle örtüşür.

**5) Düşük gelir / temiz sicil (risk ≈ 30,0).** Tek aktif kural: R12 (Düşük Gelir + Çok İyi Skor + Düşük Borç → Düşük Risk), 0,33 ateşleme. Düşük gelir tek başına yüksek risk yaratmaz — temiz sicil ve düşük borç oranı durumu kurtarır. Banka düşük faizli kredi verir.

**6) Sınır vakası (risk = 50,0).** Tüm girişler evrenin tam ortasında. Üç farklı "Orta" kuralı (R14, R15, R18) düşük ateşlemelerle (0,33 ve 0,25) devrede; birleşik küme Orta üyelik fonksiyonunun simetri eksenine oturduğundan centroid de tam 50 çıkıyor. Bu, sistemin **tutarlılığını** gösteren bir test: simetrik girişler simetrik çıkış üretir.

### 4.3 Sistemin Avantajları (Gözlemlenen)

- **Yumuşak geçişler:** Gelir 14.999 TL ile 15.001 TL arasında neredeyse hiç fark üretmez (sürekli üyelik fonksiyonları sayesinde).
- **Çok değişkenli denge:** Yüksek geliri kötü skor dengeleyebilir; düşük geliri temiz sicil dengeleyebilir.
- **Şeffaflık:** Hangi kural ne kadar ateşledi, çıktıda doğrudan görülebilir.

### 4.4 Sistemin Sınırlamaları (Gözlemlenen)

- **Kural tabanı el yapımı:** 30 kural uzman bilgisiyle yazıldı; gerçek bankacılık verisi üzerinde 100+ kural ve uzman ayarı gerekebilir.
- **Statik üyelik fonksiyonları:** Enflasyon, ekonomik koşullar değiştikçe parametreler güncellenmeli (örn. "Yüksek gelir"in tanımı her yıl değişir).
- **AND-only kombinasyon:** Bu projede OR (max) ve NOT kullanılmadı; daha karmaşık kural ifadeleri eklenebilir.

---

## 5. Sonuç ve Değerlendirme

### 5.1 Proje Özeti

Bu projede **banka kredi risk değerlendirme** problemi için baştan sona bir **Mamdani tipi bulanık kontrolcü** tasarlandı:

- 4 giriş + 1 çıkış değişkeni, toplam **20 dilsel terim**.
- **30 IF-THEN kuralı** (ödev şartı 15).
- **Centroid** durulaştırma.
- **Streamlit** ile interaktif arayüz — slider'lar, anlık güncelleme, üyelik fonksiyonu grafikleri, aktif kural listesi, durulaştırma grafiği.
- **Otomatik test betiği** — 6 senaryoda %100 başarı.

### 5.2 Güçlü Yönler

| Yön | Açıklama |
|---|---|
| **Açıklanabilirlik** | Her karar, hangi kuralların hangi ateşleme derecesiyle aktif olduğunu kullanıcıya gösterir. Bankacılık regülasyonları (örn. GDPR / KVKK'nın "otomatik karara karşı açıklama hakkı") için kritiktir. |
| **Uzman bilgisi entegrasyonu** | Veri olmadan, bankacının "sezgi"siyle sistem kurulabilir. Yeni başlayan bir banka veya niş ürün için ideal. |
| **Geliştirme kolaylığı** | Yeni bir kural eklemek tek satırlık değişiklik. Aksine, bir sinir ağı yeniden eğitmek günler sürebilir. |
| **Veri ihtiyacı yok** | Etiketli geçmiş veri olmadan kurulabilir (cold-start sorunu yoktur). |
| **Belirsizliğe doğal uyum** | Sınır vakaları (9.999 TL gelir, 600 puan skor vb.) yumuşak geçişlerle ele alır. |

### 5.3 Zayıf Yönler ve Riskler

| Sorun | Açıklama |
|---|---|
| **Kural patlaması (curse of dimensionality)** | Giriş sayısı arttıkça kombinasyon sayısı katlanır. 4 değişken × ortalama 4 terim = 256 olası kombinasyon. Bu projede 30 kural ile makul kapsama sağlandı; ancak 10 girişli bir sistem için manuel tasarım pratik değildir. |
| **Sübjektif parametre seçimi** | Üyelik fonksiyonu sınırları (örn. "Yüksek gelir 50.000 TL'de tepe yapar") tartışmaya açıktır. Veriden öğrenen ANFIS (Adaptive Neuro-Fuzzy) gibi yaklaşımlar bu sorunu çözmeye çalışır. |
| **Statik sistem** | Ekonomik koşullar değiştikçe parametreler güncellenmeli. Otomatik güncelleme yok. |
| **Gerçek dünya validasyonu** | Sistem uzman sezgisiyle çalışıyor olabilir; gerçek geri ödeme verisi üzerinde **back-test** yapılmadı (proje kapsamında değil). |

### 5.4 Güncel Yaklaşımlarla Karşılaştırma

| Yaklaşım | Açıklanabilirlik | Veri İhtiyacı | Doğruluk | Esneklik |
|---|---|---|---|---|
| **Bu proje (Bulanık)** | Çok yüksek | Yok | Orta | Yüksek (yeni kural ekle) |
| **Logistic Regression** | Yüksek (katsayılar) | Orta (1k–10k örnek) | Orta-yüksek | Düşük (yeniden eğit) |
| **Random Forest / XGBoost** | Orta (feature importance) | Yüksek (10k+ örnek) | Yüksek | Düşük (yeniden eğit) |
| **Deep Neural Network** | Düşük (kara kutu) | Çok yüksek (100k+) | Çok yüksek | Çok düşük |
| **ANFIS** (Bulanık + NN) | Yüksek | Orta | Yüksek | Orta |

**Pratik öneri:** Endüstride genellikle **hibrit** yaklaşım kullanılır — bulanık sistem öncül (ön-eleme) katmanı, makine öğrenmesi modeli ise ince ayar/karar destek katmanıdır. Bu sayede açıklanabilirlik korunurken yüksek doğruluk elde edilir.

### 5.5 Geleceğe Yönelik Geliştirmeler

1. **ANFIS entegrasyonu:** Üyelik fonksiyonu parametrelerini geçmiş veriyle optimize etmek.
2. **Yeni girişler:** Eğitim durumu, meslek riski, sektör (kamu/özel), demografi.
3. **A/B test:** Mevcut karar mekanizmasıyla yan yana çalıştırıp gerçek geri ödeme oranlarını karşılaştırmak.
4. **Çok amaçlı optimizasyon:** Risk skoru yanında "kredi limiti" ve "faiz oranı"nı da bulanık çıkış olarak üretmek.
5. **Türkçe NLP entegrasyonu:** Müşteri yorumları / kredi kullanım amacından özellik çıkarımı.

---

## 6. Kaynakça

1. **Zadeh, L. A.** (1965). *Fuzzy sets*. Information and Control, 8(3), 338–353. https://doi.org/10.1016/S0019-9958(65)90241-X
2. **Mamdani, E. H., & Assilian, S.** (1975). *An experiment in linguistic synthesis with a fuzzy logic controller*. International Journal of Man-Machine Studies, 7(1), 1–13.
3. **Ross, T. J.** (2010). *Fuzzy Logic with Engineering Applications* (3rd ed.). John Wiley & Sons.
4. **Şen, Z.** (2009). *Bulanık Mantık İlkeleri ve Modelleme*. Su Vakfı Yayınları, İstanbul.
5. **scikit-fuzzy documentation.** https://pythonhosted.org/scikit-fuzzy/
6. **Streamlit documentation.** https://docs.streamlit.io/
7. **Türkiye Cumhuriyet Merkez Bankası — Findeks Kredi Skoru Bilgilendirme.** https://www.findeks.com/
8. **BDDK — Tüketici Kredileri Yönetmeliği.** Bankacılık Düzenleme ve Denetleme Kurumu, Resmî Gazete.
9. **Jang, J.-S. R.** (1993). *ANFIS: Adaptive-network-based fuzzy inference system*. IEEE Transactions on Systems, Man, and Cybernetics, 23(3), 665–685.
10. **Klir, G. J., & Yuan, B.** (1995). *Fuzzy Sets and Fuzzy Logic: Theory and Applications*. Prentice Hall.

---

*Bu rapor, dersin proje raporu format gereksinimlerini (Giriş & Problem Tanım, Sistem Tasarımı, Uygulama Detayları, Test Sonuçları & Analiz, Sonuç & Değerlendirme, Kaynakça) eksiksiz kapsayacak şekilde hazırlanmıştır.*
