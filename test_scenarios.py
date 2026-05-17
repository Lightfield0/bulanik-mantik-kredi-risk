"""
Test senaryoları — Banka Kredi Risk Değerlendirme bulanık sistemi.

Çalıştırmak için:
    python test_scenarios.py

Çıktı: terminal tablosu + 'test_sonuclari.csv' dosyası.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from fuzzy_controller import KrediRiskSistemi

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False


SENARYOLAR = [
    {
        "ad": "İdeal müşteri",
        "aciklama": "Yüksek gelir, temiz sicil, uzun iş geçmişi",
        "gelir": 80_000,
        "borc_oran": 10,
        "kredi_skoru": 1_850,
        "is_suresi": 15,
        "beklenen_kategori": "Çok Düşük Risk",
    },
    {
        "ad": "Yüksek riskli müşteri",
        "aciklama": "Düşük gelir, yüksek borç, kötü sicil, yeni iş",
        "gelir": 8_000,
        "borc_oran": 85,
        "kredi_skoru": 350,
        "is_suresi": 1,
        "beklenen_kategori": "Çok Yüksek Risk",
    },
    {
        "ad": "Genç çalışan",
        "aciklama": "Orta gelir, orta borç, iyi sicil, kısa iş",
        "gelir": 25_000,
        "borc_oran": 45,
        "kredi_skoru": 1_550,
        "is_suresi": 2,
        "beklenen_kategori": "Düşük Risk",
    },
    {
        "ad": "Yüksek gelir / kötü sicil",
        "aciklama": "Kredi skorunun ağırlığını test eder",
        "gelir": 70_000,
        "borc_oran": 30,
        "kredi_skoru": 600,
        "is_suresi": 10,
        "beklenen_kategori": "Yüksek Risk",
    },
    {
        "ad": "Düşük gelir / temiz sicil",
        "aciklama": "Düşük gelire rağmen güvenilir profil",
        "gelir": 9_000,
        "borc_oran": 20,
        "kredi_skoru": 1_750,
        "is_suresi": 20,
        "beklenen_kategori": "Düşük Risk",
    },
    {
        "ad": "Sınır vakası",
        "aciklama": "Tüm değerler evrenin ortasında",
        "gelir": 35_000,
        "borc_oran": 50,
        "kredi_skoru": 1_300,
        "is_suresi": 8,
        "beklenen_kategori": "Orta Risk",
    },
]


def _grafik_kaydet(df: pd.DataFrame, yol: str = "test_sonuclari.png") -> None:
    """Senaryo sonuçlarını renk kodlu bar chart olarak kaydeder."""
    bant_renkleri = [
        (0, 20, "#2ca02c"),
        (20, 40, "#9acd32"),
        (40, 60, "#ffd700"),
        (60, 80, "#ff8c00"),
        (80, 100, "#d62728"),
    ]

    def bar_rengi(risk: float) -> str:
        for a, b, c in bant_renkleri:
            if a <= risk < b:
                return c
        return bant_renkleri[-1][2]

    fig, ax = plt.subplots(figsize=(11, 5))
    for a, b, c in bant_renkleri:
        ax.axhspan(a, b, color=c, alpha=0.12)

    x = range(len(df))
    riskler = df["Risk"].tolist()
    renkler = [bar_rengi(r) for r in riskler]
    bars = ax.bar(x, riskler, color=renkler, edgecolor="black", linewidth=0.8)

    for bar, deger, kategori in zip(bars, riskler, df["Kategori"].tolist()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            deger + 1.5,
            f"{deger:.1f}\n{kategori}",
            ha="center", va="bottom", fontsize=8, fontweight="bold",
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["Senaryo"].tolist(), rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Risk Skoru (%)")
    ax.set_title(
        "Senaryo Test Sonuçları — Bulanık Kredi Risk Değerlendirme",
        fontsize=13, fontweight="bold",
    )
    ax.grid(True, axis="y", alpha=0.3)

    # Karar bantları efsanesi
    bant_etiketleri = ["Çok Düşük", "Düşük", "Orta", "Yüksek", "Çok Yüksek"]
    for (a, b, c), etiket in zip(bant_renkleri, bant_etiketleri):
        ax.text(
            len(df) - 0.4, (a + b) / 2, etiket,
            ha="left", va="center", fontsize=8, alpha=0.6,
        )

    fig.tight_layout()
    fig.savefig(yol, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    sistem = KrediRiskSistemi()
    satirlar = []
    for s in SENARYOLAR:
        sonuc = sistem.hesapla(
            gelir=s["gelir"],
            borc_oran=s["borc_oran"],
            kredi_skoru=s["kredi_skoru"],
            is_suresi=s["is_suresi"],
        )
        satirlar.append(
            {
                "Senaryo": s["ad"],
                "Gelir": s["gelir"],
                "Borç %": s["borc_oran"],
                "Skor": s["kredi_skoru"],
                "İş (yıl)": s["is_suresi"],
                "Risk": round(sonuc.risk_skoru, 2),
                "Kategori": sonuc.kategori,
                "Karar": sonuc.karar,
                "Beklenen": s["beklenen_kategori"],
                "Eşleşti?": "BAŞARILI" if sonuc.kategori == s["beklenen_kategori"] else "HATALI",
                "Aktif kural": len(sonuc.aktif_kurallar),
            }
        )

    df = pd.DataFrame(satirlar)
    print("\n" + "=" * 100)
    print(" BULANIK KREDİ RİSK DEĞERLENDİRME — SENARYO TESTLERİ ".center(100, "="))
    print("=" * 100 + "\n")
    print(df.to_string(index=False))
    print()

    basari = (df["Eşleşti?"] == "BAŞARILI").sum()
    print(f"Beklenen kategoriyle eşleşen senaryo: {basari}/{len(df)}")
    print()

    csv_yolu = "test_sonuclari.csv"
    df.to_csv(csv_yolu, index=False, encoding="utf-8-sig")
    print(f"Sonuçlar '{csv_yolu}' dosyasına kaydedildi.")

    _grafik_kaydet(df)
    print("Grafik 'test_sonuclari.png' dosyasına kaydedildi.")

    # Her senaryo için en güçlü 3 aktif kuralı da göster
    print("\n" + "-" * 100)
    print(" Her senaryoda en yüksek ateşlemeli 3 kural ".center(100, "-"))
    print("-" * 100)
    for s in SENARYOLAR:
        sonuc = sistem.hesapla(
            gelir=s["gelir"],
            borc_oran=s["borc_oran"],
            kredi_skoru=s["kredi_skoru"],
            is_suresi=s["is_suresi"],
        )
        print(f"\n>> {s['ad']}  (risk={sonuc.risk_skoru:.2f}, {sonuc.kategori})")
        for kural in sonuc.aktif_kurallar[:3]:
            print(f"    {kural.metin()}")


if __name__ == "__main__":
    main()
