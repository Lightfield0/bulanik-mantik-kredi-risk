"""
Bulanık Mantık Dönem Projesi — Banka Kredi Risk Değerlendirme Sistemi

Mamdani tipi bulanık çıkarım kullanır:
    1. Bulanıklaştırma (fuzzification) — fuzz.interp_membership
    2. Kural değerlendirme (AND için min t-norm)
    3. Çıkış kümesi agregasyonu (max s-norm)
    4. Durulaştırma (centroid / ağırlık merkezi) — fuzz.defuzz
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skfuzzy as fuzz


VAR_BASLIK = {
    "gelir": "Aylık Gelir (TL)",
    "borc_oran": "Borç / Gelir Oranı (%)",
    "kredi_skoru": "Kredi Skoru (Findeks)",
    "is_suresi": "İş Süresi (Yıl)",
    "risk": "Risk Skoru (%)",
}

TERIM_BASLIK = {
    "gelir": {
        "dusuk": "Düşük",
        "orta": "Orta",
        "yuksek": "Yüksek",
        "cok_yuksek": "Çok Yüksek",
    },
    "borc_oran": {
        "dusuk": "Düşük",
        "orta": "Orta",
        "yuksek": "Yüksek",
    },
    "kredi_skoru": {
        "cok_dusuk": "Çok Düşük",
        "dusuk": "Düşük",
        "orta": "Orta",
        "iyi": "İyi",
        "cok_iyi": "Çok İyi",
    },
    "is_suresi": {
        "kisa": "Kısa",
        "orta": "Orta",
        "uzun": "Uzun",
    },
    "risk": {
        "cok_dusuk": "Çok Düşük",
        "dusuk": "Düşük",
        "orta": "Orta",
        "yuksek": "Yüksek",
        "cok_yuksek": "Çok Yüksek",
    },
}


@dataclass
class AktifKural:
    idx: int
    antecedents: list[tuple[str, str]]
    consequent: str
    firing: float

    def metin(self) -> str:
        parts = [
            f"{VAR_BASLIK[v]} = {TERIM_BASLIK[v][t]}" for v, t in self.antecedents
        ]
        return (
            f"R{self.idx}: EĞER {' VE '.join(parts)} "
            f"İSE {VAR_BASLIK['risk']} = {TERIM_BASLIK['risk'][self.consequent]} "
            f"(ateşleme: {self.firing:.3f})"
        )


@dataclass
class HesapSonucu:
    risk_skoru: float
    kategori: str
    karar: str
    aktif_kurallar: list[AktifKural]
    aggregated: np.ndarray
    consequent_firings: dict[str, float]
    memberships: dict[str, dict[str, float]]


class KrediRiskSistemi:
    """Banka kredi risk değerlendirme için Mamdani bulanık kontrolcüsü."""

    def __init__(self) -> None:
        self.universe = {
            "gelir": np.arange(0, 100_001, 100, dtype=float),
            "borc_oran": np.arange(0, 101, 1, dtype=float),
            "kredi_skoru": np.arange(0, 1901, 5, dtype=float),
            "is_suresi": np.arange(0, 30.5, 0.5, dtype=float),
            "risk": np.arange(0, 100.5, 0.5, dtype=float),
        }
        self.mf = self._uyelik_fonksiyonlari()
        self.kural_tabani = self._kural_tabani()

    # ------------------------------------------------------------------
    # Üyelik fonksiyonları
    # ------------------------------------------------------------------
    def _uyelik_fonksiyonlari(self) -> dict[str, dict[str, np.ndarray]]:
        u = self.universe
        return {
            "gelir": {
                "dusuk": fuzz.trapmf(u["gelir"], [0, 0, 5_000, 15_000]),
                "orta": fuzz.trimf(u["gelir"], [10_000, 25_000, 40_000]),
                "yuksek": fuzz.trimf(u["gelir"], [30_000, 50_000, 70_000]),
                "cok_yuksek": fuzz.trapmf(
                    u["gelir"], [60_000, 80_000, 100_000, 100_000]
                ),
            },
            "borc_oran": {
                "dusuk": fuzz.trapmf(u["borc_oran"], [0, 0, 15, 35]),
                "orta": fuzz.trimf(u["borc_oran"], [25, 50, 75]),
                "yuksek": fuzz.trapmf(u["borc_oran"], [60, 80, 100, 100]),
            },
            "kredi_skoru": {
                "cok_dusuk": fuzz.trapmf(u["kredi_skoru"], [0, 0, 400, 700]),
                "dusuk": fuzz.trimf(u["kredi_skoru"], [600, 900, 1_100]),
                "orta": fuzz.trimf(u["kredi_skoru"], [1_000, 1_300, 1_500]),
                "iyi": fuzz.trimf(u["kredi_skoru"], [1_400, 1_600, 1_750]),
                "cok_iyi": fuzz.trapmf(
                    u["kredi_skoru"], [1_700, 1_850, 1_900, 1_900]
                ),
            },
            "is_suresi": {
                "kisa": fuzz.trapmf(u["is_suresi"], [0, 0, 1, 4]),
                "orta": fuzz.trimf(u["is_suresi"], [2, 7, 14]),
                "uzun": fuzz.trapmf(u["is_suresi"], [10, 18, 30, 30]),
            },
            "risk": {
                "cok_dusuk": fuzz.trapmf(u["risk"], [0, 0, 10, 25]),
                "dusuk": fuzz.trimf(u["risk"], [15, 30, 45]),
                "orta": fuzz.trimf(u["risk"], [35, 50, 65]),
                "yuksek": fuzz.trimf(u["risk"], [55, 70, 85]),
                "cok_yuksek": fuzz.trapmf(u["risk"], [75, 90, 100, 100]),
            },
        }

    # ------------------------------------------------------------------
    # Kural tabanı — 30 IF-THEN kuralı (ödev şartı: en az 15)
    # ------------------------------------------------------------------
    def _kural_tabani(self) -> list[tuple[list[tuple[str, str]], str]]:
        return [
            # --- ÇOK DÜŞÜK RİSK ---
            ([("gelir", "cok_yuksek"), ("borc_oran", "dusuk"), ("kredi_skoru", "cok_iyi")], "cok_dusuk"),
            ([("kredi_skoru", "cok_iyi"), ("borc_oran", "dusuk"), ("gelir", "yuksek")], "cok_dusuk"),
            ([("gelir", "orta"), ("kredi_skoru", "cok_iyi"), ("is_suresi", "uzun")], "cok_dusuk"),
            # --- DÜŞÜK RİSK ---
            ([("gelir", "yuksek"), ("borc_oran", "dusuk"), ("kredi_skoru", "iyi")], "dusuk"),
            ([("gelir", "orta"), ("borc_oran", "dusuk"), ("kredi_skoru", "iyi")], "dusuk"),
            ([("gelir", "cok_yuksek"), ("kredi_skoru", "iyi")], "dusuk"),
            ([("gelir", "cok_yuksek"), ("kredi_skoru", "orta")], "dusuk"),
            ([("is_suresi", "uzun"), ("gelir", "yuksek"), ("kredi_skoru", "iyi")], "dusuk"),
            ([("gelir", "yuksek"), ("borc_oran", "orta"), ("kredi_skoru", "iyi")], "dusuk"),
            ([("is_suresi", "uzun"), ("borc_oran", "dusuk"), ("kredi_skoru", "iyi")], "dusuk"),
            ([("gelir", "orta"), ("borc_oran", "orta"), ("kredi_skoru", "iyi")], "dusuk"),
            ([("gelir", "dusuk"), ("kredi_skoru", "cok_iyi"), ("borc_oran", "dusuk")], "dusuk"),
            ([("borc_oran", "dusuk"), ("kredi_skoru", "iyi"), ("is_suresi", "orta")], "dusuk"),
            # --- ORTA RİSK ---
            ([("gelir", "orta"), ("borc_oran", "orta"), ("kredi_skoru", "orta")], "orta"),
            ([("is_suresi", "orta"), ("gelir", "orta"), ("kredi_skoru", "orta")], "orta"),
            ([("gelir", "cok_yuksek"), ("borc_oran", "yuksek")], "orta"),
            ([("gelir", "dusuk"), ("kredi_skoru", "iyi"), ("is_suresi", "uzun")], "orta"),
            ([("gelir", "yuksek"), ("borc_oran", "orta"), ("kredi_skoru", "orta")], "orta"),
            ([("gelir", "orta"), ("kredi_skoru", "iyi"), ("is_suresi", "kisa")], "orta"),
            ([("gelir", "orta"), ("borc_oran", "yuksek"), ("kredi_skoru", "iyi")], "orta"),
            # --- YÜKSEK RİSK ---
            ([("is_suresi", "kisa"), ("gelir", "dusuk")], "yuksek"),
            ([("kredi_skoru", "orta"), ("borc_oran", "yuksek"), ("gelir", "dusuk")], "yuksek"),
            ([("gelir", "yuksek"), ("kredi_skoru", "dusuk")], "yuksek"),
            ([("gelir", "cok_yuksek"), ("kredi_skoru", "cok_dusuk")], "yuksek"),
            ([("gelir", "orta"), ("borc_oran", "yuksek"), ("kredi_skoru", "dusuk")], "yuksek"),
            ([("gelir", "dusuk"), ("kredi_skoru", "orta"), ("is_suresi", "kisa")], "yuksek"),
            # --- ÇOK YÜKSEK RİSK ---
            ([("gelir", "dusuk"), ("borc_oran", "yuksek")], "cok_yuksek"),
            ([("kredi_skoru", "cok_dusuk")], "cok_yuksek"),
            ([("borc_oran", "yuksek"), ("kredi_skoru", "dusuk")], "cok_yuksek"),
            ([("gelir", "dusuk"), ("kredi_skoru", "dusuk"), ("is_suresi", "kisa")], "cok_yuksek"),
        ]

    # ------------------------------------------------------------------
    # Ana hesaplama
    # ------------------------------------------------------------------
    def hesapla(
        self,
        gelir: float,
        borc_oran: float,
        kredi_skoru: float,
        is_suresi: float,
    ) -> HesapSonucu:
        inputs = {
            "gelir": float(gelir),
            "borc_oran": float(borc_oran),
            "kredi_skoru": float(kredi_skoru),
            "is_suresi": float(is_suresi),
        }

        # 1) Bulanıklaştırma — her giriş değeri için her terimde üyelik derecesi
        memberships: dict[str, dict[str, float]] = {}
        for var, val in inputs.items():
            memberships[var] = {
                term: float(
                    fuzz.interp_membership(self.universe[var], mf, val)
                )
                for term, mf in self.mf[var].items()
            }

        # 2) Kural değerlendirme — AND için min t-normu
        aktif: list[AktifKural] = []
        consequent_firings: dict[str, float] = {
            term: 0.0 for term in self.mf["risk"]
        }
        for i, (antecedents, conseq) in enumerate(self.kural_tabani, start=1):
            firing = min(memberships[v][t] for v, t in antecedents)
            if firing > 1e-9:
                aktif.append(
                    AktifKural(
                        idx=i,
                        antecedents=antecedents,
                        consequent=conseq,
                        firing=firing,
                    )
                )
            if firing > consequent_firings[conseq]:
                consequent_firings[conseq] = firing

        # 3) Agregasyon — her çıkış teriminin üyelik fonksiyonu, ateşleme
        #    seviyesine göre tepeden kesilir (clip / min), sonra max ile birleşir
        agg = np.zeros_like(self.universe["risk"], dtype=float)
        for term, firing in consequent_firings.items():
            clipped = np.fmin(firing, self.mf["risk"][term])
            agg = np.fmax(agg, clipped)

        # 4) Durulaştırma — centroid (ağırlık merkezi)
        if agg.sum() < 1e-9:
            # Hiçbir kural ateşlemediyse evrensel ortayı döndür (uç durum)
            risk_skoru = 50.0
        else:
            risk_skoru = float(fuzz.defuzz(self.universe["risk"], agg, "centroid"))

        aktif.sort(key=lambda k: k.firing, reverse=True)

        return HesapSonucu(
            risk_skoru=risk_skoru,
            kategori=self._kategori(risk_skoru),
            karar=self._karar(risk_skoru),
            aktif_kurallar=aktif,
            aggregated=agg,
            consequent_firings=consequent_firings,
            memberships=memberships,
        )

    # ------------------------------------------------------------------
    # Sonuç yorumlama
    # ------------------------------------------------------------------
    @staticmethod
    def _kategori(risk: float) -> str:
        if risk < 20:
            return "Çok Düşük Risk"
        if risk < 40:
            return "Düşük Risk"
        if risk < 60:
            return "Orta Risk"
        if risk < 80:
            return "Yüksek Risk"
        return "Çok Yüksek Risk"

    @staticmethod
    def _karar(risk: float) -> str:
        if risk < 20:
            return "ONAY — Standart faiz, hızlı süreç"
        if risk < 40:
            return "ONAY — Düşük faizli kredi"
        if risk < 60:
            return "KOŞULLU ONAY — Yüksek faizli kredi"
        if risk < 80:
            return "ŞARTLI — Teminat / kefil talep et"
        return "RED — Kredi başvurusu reddedildi"


if __name__ == "__main__":
    # Basit duman testi
    sistem = KrediRiskSistemi()
    sonuc = sistem.hesapla(
        gelir=45_000, borc_oran=20, kredi_skoru=1_650, is_suresi=8
    )
    print(f"Risk skoru: {sonuc.risk_skoru:.2f}")
    print(f"Kategori : {sonuc.kategori}")
    print(f"Karar    : {sonuc.karar}")
    print(f"Aktif kural sayısı: {len(sonuc.aktif_kurallar)}")
    for kural in sonuc.aktif_kurallar[:5]:
        print(" -", kural.metin())
