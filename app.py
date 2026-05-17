"""
Streamlit arayüzü — Banka Kredi Risk Değerlendirme Bulanık Sistemi.

Çalıştırmak için:
    streamlit run app.py
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from fuzzy_controller import (
    TERIM_BASLIK,
    VAR_BASLIK,
    HesapSonucu,
    KrediRiskSistemi,
)

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="Bulanık Kredi Risk Değerlendirme",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_sistem() -> KrediRiskSistemi:
    return KrediRiskSistemi()


# ----------------------------------------------------------------------
# Grafik fonksiyonları
# ----------------------------------------------------------------------
TERM_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
]


def uyelik_grafigi(
    sistem: KrediRiskSistemi,
    var: str,
    mevcut_deger: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    universe = sistem.universe[var]
    for i, (term, mf) in enumerate(sistem.mf[var].items()):
        ax.plot(
            universe,
            mf,
            label=TERIM_BASLIK[var][term],
            color=TERM_COLORS[i % len(TERM_COLORS)],
            linewidth=2,
        )
        ax.fill_between(
            universe, 0, mf, alpha=0.08, color=TERM_COLORS[i % len(TERM_COLORS)]
        )

    ax.axvline(
        mevcut_deger,
        color="red",
        linestyle="--",
        linewidth=1.8,
        label=f"Mevcut: {mevcut_deger:g}",
    )
    ax.set_title(VAR_BASLIK[var], fontsize=12, fontweight="bold")
    ax.set_xlabel(VAR_BASLIK[var])
    ax.set_ylabel("Üyelik Derecesi μ(x)")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    return fig


def cikis_uyelik_grafigi(
    sistem: KrediRiskSistemi,
    sonuc: HesapSonucu,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    universe = sistem.universe["risk"]
    for i, (term, mf) in enumerate(sistem.mf["risk"].items()):
        ax.plot(
            universe,
            mf,
            label=TERIM_BASLIK["risk"][term],
            color=TERM_COLORS[i % len(TERM_COLORS)],
            linewidth=2,
            alpha=0.5,
        )
    ax.axvline(
        sonuc.risk_skoru,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Risk = {sonuc.risk_skoru:.2f}",
    )
    ax.set_title("Çıkış Değişkeni — Risk Skoru", fontsize=12, fontweight="bold")
    ax.set_xlabel("Risk Skoru (%)")
    ax.set_ylabel("Üyelik Derecesi μ(x)")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    return fig


def durulastirma_grafigi(
    sistem: KrediRiskSistemi,
    sonuc: HesapSonucu,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.0))
    universe = sistem.universe["risk"]

    # Tüm üyelik fonksiyonları (soluk arka plan)
    for i, (term, mf) in enumerate(sistem.mf["risk"].items()):
        ax.plot(
            universe,
            mf,
            color=TERM_COLORS[i % len(TERM_COLORS)],
            linewidth=1,
            alpha=0.25,
            linestyle=":",
            label=f"{TERIM_BASLIK['risk'][term]} (μ)",
        )

    # Her terimin ateşleme seviyesine göre kesilmiş (clipped) hali
    for i, (term, firing) in enumerate(sonuc.consequent_firings.items()):
        if firing <= 1e-9:
            continue
        clipped = np.fmin(firing, sistem.mf["risk"][term])
        ax.fill_between(
            universe,
            0,
            clipped,
            alpha=0.25,
            color=TERM_COLORS[i % len(TERM_COLORS)],
            label=f"{TERIM_BASLIK['risk'][term]} kesilmiş (α={firing:.2f})",
        )

    # Birleştirilmiş (agregeli) çıkış kümesi
    ax.plot(
        universe,
        sonuc.aggregated,
        color="black",
        linewidth=2.5,
        label="Agregeli çıkış kümesi",
    )
    ax.fill_between(universe, 0, sonuc.aggregated, color="gray", alpha=0.3)

    # Centroid çizgisi
    ax.axvline(
        sonuc.risk_skoru,
        color="red",
        linestyle="--",
        linewidth=2.5,
        label=f"Centroid = {sonuc.risk_skoru:.2f}",
    )

    ax.set_title(
        "Durulaştırma — Ağırlık Merkezi (Centroid) Yöntemi",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Risk Skoru (%)")
    ax.set_ylabel("Üyelik Derecesi μ(x)")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9, ncol=2)
    fig.tight_layout()
    return fig


def kural_atesleme_grafigi(sonuc: HesapSonucu, max_kural: int = 10) -> plt.Figure:
    """Ateşleyen kuralları yatay çubuk grafikte göster (kural aktivasyonu)."""
    kurallar = sonuc.aktif_kurallar[:max_kural]
    fig, ax = plt.subplots(figsize=(9, max(2.0, 0.45 * len(kurallar) + 0.8)))

    if not kurallar:
        ax.text(
            0.5, 0.5, "Hiçbir kural ateşlemedi",
            ha="center", va="center", transform=ax.transAxes, fontsize=11,
        )
        ax.set_axis_off()
        return fig

    # Sonuç teriminin rengi → çubuk rengi
    risk_terim_renk = {
        "cok_dusuk": "#2ca02c",
        "dusuk": "#9acd32",
        "orta": "#ffd700",
        "yuksek": "#ff8c00",
        "cok_yuksek": "#d62728",
    }

    etiketler = [f"R{k.idx}" for k in kurallar]
    degerler = [k.firing for k in kurallar]
    renkler = [risk_terim_renk.get(k.consequent, "#888888") for k in kurallar]
    y_pos = np.arange(len(kurallar))

    bars = ax.barh(y_pos, degerler, color=renkler, edgecolor="black", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(etiketler)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Ateşleme derecesi (α)")
    ax.set_title(
        f"Kural Aktivasyonları (en yüksek {len(kurallar)} kural)",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.3)

    for bar, deger, kural in zip(bars, degerler, kurallar):
        hedef = TERIM_BASLIK["risk"][kural.consequent]
        ax.text(
            min(deger + 0.02, 0.98),
            bar.get_y() + bar.get_height() / 2,
            f"{deger:.2f} → Risk={hedef}",
            va="center", fontsize=8,
        )

    fig.tight_layout()
    return fig


def gauge_grafigi(risk: float, kategori: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 1.6))

    bantlar = [
        (0, 20, "#2ca02c", "Çok Düşük"),
        (20, 40, "#9acd32", "Düşük"),
        (40, 60, "#ffd700", "Orta"),
        (60, 80, "#ff8c00", "Yüksek"),
        (80, 100, "#d62728", "Çok Yüksek"),
    ]
    for x0, x1, renk, etiket in bantlar:
        ax.axvspan(x0, x1, color=renk, alpha=0.45)
        ax.text(
            (x0 + x1) / 2,
            0.5,
            etiket,
            ha="center",
            va="center",
            fontsize=8,
            color="black",
        )

    # Çizgi sayıya kadar gitmesin — bandın üst sınırında dursun
    ax.vlines(risk, ymin=0, ymax=1.0, color="black", linewidth=3)
    ax.scatter([risk], [0.5], color="black", s=140, zorder=5)
    ax.text(
        risk,
        1.22,
        f"{risk:.1f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="black",
            linewidth=0.8,
        ),
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.65)
    ax.set_yticks([])
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Risk Skoru (%)")
    ax.set_title(f"Sonuç: {kategori}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
def main() -> None:
    sistem = get_sistem()

    st.title(
        ":material/account_balance: Bulanık Mantık ile Banka Kredi Risk Değerlendirme"
    )
    st.caption(
        "Mamdani tipi bulanık çıkarım • 4 giriş • 30 IF-THEN kural • "
        "Centroid durulaştırma"
    )

    # --- Sidebar: giriş değerleri ---
    st.sidebar.header(":material/person: Müşteri Bilgileri")
    st.sidebar.caption(
        "Slider'ları değiştirin — sonuç anlık güncellenir. "
        "Ayrıca 'Hesapla' butonuyla da yenileyebilirsiniz."
    )

    gelir = st.sidebar.slider(
        VAR_BASLIK["gelir"],
        min_value=0,
        max_value=100_000,
        value=35_000,
        step=500,
        format="%d ₺",
    )
    borc_oran = st.sidebar.slider(
        VAR_BASLIK["borc_oran"],
        min_value=0,
        max_value=100,
        value=40,
        step=1,
        format="%d %%",
    )
    kredi_skoru = st.sidebar.slider(
        VAR_BASLIK["kredi_skoru"],
        min_value=0,
        max_value=1_900,
        value=1_400,
        step=10,
    )
    is_suresi = st.sidebar.slider(
        VAR_BASLIK["is_suresi"],
        min_value=0.0,
        max_value=30.0,
        value=5.0,
        step=0.5,
        format="%.1f yıl",
    )

    st.sidebar.divider()
    hesapla = st.sidebar.button(
        "Hesapla",
        type="primary",
        use_container_width=True,
        icon=":material/refresh:",
    )
    st.sidebar.caption(
        f"Son hesaplama: gelir={gelir} ₺, borç oranı={borc_oran}%, "
        f"kredi skoru={kredi_skoru}, iş süresi={is_suresi} yıl"
    )

    if hesapla:
        st.toast("Hesaplama tamamlandı", icon=":material/check_circle:")

    # --- Hesaplama ---
    sonuc = sistem.hesapla(gelir, borc_oran, kredi_skoru, is_suresi)

    # --- Sekmeler ---
    tab_sonuc, tab_uyelik, tab_kurallar = st.tabs(
        [
            ":material/check_circle: Sonuç",
            ":material/bar_chart: Üyelik Fonksiyonları",
            ":material/menu_book: Aktif Kurallar & Durulaştırma",
        ]
    )

    # ===== SONUÇ SEKMESİ =====
    with tab_sonuc:
        col1, col2, col3 = st.columns(3)
        col1.metric("Risk Skoru", f"{sonuc.risk_skoru:.2f} / 100")
        col2.metric("Kategori", sonuc.kategori)
        col3.metric("Aktif Kural", f"{len(sonuc.aktif_kurallar)} / 30")

        if sonuc.risk_skoru < 40:
            st.success(f"**Karar:** {sonuc.karar}")
        elif sonuc.risk_skoru < 60:
            st.warning(f"**Karar:** {sonuc.karar}")
        elif sonuc.risk_skoru < 80:
            st.warning(f"**Karar:** {sonuc.karar}")
        else:
            st.error(f"**Karar:** {sonuc.karar}")

        st.pyplot(gauge_grafigi(sonuc.risk_skoru, sonuc.kategori))

        st.subheader(
            ":material/assignment: Girişlerin Bulanıklaştırma Tablosu"
        )
        with st.expander("Her giriş için terim üyelik dereceleri", expanded=False):
            for var in ("gelir", "borc_oran", "kredi_skoru", "is_suresi"):
                degrees = sonuc.memberships[var]
                aktif_terimler = [
                    (TERIM_BASLIK[var][t], v)
                    for t, v in degrees.items()
                    if v > 1e-6
                ]
                if aktif_terimler:
                    parts = ", ".join(
                        f"**{name}** = {val:.3f}" for name, val in aktif_terimler
                    )
                    st.markdown(f"- **{VAR_BASLIK[var]}** → {parts}")
                else:
                    st.markdown(
                        f"- **{VAR_BASLIK[var]}** → (hiçbir terim aktif değil)"
                    )

    # ===== ÜYELİK FONKSİYONLARI SEKMESİ =====
    with tab_uyelik:
        st.markdown(
            "Her grafik, ilgili değişkenin tüm dilsel terimlerini "
            "(üyelik fonksiyonlarını) gösterir. **Kırmızı kesik çizgi** "
            "mevcut giriş değerini işaretler."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(uyelik_grafigi(sistem, "gelir", gelir))
            st.pyplot(uyelik_grafigi(sistem, "kredi_skoru", kredi_skoru))
        with c2:
            st.pyplot(uyelik_grafigi(sistem, "borc_oran", borc_oran))
            st.pyplot(uyelik_grafigi(sistem, "is_suresi", is_suresi))

        st.divider()
        st.pyplot(cikis_uyelik_grafigi(sistem, sonuc))

    # ===== AKTİF KURALLAR & DURULAŞTIRMA SEKMESİ =====
    with tab_kurallar:
        st.subheader(
            f":material/local_fire_department: Aktif Kurallar "
            f"({len(sonuc.aktif_kurallar)} adet)"
        )
        st.caption(
            "Ateşleme derecesine göre azalan sırada listelenmiştir. "
            "Kural ateşlemesi, antecedent terimlerinin üyelik derecelerinin "
            "**minimum** değeridir (AND için min t-normu)."
        )
        if not sonuc.aktif_kurallar:
            st.info("Hiçbir kural ateşlemedi — sistem varsayılan değer üretti.")
        else:
            st.pyplot(kural_atesleme_grafigi(sonuc))
            with st.expander("Kuralların tam metni (sırala: ateşleme ↓)"):
                for kural in sonuc.aktif_kurallar:
                    st.markdown(f"- {kural.metin()}")
                    st.progress(min(1.0, max(0.0, kural.firing)))

        st.divider()
        st.subheader(":material/balance: Durulaştırma — Centroid Yöntemi")
        st.markdown(
            "Aktif kuralların ürettiği çıkış kümeleri **max** ile birleştirilir, "
            "ardından **ağırlık merkezi (centroid)** formülüyle keskin (crisp) "
            "risk skoru elde edilir:"
        )
        st.latex(
            r"\text{risk}^{*} = "
            r"\frac{\int \mu_{\text{agg}}(x)\cdot x\, dx}"
            r"{\int \mu_{\text{agg}}(x)\, dx}"
        )
        st.pyplot(durulastirma_grafigi(sistem, sonuc))


if __name__ == "__main__":
    main()
