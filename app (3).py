import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="ML Interactive Showcase",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Suntikkan CSS kustom untuk header gradasi dan kartu metrik
st.markdown(
    """
<style>
    .gradient-text {
        background: linear-gradient(90deg, #FF4B4B, #FF914D, #8C52FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.6rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .sub-text {
        color: #555;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# --- 2. HEADER INTERAKTIF ---
st.markdown(
    '<p class="gradient-text">🚀 AI Customer Churn Simulator</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-text">Uji coba model Machine Learning secara real-time dengan'
    " skenario cepat atau atur parameter manual.</p>",
    unsafe_allow_html=True,
)

# --- 3. PRESET SKENARIO SEKALI KLIK (st.pills) ---
st.markdown("#### ⚡ Pilih Skenario Cepat (Preset Data):")
preset = st.pills(
    "Pilih profil pelanggan:",
    options=[
        "🟢 Pelanggan Setia",
        "🟡 Pelanggan Ragu-ragu",
        "🔴 Berisiko Tinggi Churn",
        "🎛️ Atur Manual",
    ],
    default="🟢 Pelanggan Setia",
    label_visibility="collapsed",
)

# Nilai default berdasarkan preset
if preset == "🟢 Pelanggan Setia":
    def_tenure, def_spend, def_freq, def_tier, def_support = (
        36,
        850000,
        12,
        "Gold",
        0,
    )
elif preset == "🟡 Pelanggan Ragu-ragu":
    def_tenure, def_spend, def_freq, def_tier, def_support = (
        10,
        350000,
        4,
        "Silver",
        2,
    )
elif preset == "🔴 Berisiko Tinggi Churn":
    def_tenure, def_spend, def_freq, def_tier, def_support = (
        2,
        120000,
        1,
        "Bronze",
        5,
    )
else:
    def_tenure, def_spend, def_freq, def_tier, def_support = (
        12,
        500000,
        6,
        "Silver",
        1,
    )

st.divider()

# --- 4. TATA LETAK DUA KOLOM UTAMA ---
col_input, col_output = st.columns([1, 1.4], gap="large")

with col_input:
    with st.container(border=True):
        st.subheader("🎛️ Parameter Input Model")

        tenure = st.slider(
            "Lama Berlangganan (Bulan)", 1, 60, def_tenure, help="Fitur Numerik"
        )
        monthly_spend = st.number_input(
            "Rata-rata Belanja Bulanan (Rp)",
            min_value=50000,
            max_value=5000000,
            value=def_spend,
            step=50000,
        )
        freq = st.slider("Frekuensi Transaksi / Bulan", 1, 30, def_freq)

        tier = st.segmented_control(
            "Tingkat Keanggotaan (Kategori)",
            options=["Bronze", "Silver", "Gold", "Platinum"],
            default=def_tier,
        )
        support_calls = st.slider(
            "Keluhan ke Customer Service", 0, 10, def_support
        )

        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button(
            "🔮 Jalankan Prediksi Model", type="primary", use_container_width=True
        )

# --- 5. PROSES PREDIKSI & VISUALISASI ---
with col_output:
    with st.container(border=True):
        st.subheader("📊 Hasil Analisis & Visualisasi")

        # Animasi tahapan proses saat tombol ditekan
        if run_btn:
            with st.status(
                "Menjalankan pipeline Machine Learning...", expanded=True
            ) as status:
                st.write("🔄 Melakukan scaling fitur numerik & encoding kategori...")
                time.sleep(0.4)
                st.write("🧠 Menghitung probabilitas inferensi model...")
                time.sleep(0.4)
                status.update(
                    label="Prediksi Selesai!", state="complete", expanded=False
                )

        # --- GANTI BAGIAN INI DENGAN MODEL ASLIMU (misal: model.predict_proba(X)) ---
        tier_bonus = {
            "Bronze": 0.15,
            "Silver": 0.05,
            "Gold": -0.10,
            "Platinum": -0.20,
        }.get(tier, 0)
        raw_score = (
            0.5
            - (tenure * 0.008)
            - (freq * 0.015)
            + (support_calls * 0.09)
            + tier_bonus
        )
        prob_churn = float(np.clip(raw_score, 0.03, 0.97))
        prob_stay = 1.0 - prob_churn
        # --------------------------------------------------------------------------

        # Efek perayaan jika pelanggan sangat loyal
        if run_btn and prob_stay > 0.85:
            st.balloons()

        # Tab untuk memisahkan visualisasi agar rapi dan interaktif
        tab1, tab2, tab3 = st.tabs([
            "🎯 Skor & Gauge",
            "🕸️ Profil Radar Fitur",
            "💡 Penjelasan Fitur (XAI)",
        ])

        with tab1:
            c1, c2 = st.columns([1.2, 1])
            with c1:
                # Gauge Chart Penuh Warna
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob_churn * 100,
                        number={"suffix": "%", "font": {"size": 36}},
                        title={
                            "text": "Risiko Churn",
                            "font": {"size": 18},
                        },
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#1E1E2F"},
                            "steps": [
                                {"range": [0, 35], "color": "#00CC96"},
                                {"range": [35, 65], "color": "#FFA15A"},
                                {"range": [65, 100], "color": "#EF553B"},
                            ],
                        },
                    )
                )
                fig_gauge.update_layout(
                    height=260, margin=dict(l=20, r=20, t=40, b=10)
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with c2:
                st.markdown("#### Probabilitas Kelas")
                df_prob = pd.DataFrame({
                    "Status": ["Bertahan (Stay)", "Berhenti (Churn)"],
                    "Probabilitas": [prob_stay, prob_churn],
                })
                # Tabel dengan Progress Bar bawaan Streamlit
                st.dataframe(
                    df_prob,
                    column_config={
                        "Status": st.column_config.TextColumn("Kelas Target"),
                        "Probabilitas": st.column_config.ProgressColumn(
                            "Tingkat Keyakinan",
                            format="%.2f",
                            min_value=0,
                            max_value=1,
                        ),
                    },
                    hide_index=True,
                    use_container_width=True,
                )

                if prob_churn > 0.65:
                    st.error(
                        "⚠️ **Rekomendasi:** Segera berikan promo retensi khusus!"
                    )
                elif prob_churn > 0.35:
                    st.warning("⚡ **Rekomendasi:** Pantau aktivitas bulan depan.")
                else:
                    st.success("✅ **Rekomendasi:** Pelanggan dalam kondisi aman.")

        with tab2:
            # Radar Chart membandingkan input pengguna vs rata-rata dataset
            categories = [
                "Lama Langganan",
                "Belanja Bulanan",
                "Frekuensi",
                "Bebas Keluhan",
            ]
            user_norm = [
                tenure / 60,
                monthly_spend / 5000000,
                freq / 30,
                (10 - support_calls) / 10,
            ]
            avg_norm = [0.45, 0.35, 0.40, 0.75]

            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=user_norm,
                    theta=categories,
                    fill="toself",
                    name="Input Saat Ini",
                    line_color="#FF4B4B",
                )
            )
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=avg_norm,
                    theta=categories,
                    fill="toself",
                    name="Rata-rata Pelanggan",
                    line_color="#636EFA",
                )
            )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                height=300,
                margin=dict(l=40, r=40, t=20, b=20),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with tab3:
            # Simulasi grafik kontribusi fitur (seperti SHAP waterfall/bar)
            df_imp = pd.DataFrame({
                "Fitur": [
                    "Keluhan CS",
                    "Lama Langganan",
                    "Frekuensi Belanja",
                    "Tier Member",
                    "Nominal Belanja",
                ],
                "Dampak": [
                    support_calls * 0.09,
                    -tenure * 0.008,
                    -freq * 0.015,
                    tier_bonus,
                    -(monthly_spend / 5000000) * 0.1,
                ],
            }).sort_values("Dampak")

            df_imp["Arah"] = np.where(
                df_imp["Dampak"] > 0, "Meningkatkan Risiko", "Menurunkan Risiko"
            )
            fig_bar = px.bar(
                df_imp,
                x="Dampak",
                y="Fitur",
                color="Arah",
                orientation="h",
                color_discrete_map={
                    "Meningkatkan Risiko": "#EF553B",
                    "Menurunkan Risiko": "#00CC96",
                },
                title="Kontribusi Fitur terhadap Prediksi Ini",
            )
            fig_bar.update_layout(
                height=290, margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
