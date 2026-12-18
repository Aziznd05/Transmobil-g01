from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from transmobil.conformal.aci import AdaptiveConformalCQR
from transmobil.metrics.interval_metrics import (
    coverage,
    mean_width,
    pinball_loss,
    winkler_score,
)

# ---------------------------------------------------------------------------
# Configuration & style
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TransMobil SA — Prédiction Conforme",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main { background-color: #0e1117; }
    .hero-box {
        background: linear-gradient(135deg, #102542 0%, #1b3b6f 55%, #0f766e 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.35);
    }
    .hero-box h1 { margin: 0; font-size: 1.9rem; font-weight: 700; }
    .hero-box p { margin: 0.35rem 0 0 0; opacity: 0.88; font-size: 0.98rem; }
    .kpi-card {
        background: #161b22;
        border: 1px solid #2d3748;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    }
    .kpi-label { color: #94a3b8; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-value { color: #f8fafc; font-size: 1.7rem; font-weight: 700; margin-top: 0.2rem; }
    .kpi-sub   { color: #22d3ee; font-size: 0.85rem; margin-top: 0.15rem; }
    .good { color: #34d399 !important; }
    .warn { color: #fbbf24 !important; }
    .bad  { color: #f87171 !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def find_project_file(rel_path: str) -> Path | None:
    candidates = [
        Path(rel_path),
        Path("transmobil-g01") / rel_path,
        Path(__file__).resolve().parents[3] / rel_path,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


@st.cache_data
def load_predictions() -> pd.DataFrame | None:
    p = find_project_file("predictions.csv")
    if p is None:
        return None
    return pd.read_csv(p)


@st.cache_data
def load_aci_replay() -> pd.DataFrame | None:
    p = find_project_file("logs/aci_replay.csv")
    if p is None:
        return None
    return pd.read_csv(p)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>TransMobil SA — Prédiction Conforme & Fiabilité</h1>
        <p>Intervalles de prédiction à 90 % · CQR · Mondrian · ACI · Suivi de couverture en temps réel</p>
    </div>
    """,
    unsafe_allow_html=True,
)

pred_df = load_predictions()
aci_df = load_aci_replay()

if pred_df is None:
    st.error("Impossible de trouver `predictions.csv`. Lance d'abord `python -m transmobil.conformal.evaluate_cqr`.")
    st.stop()

# S'assurer des colonnes minimales
if "lower" not in pred_df.columns or "upper" not in pred_df.columns:
    st.error("`predictions.csv` doit contenir les colonnes `lower` et `upper`.")
    st.stop()

if "duration_min" not in pred_df.columns:
    st.error("`predictions.csv` doit contenir la colonne `duration_min`.")
    st.stop()

y_true = pred_df["duration_min"].to_numpy(dtype=float)
lower = pred_df["lower"].to_numpy(dtype=float)
upper = pred_df["upper"].to_numpy(dtype=float)

cov = coverage(y_true, lower, upper)
width = mean_width(lower, upper)
winkler = winkler_score(y_true, lower, upper, alpha=0.1)

# ---------------------------------------------------------------------------
# KPI Row
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)

cov_class = "good" if 0.85 <= cov <= 0.95 else "warn"
k1.markdown(
    f"""
    <div class="kpi-card">
        <div class="kpi-label">Couverture empirique</div>
        <div class="kpi-value {cov_class}">{cov:.2%}</div>
        <div class="kpi-sub">Cible : 90.0 %</div>
    </div>
    """,
    unsafe_allow_html=True,
)
k2.markdown(
    f"""
    <div class="kpi-card">
        <div class="kpi-label">Largeur moyenne</div>
        <div class="kpi-value">{width:.2f} min</div>
        <div class="kpi-sub">Intervalle à 90 %</div>
    </div>
    """,
    unsafe_allow_html=True,
)
k3.markdown(
    f"""
    <div class="kpi-card">
        <div class="kpi-label">Winkler score</div>
        <div class="kpi-value">{winkler:.2f}</div>
        <div class="kpi-sub">Plus bas = meilleur</div>
    </div>
    """,
    unsafe_allow_html=True,
)
k4.markdown(
    f"""
    <div class="kpi-card">
        <div class="kpi-label">Trajets évalués</div>
        <div class="kpi-value">{len(pred_df):,}</div>
        <div class="kpi-sub">Jeu de validation</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Vue globale & Segments",
        "Simulateur de trajet",
        "ACI & Feedback",
        "Assistant TransMobil",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1 : Global + segments
# ---------------------------------------------------------------------------
with tab1:
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Distribution de la largeur des intervalles")
        fig_w = px.histogram(
            pred_df,
            x="width" if "width" in pred_df.columns else (pred_df["upper"] - pred_df["lower"]),
            nbins=40,
            color_discrete_sequence=["#22d3ee"],
            labels={"x": "Largeur (min)", "count": "Nombre"},
        )
        fig_w.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_w, use_container_width=True)

    with c_right:
        st.subheader("Couverture par mode")
        if "mode" in pred_df.columns:
            seg = (
                pred_df.groupby("mode", as_index=False)
                .apply(
                    lambda g: pd.Series(
                        {
                            "n": len(g),
                            "couverture": coverage(
                                g["duration_min"], g["lower"], g["upper"]
                            ),
                            "largeur_moy": mean_width(g["lower"], g["upper"]),
                        }
                    )
                )
            )
            fig_m = px.bar(
                seg,
                x="mode",
                y="couverture",
                color="mode",
                text=seg["couverture"].map(lambda v: f"{v:.1%}"),
                color_discrete_sequence=["#34d399", "#38bdf8", "#a78bfa", "#f472b6"],
            )
            fig_m.add_hline(
                y=0.90,
                line_dash="dash",
                line_color="#fbbf24",
                annotation_text="Cible 90 %",
            )
            fig_m.update_yaxes(range=[0.5, 1.05], tickformat=".0%")
            fig_m.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                showlegend=False,
                margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig_m, use_container_width=True)
        else:
            st.info("Colonne `mode` absente de `predictions.csv`.")

    st.subheader("Couverture conditionnelle détaillée par segment")
    seg_cols = [
        c
        for c in ["mode", "is_peak", "weather_group"]
        if c in pred_df.columns
    ]
    if seg_cols:
        rows = []
        for keys, g in pred_df.groupby(seg_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(seg_cols, keys))
            row["n"] = len(g)
            row["couverture"] = coverage(g["duration_min"], g["lower"], g["upper"])
            row["largeur_moy"] = mean_width(g["lower"], g["upper"])
            row["winkler"] = winkler_score(g["duration_min"], g["lower"], g["upper"])
            rows.append(row)
        table = pd.DataFrame(rows).sort_values("n", ascending=False)
        st.dataframe(
            table.style.format(
                {
                    "couverture": "{:.2%}",
                    "largeur_moy": "{:.2f}",
                    "winkler": "{:.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Aucune colonne de segmentation (`mode`, `is_peak`, `weather_group`) disponible.")

# ---------------------------------------------------------------------------
# TAB 2 : Simulateur de trajet
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Simulateur interactif d'intervalle de durée")
    st.caption("Estime une durée de trajet et son intervalle à 90 % à partir du jeu de validation et de l'ACI.")

    col1, col2, col3 = st.columns(3)
    with col1:
        if "mode" in pred_df.columns:
            mode_sel = st.selectbox("Mode de transport", sorted(pred_df["mode"].dropna().unique()))
        else:
            mode_sel = None
    with col2:
        if "is_peak" in pred_df.columns:
            peak_sel = st.selectbox("Heure de pointe", sorted(pred_df["is_peak"].dropna().unique()))
        else:
            peak_sel = None
    with col3:
        if "weather_group" in pred_df.columns:
            weather_sel = st.selectbox(
                "Météo", sorted(pred_df["weather_group"].dropna().unique())
            )
        else:
            weather_sel = None

    mask = pd.Series(True, index=pred_df.index)
    if mode_sel is not None:
        mask &= pred_df["mode"] == mode_sel
    if peak_sel is not None:
        mask &= pred_df["is_peak"] == peak_sel
    if weather_sel is not None:
        mask &= pred_df["weather_group"] == weather_sel

    sub = pred_df[mask]
    if sub.empty:
        st.warning("Aucun trajet ne correspond à ce segment. Élargis les filtres.")
    else:
        med_dur = float(sub["duration_min"].median())
        lo_est = float(sub["lower"].median())
        hi_est = float(sub["upper"].median())
        cov_seg = coverage(sub["duration_min"], sub["lower"], sub["upper"])

        s1, s2, s3 = st.columns(3)
        s1.metric("Durée médiane observée", f"{med_dur:.1f} min", f"n = {len(sub)}")
        s2.metric("Intervalle médian à 90 %", f"[{lo_est:.1f}, {hi_est:.1f}] min")
        s3.metric("Couverture du segment", f"{cov_seg:.2%}")

        # Jauge visuelle
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=cov_seg * 100,
                number={"suffix": " %"},
                title={"text": "Couverture du segment sélectionné"},
                gauge={
                    "axis": {"range": [50, 100]},
                    "bar": {"color": "#22d3ee"},
                    "steps": [
                        {"range": [50, 85], "color": "#7f1d1d"},
                        {"range": [85, 95], "color": "#064e3b"},
                        {"range": [95, 100], "color": "#78350f"},
                    ],
                    "threshold": {
                        "line": {"color": "#fbbf24", "width": 3},
                        "thickness": 0.8,
                        "value": 90,
                    },
                },
            )
        )
        fig_g.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            height=300,
        )
        st.plotly_chart(fig_g, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3 : ACI & Feedback
# ---------------------------------------------------------------------------
with tab3:
    if aci_df is None:
        st.warning("`logs/aci_replay.csv` introuvable. Lance `python scripts/replay_aci.py`.")
    else:
        st.subheader("Évolution de la couverture glissante & de alpha_t")
        fig_aci = go.Figure()
        fig_aci.add_trace(
            go.Scatter(
                x=aci_df["t"],
                y=aci_df["rolling_cov_200"],
                mode="lines",
                name="Couverture glissante (fenêtre 200)",
                line=dict(color="#34d399", width=2.5),
            )
        )
        fig_aci.add_hline(
            y=0.90,
            line_dash="dash",
            line_color="#fbbf24",
            annotation_text="Cible 90 %",
        )
        fig_aci.update_yaxes(title="Couverture", tickformat=".0%", range=[0.5, 1.02])
        fig_aci.update_xaxes(title="Temps (t)")
        fig_aci.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            height=360,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_aci, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_alpha = px.line(
                aci_df,
                x="t",
                y="alpha_t",
                title="Adaptation de alpha_t (taux de non-couverture)",
                color_discrete_sequence=["#a78bfa"],
            )
            fig_alpha.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=300,
            )
            st.plotly_chart(fig_alpha, use_container_width=True)
        with c2:
            fig_q = px.line(
                aci_df,
                x="t",
                y="qhat",
                title="Évolution de qhat (élargissement conforme)",
                color_discrete_sequence=["#38bdf8"],
            )
            fig_q.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=300,
            )
            st.plotly_chart(fig_q, use_container_width=True)

        # Simulation interactive d'un retour /feedback
        st.subheader("Simuler un retour utilisateur (/feedback)")
        f1, f2, f3 = st.columns(3)
        y_sim = f1.number_input("Durée réelle observée (min)", min_value=1.0, value=35.0, step=1.0)
        lo_sim = f2.number_input("Borne basse prédite", min_value=0.0, value=25.0, step=1.0)
        hi_sim = f3.number_input("Borne haute prédite", min_value=0.0, value=45.0, step=1.0)

        if st.button("Envoyer le feedback à l'ACI"):
            aci_sim = AdaptiveConformalCQR(alpha_target=0.1, gamma=0.02)
            aci_sim.fit(aci_df["qhat"].dropna().to_numpy(dtype=float))
            aci_sim.alpha_t_ = float(aci_df["alpha_t"].iloc[-1])
            res = aci_sim.update(
                y_true=np.array([y_sim]),
                lower=np.array([lo_sim]),
                upper=np.array([hi_sim]),
            )
            st.success(
                f"Feedback pris en compte — couverture batch : {res['batch_coverage']:.0%} · "
                f"nouvel alpha_t : {res['alpha_t']:.4f} · qhat : {res['qhat']:.2f}"
            )

# ---------------------------------------------------------------------------
# TAB 4 : Assistant TransMobil (outils réels)
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Assistant TransMobil (réponses basées sur appels d'outils)")
    st.caption("Aucun chiffre n'est inventé : chaque réponse provient d'un calcul direct sur les données.")

    question = st.text_input(
        "Pose une question sur la couverture, les segments ou l'ACI :",
        value="Quelle est la couverture actuelle et quel mode est le plus fiable ?",
    )

    if st.button("Analyser"):
        q = question.lower()
        tool_outputs = {}

        # Outil 1 : couverture globale
        tool_outputs["get_global_coverage"] = {
            "coverage": round(cov, 4),
            "target": 0.90,
            "mean_width": round(width, 2),
            "winkler": round(winkler, 2),
            "n_trips": int(len(pred_df)),
        }

        # Outil 2 : couverture par mode
        if "mode" in pred_df.columns:
            by_mode = {}
            for m, g in pred_df.groupby("mode"):
                by_mode[str(m)] = {
                    "coverage": round(coverage(g["duration_min"], g["lower"], g["upper"]), 4),
                    "mean_width": round(mean_width(g["lower"], g["upper"]), 2),
                    "n": int(len(g)),
                }
            tool_outputs["get_coverage_by_mode"] = by_mode

        # Outil 3 : état ACI
        if aci_df is not None and not aci_df.empty:
            tool_outputs["get_aci_status"] = {
                "alpha_t_final": round(float(aci_df["alpha_t"].iloc[-1]), 4),
                "qhat_final": round(float(aci_df["qhat"].iloc[-1]), 2),
                "rolling_coverage_last": round(float(aci_df["rolling_cov_200"].iloc[-1]), 4),
            }

        st.markdown("**Appels d'outils exécutés :**")
        st.json(tool_outputs)

        # Synthèse lisible
        st.markdown("**Réponse de l'assistant :**")
        rep = [
            f"- Couverture globale : **{cov:.2%}** (cible 90 %, largeur moyenne {width:.2f} min, Winkler {winkler:.2f})."
        ]
        if "get_coverage_by_mode" in tool_outputs:
            best_mode = max(
                tool_outputs["get_coverage_by_mode"].items(),
                key=lambda kv: kv[1]["coverage"],
            )
            rep.append(
                f"- Mode avec la meilleure couverture : **{best_mode[0]}** ({best_mode[1]['coverage']:.2%}, "
                f"largeur {best_mode[1]['mean_width']} min)."
            )
        if "get_aci_status" in tool_outputs:
            aci_st = tool_outputs["get_aci_status"]
            rep.append(
                f"- État ACI final : `alpha_t={aci_st['alpha_t_final']}`, `qhat={aci_st['qhat_final']}`, "
                f"couverture glissante={aci_st['rolling_coverage_last']:.2%}."
            )
        st.markdown("\n".join(rep))