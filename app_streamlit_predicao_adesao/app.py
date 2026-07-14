import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="Predição de adesão", page_icon="🎯", layout="wide")

FEATURES = {
    "medt_m": "MEDT — arremesso de medicine ball (m)",
    "ftsts_s": "FTSTS — cinco sentar e levantar (s)",
    "gjst_s": "GJST — transferência de galões (s)",
    "pts_s": "PTS — vestir e retirar camiseta (s)",
    "rpp_s": "RPP — levantar da posição prona (s)",
    "w10m_s": "W10M — caminhada de 10 m (s)",
    "w6min_m": "W6Min — distância em 6 minutos (m)",
    "tug_s": "TUG clássico (s)",
    "tugm_s": "TUG motor (s)",
    "tugc_s": "TUG cognitivo (s)",
    "stroop_cong_ms": "Stroop congruente — tempo de reação (ms)",
    "stroop_incong_ms": "Stroop incongruente — tempo de reação (ms)",
    "stroop_cong_acc": "Stroop congruente — acurácia (%)",
    "stroop_incong_acc": "Stroop incongruente — acurácia (%)",
    "sdnn_before_ms": "SDNN antes do Stroop (ms)",
    "sdnn_during_ms": "SDNN durante o Stroop (ms)",
    "sdnn_after_ms": "SDNN após o Stroop (ms)",
}


def clip(x, low, high):
    return np.clip(x, low, high)


@st.cache_data
def synthetic_data(n=800, seed=42):
    """Base simulada: relações plausíveis, não resultados observados."""
    rng = np.random.default_rng(seed)
    capacity = rng.normal(0, 1, n)
    executive = 0.35 * capacity + rng.normal(0, 0.94, n)
    stress = rng.normal(0, 1, n)

    df = pd.DataFrame({
        "medt_m": clip(3.4 + 0.75 * capacity + rng.normal(0, .45, n), 1.0, 6.5),
        "ftsts_s": clip(12.5 - 1.8 * capacity + rng.normal(0, 1.2, n), 6, 24),
        "gjst_s": clip(16.5 - 2.0 * capacity + rng.normal(0, 1.5, n), 8, 30),
        "pts_s": clip(11.0 - 1.3 * capacity + rng.normal(0, 1.0, n), 5, 22),
        "rpp_s": clip(6.5 - 1.4 * capacity + rng.normal(0, 1.0, n), 2, 18),
        "w10m_s": clip(7.2 - 0.85 * capacity + rng.normal(0, .55, n), 4, 14),
        "w6min_m": clip(470 + 62 * capacity + rng.normal(0, 38, n), 220, 720),
        "tug_s": clip(9.0 - 1.05 * capacity + rng.normal(0, .65, n), 5, 18),
        "tugm_s": clip(10.3 - 1.0 * capacity + .35 * stress + rng.normal(0, .75, n), 5.5, 21),
        "tugc_s": clip(11.0 - .85 * capacity - .55 * executive + rng.normal(0, .8, n), 6, 24),
        "stroop_cong_ms": clip(690 - 58 * executive + rng.normal(0, 48, n), 450, 1100),
        "stroop_incong_ms": clip(890 - 78 * executive + rng.normal(0, 65, n), 550, 1500),
        "stroop_cong_acc": clip(92 + 3.2 * executive + rng.normal(0, 2.5, n), 70, 100),
        "stroop_incong_acc": clip(85 + 4.5 * executive + rng.normal(0, 3.5, n), 70, 100),
        "sdnn_before_ms": clip(42 + 5 * capacity - 5 * stress + rng.normal(0, 6, n), 15, 85),
        "sdnn_during_ms": clip(34 + 4 * capacity - 6 * stress + rng.normal(0, 5, n), 10, 75),
        "sdnn_after_ms": clip(39 + 5 * capacity - 4 * stress + rng.normal(0, 5, n), 12, 80),
    })

    motor_cost = df["tugm_s"] - df["tug_s"]
    cognitive_cost = df["tugc_s"] - df["tug_s"]
    latent = (0.55 * capacity + 0.40 * executive - 0.25 * stress
              - 0.10 * motor_cost - 0.13 * cognitive_cost + rng.normal(0, .65, n))
    df["aderencia_pct"] = clip(72 + 13 * latent, 20, 100).round(1)
    df["nivel_aderencia"] = pd.cut(
        df["aderencia_pct"], bins=[-np.inf, 60, 80, np.inf],
        labels=["Baixa", "Moderada", "Alta"]
    ).astype(str)
    return df


@st.cache_resource
def train_model():
    df = synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df[list(FEATURES)], df["aderencia_pct"], test_size=.25, random_state=42
    )
    model = TransformedTargetRegressor(
        regressor=Pipeline([
            ("scale", StandardScaler()),
            ("rf", RandomForestRegressor(n_estimators=400, min_samples_leaf=5,
                                          random_state=42, n_jobs=-1)),
        ]),
        func=lambda y: np.asarray(y), inverse_func=lambda y: np.clip(y, 0, 100)
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    perm = permutation_importance(model, X_test, y_test, n_repeats=8,
                                  random_state=42, scoring="neg_mean_absolute_error")
    importance = pd.DataFrame({
        "Variável": [FEATURES[c] for c in X_test.columns],
        "Importância": perm.importances_mean,
    }).sort_values("Importância", ascending=False)
    metrics = {"MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)}
    return model, metrics, importance


def adherence_level(value):
    return "Baixa" if value < 60 else "Moderada" if value < 80 else "Alta"


df = synthetic_data()
model, metrics, importance = train_model()
medians = df[list(FEATURES)].median()

header_logo, header_title = st.columns([1, 6], vertical_alignment="center")
logo_path = Path(__file__).with_name("logo_ftg.png")
with header_logo:
    if logo_path.exists():
        st.image(str(logo_path), width=115)
with header_title:
    st.title("🎯 Predição do grau de adesão à intervenção")
    st.markdown("**Desenvolvido pelo Prof. Dr. Francisco Hermosilla**")
    st.caption("Protótipo de investigação baseado em dados sintéticos")
st.info("A estimativa indica a percentagem prevista de sessões completadas. O modelo deve ser recalibrado e validado com os dados reais do estudo antes de apoiar decisões.")
st.success("O modelo utiliza obrigatoriamente os resultados de todos os testes da avaliação: 17 variáveis de entrada.")

tab1, tab2, tab3 = st.tabs(["Predição individual", "Modelo e variáveis", "Dados sintéticos"])

with tab1:
    st.subheader("Introduza os resultados da avaliação PRE")
    st.write("Preencha todos os campos. A percentagem de adesão será apresentada após selecionar **Calcular percentagem de adesão**.")
    c1, c2, c3 = st.columns(3)
    values = {}
    configs = {
        "medt_m": (0.5, 10.0, .1), "ftsts_s": (4.0, 40.0, .1), "gjst_s": (5.0, 50.0, .1),
        "pts_s": (3.0, 40.0, .1), "rpp_s": (1.0, 30.0, .1), "w10m_s": (3.0, 25.0, .1),
        "w6min_m": (100.0, 900.0, 1.0), "tug_s": (3.0, 30.0, .1), "tugm_s": (3.0, 35.0, .1),
        "tugc_s": (3.0, 40.0, .1), "stroop_cong_ms": (200.0, 2000.0, 10.0),
        "stroop_incong_ms": (200.0, 2000.0, 10.0), "stroop_cong_acc": (70.0, 100.0, .5),
        "stroop_incong_acc": (70.0, 100.0, .5), "sdnn_before_ms": (5.0, 150.0, 1.0),
        "sdnn_during_ms": (5.0, 150.0, 1.0), "sdnn_after_ms": (5.0, 150.0, 1.0),
    }
    columns = [c1, c2, c3]
    for i, (key, label) in enumerate(FEATURES.items()):
        lo, hi, step = configs[key]
        values[key] = columns[i % 3].number_input(
            label, min_value=lo, max_value=hi, value=float(round(medians[key], 1)), step=step
        )

    valid_stroop = values["stroop_cong_acc"] >= 70 and values["stroop_incong_acc"] >= 70
    plausible_tug = values["tugm_s"] >= values["tug_s"] and values["tugc_s"] >= values["tug_s"]
    if not valid_stroop:
        st.error("O Stroop não cumpre o critério mínimo de 70% de acurácia nas duas condições.")
    if not plausible_tug:
        st.warning("Verifique os tempos: normalmente as variantes de dupla tarefa não são mais rápidas que o TUG clássico.")

    all_completed = len(values) == len(FEATURES) and all(pd.notna(v) for v in values.values())
    st.caption(f"Testes incluídos na predição: {len(values)}/{len(FEATURES)} variáveis preenchidas.")

    if st.button("Calcular percentagem de adesão", type="primary", use_container_width=True,
                 disabled=not (valid_stroop and all_completed)):
        subject = pd.DataFrame([values])[list(FEATURES)]
        prediction = float(model.predict(subject)[0])
        level = adherence_level(prediction)
        st.session_state["result"] = (prediction, level)

    if "result" in st.session_state:
        prediction, level = st.session_state["result"]
        st.markdown(
            f"<div style='padding:24px;border-radius:14px;background:#E8F5E9;"
            f"text-align:center;border:2px solid #2E7D32;margin:12px 0 20px 0'>"
            f"<div style='font-size:20px;color:#1B5E20'>Percentagem estimada de adesão</div>"
            f"<div style='font-size:58px;font-weight:700;color:#1B5E20'>{prediction:.1f}%</div>"
            f"<div style='font-size:18px;color:#1B5E20'>Nível: {level}</div></div>",
            unsafe_allow_html=True,
        )
        a, b, c = st.columns(3)
        a.metric("Percentagem prevista", f"{prediction:.1f}%")
        b.metric("Nível previsto", level)
        c.metric("Sessões previstas (de 36)", f"{round(prediction / 100 * 36)}")
        st.progress(int(prediction))
        if level == "Baixa":
            st.warning("Prioridade para estratégias de apoio: contacto precoce, metas graduais e identificação de barreiras.")
        elif level == "Moderada":
            st.info("Recomenda-se acompanhamento regular e reforço dos facilitadores de participação.")
        else:
            st.success("Perfil compatível com alta adesão, mantendo o acompanhamento habitual.")

with tab2:
    st.subheader("Desempenho interno do protótipo")
    st.write("Todos os testes abaixo fazem parte da matriz utilizada pelo modelo para gerar cada predição individual.")
    a, b = st.columns(2)
    a.metric("Erro absoluto médio (teste)", f"{metrics['MAE']:.1f} pontos percentuais")
    b.metric("R² (teste)", f"{metrics['R2']:.2f}")
    fig = px.bar(importance.head(12).sort_values("Importância"), x="Importância", y="Variável",
                 orientation="h", title="Importância por permutação")
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("A importância reflete apenas a estrutura simulada. Não demonstra causalidade nem validade externa.")

with tab3:
    st.subheader("Base utilizada para demonstrar o funcionamento")
    st.dataframe(df.head(100), use_container_width=True)
    st.download_button("Descarregar dados sintéticos (.csv)",
                       df.to_csv(index=False).encode("utf-8"),
                       file_name="dados_sinteticos_adesao.csv", mime="text/csv")
    st.markdown("**Definição do desfecho:** percentagem simulada de sessões completadas. Baixa: <60%; moderada: 60–79,9%; alta: ≥80%.")

st.divider()
footer_logo, footer_text = st.columns([1, 8], vertical_alignment="center")
with footer_logo:
    if logo_path.exists():
        st.image(str(logo_path), width=65)
with footer_text:
    st.caption("Desenvolvido pelo Prof. Dr. Francisco Hermosilla")
    st.caption("Uso científico: substitua a base sintética por dados observados, faça validação cruzada e externa, avalie calibração e viés, e pré-especifique o desfecho de adesão no protocolo.")
