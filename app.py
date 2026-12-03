import numpy as np
import pandas as pd
import streamlit as st
import joblib

from config.config import CLASS_NAMES, LABEL_MAP, METRICS_DIR, MODELS_DIR
from src.preprocessing import clean_text

st.set_page_config(page_title="Análise de Sentimentos B2W", page_icon="💬", layout="centered")

ID2LABEL = {v: k for k, v in LABEL_MAP.items()}  # {0: "Negativo", 1: "Neutro", 2: "Positivo"}
ICONES = {"Negativo": "😞", "Neutro": "😐", "Positivo": "😊"}

NOMES_AMIGAVEIS = {
    "lr": "TF-IDF + Regressão Logística",
    "svm": "TF-IDF + SVM Linear",
    "bertimbau_lr": "BERTimbau + Regressão Logística",
    "bertimbau_svm": "BERTimbau + SVM Linear",
}

# ---------- carregamento  ----------

@st.cache_resource(show_spinner="Carregando modelos...")
def carregar_modelos() -> dict:
    modelos = {}
    for caminho in sorted(MODELS_DIR.glob("pipeline_*.joblib")):
        chave = caminho.stem.replace("pipeline_", "")
        modelos[chave] = joblib.load(caminho)
    return modelos


@st.cache_resource(show_spinner="Carregando BERTimbau (pode demorar um pouco)...")
def carregar_embedder():
    from src.embeddings import BERTimbauEmbedder  # import tardio: só se for usar

    return BERTimbauEmbedder()


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def prever(chave: str, modelo, texto: str):
    texto_limpo = clean_text(texto)
    if chave.startswith("bertimbau"):
        X = carregar_embedder().encode([texto_limpo])
    else:
        X = [texto_limpo]

    pred = int(modelo.predict(X)[0])

    # LogisticRegression tem predict_proba; LinearSVC só decision_function
    if hasattr(modelo, "predict_proba"):
        scores = modelo.predict_proba(X)[0]
        legenda = "Probabilidade por classe"
    else:
        scores = softmax(modelo.decision_function(X)[0])
        legenda = "Confiança relativa por classe (softmax da margem do SVM)"

    classes = [ID2LABEL[int(c)] for c in modelo.classes_]
    return ID2LABEL[pred], pd.Series(scores, index=classes), legenda


# ---------- interface ----------

st.title("💬 Análise de Sentimentos")
st.caption("Avaliações de produtos em português (B2W Reviews): Negativo, Neutro ou Positivo")

modelos = carregar_modelos()

aba_pred, aba_csv, aba_metricas = st.tabs(["Texto único", "Arquivo CSV", "Comparação de modelos"])

if not modelos:
    st.error(
        f"Nenhum modelo encontrado em `{MODELS_DIR}`. "
        "Rode `python main.py --skip-plots` para treinar e salvar os modelos."
    )
    st.stop()

with st.sidebar:
    st.header("Configuração")
    chave = st.selectbox(
        "Modelo",
        list(modelos.keys()),
        format_func=lambda k: NOMES_AMIGAVEIS.get(k, k),
    )
    if chave.startswith("bertimbau"):
        st.info("Este modelo usa o BERTimbau para gerar embeddings; a primeira previsão é mais lenta.")

modelo = modelos[chave]

# --- aba 1: texto único ---

with aba_pred:
    texto = st.text_area(
        "Avaliação", height=150, placeholder="Ex.: Produto chegou rápido e é excelente!"
    )
    if st.button("Analisar", type="primary", key="btn_texto"):
        if len(clean_text(texto)) < 3:
            st.warning("Digite um texto um pouco maior.")
        else:
            with st.spinner("Analisando..."):
                label, scores, legenda = prever(chave, modelo, texto)

            msg = f"{ICONES[label]} Sentimento: **{label}**"
            {"Positivo": st.success, "Negativo": st.error}.get(label, st.info)(msg)

            st.caption(legenda)
            st.bar_chart(scores)

# --- aba 2: CSV ---

with aba_csv:
    arquivo = st.file_uploader("Envie um CSV com uma coluna de texto", type="csv")
    if arquivo:
        df = pd.read_csv(arquivo)
        st.dataframe(df.head(), use_container_width=True)
        coluna = st.selectbox("Coluna com o texto", df.columns)

        if st.button("Analisar arquivo", type="primary", key="btn_csv"):
            with st.spinner("Processando..."):
                limpos = df[coluna].astype(str).apply(clean_text)
                if chave.startswith("bertimbau"):
                    X = carregar_embedder().encode(limpos.tolist())
                else:
                    X = limpos
                preds = modelo.predict(X)
                df["sentimento"] = [ID2LABEL[int(p)] for p in preds]

            st.dataframe(df, use_container_width=True)
            st.bar_chart(df["sentimento"].value_counts().reindex(CLASS_NAMES, fill_value=0))
            st.download_button(
                "Baixar o resultado (CSV)",
                df.to_csv(index=False).encode("utf-8-sig"),
                file_name="resultado_sentimentos.csv",
                mime="text/csv",
            )

# --- aba 3: métricas ---

with aba_metricas:
    caminho = METRICS_DIR / "resumo_comparativo_modelos.csv"
    if caminho.exists():
        st.dataframe(pd.read_csv(caminho), use_container_width=True)
    else:
        st.info("Rode o `main.py` para gerar o resumo comparativo.")
