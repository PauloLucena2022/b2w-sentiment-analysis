import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.express as px
from io import StringIO
import csv
from hashlib import sha256
from pathlib import Path
from html import escape
import unicodedata

from config.config import LABEL_MAP, METRICS_DIR, MODELS_DIR, FIGURES_DIR
from src.preprocessing import clean_text

st.set_page_config(
    page_title="Análise de Sentimentos B2W",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo separado da logica de inferencia.
css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

ID2LABEL = {v: k for k, v in LABEL_MAP.items()}  # {0: "Negativo", 1: "Neutro", 2: "Positivo"}

NOMES_AMIGAVEIS = {
    "mock": "Modo de demonstração",
    "lr": "TF-IDF + Regressão Logística",
    "svm": "TF-IDF + SVM Linear",
    "bertimbau_lr": "BERTimbau + Regressão Logística",
    "bertimbau_svm": "BERTimbau + SVM Linear",
}

PAGINAS = [
    "Análise individual",
    "Análise empresarial",
    "Comparação de modelos",
]

SUBTITULOS_PAGINA = {
    "Análise individual": "Avalie o sentimento de um comentário de produto em português: Negativo, Neutro ou Positivo.",
    "Análise empresarial": "Importe um arquivo CSV com avaliações de consumidores para análise em lote e painel gerencial.",
    "Comparação de modelos": "Desempenho comparativo e matrizes de confusão das abordagens treinadas (B2W Reviews).",
}

# ---------- carregamento  ----------

# Os arquivos sao produzidos pelo pipeline cientifico original.
CHAVES_REAIS = ("lr", "svm", "bertimbau_lr", "bertimbau_svm")


def descobrir_modelos():
    """Identifica artefatos locais, sem carregar todos na memoria."""
    modelos = {}
    for chave in CHAVES_REAIS:
        caminho = MODELS_DIR / f"pipeline_{chave}.joblib"
        if caminho.is_file():
            try:
                info = caminho.stat()
            except OSError:
                continue
            modelos[chave] = (str(caminho.resolve()), info.st_mtime_ns, info.st_size)
    return modelos


@st.cache_resource(show_spinner="Carregando modelo selecionado...")
def carregar_modelo(caminho, modificacao_ns, tamanho):
    # Os metadados fazem parte da chave do cache: um novo treino invalida o cache.
    # Carregue somente arquivos joblib confiaveis, produzidos pela equipe.
    modelo = joblib.load(caminho)
    if not callable(getattr(modelo, "predict", None)) or not hasattr(modelo, "classes_"):
        raise ValueError("O arquivo não contém um classificador treinado compatível.")
    if not all(int(c) in ID2LABEL for c in modelo.classes_):
        raise ValueError("Os rótulos do modelo são incompatíveis com config/config.py.")
    return modelo


def obter_modelo(chave, artefato):
    if chave == "mock":
        return None
    if artefato is None:
        raise FileNotFoundError("O arquivo do modelo selecionado não está disponível.")
    return carregar_modelo(*artefato)


@st.cache_resource(show_spinner="Carregando BERTimbau (pode demorar um pouco)...")
def carregar_embedder():
    from src.embeddings import BERTimbauEmbedder  # import tardio: só se for usar

    return BERTimbauEmbedder()


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def prever(chave: str, modelo, texto: str):
    if chave == "mock":
        return mock_predict(texto)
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
        margens = np.asarray(modelo.decision_function(X)[0], dtype=float)
        # LinearSVC binario fornece uma margem escalar; multiclasse, um vetor.
        if margens.ndim == 0 or margens.size == 1:
            margem = float(margens.reshape(-1)[0])
            margens = np.array([-margem, margem])
        scores = softmax(margens)
        legenda = "Confiança relativa (SVM)"

    classes = [ID2LABEL[int(c)] for c in modelo.classes_]
    return ID2LABEL[pred], pd.Series(scores, index=classes), legenda


# ---------- simulacao (mesmas regras da fase anterior) ----------

def normalizar(texto):
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


def mock_predict(texto: str):
    texto = normalizar(texto)
    positivas = ["bom", "ótimo", "excelente", "adorei", "perfeito", "recomendo", "maravilhoso"]
    negativas = ["ruim", "péssimo", "horrível", "defeito", "decepcionado", "não gostei", "não recomendo"]
    if any(normalizar(p) in texto for p in negativas):
        valores = [0.92, 0.05, 0.03]
    elif any(normalizar(p) in texto for p in positivas):
        valores = [0.03, 0.05, 0.92]
    else:
        valores = [0.15, 0.70, 0.15]
    scores = pd.Series(valores, index=["Negativo", "Neutro", "Positivo"])
    return scores.idxmax(), scores, "Confiança simulada (Mock)"


# ---------- componentes visuais ----------
CORES = {"Negativo": "#C2410C", "Neutro": "#6B7488", "Positivo": "#1F8A4C"}
TONS = {"Negativo": "#FFF1E9", "Neutro": "#EFF1F5", "Positivo": "#EAF6EF"}
BOCAS = {"Negativo": "M8 16 Q12 11 16 16", "Neutro": "M8 15 H16", "Positivo": "M8 14 Q12 19 16 14"}


def percentual(valor):
    return f"{valor * 100:.1f}%".replace(".", ",")


def validar_resultado(label, scores):
    """Evita renderizar barras impossiveis; nao altera a previsao do modelo."""
    if label not in CORES or label not in scores.index or not scores.index.is_unique:
        raise ValueError("O modelo retornou classes incompatíveis com a interface.")
    if not set(scores.index).issubset(CORES):
        raise ValueError("O modelo retornou classes desconhecidas.")
    valores = scores.to_numpy(dtype=float)
    if not np.isfinite(valores).all() or (valores < 0).any() or (valores > 1).any():
        raise ValueError("O modelo retornou valores de confiança inválidos.")


def mostrar_resultado(label, scores, legenda, chave):
    cor = CORES[label]
    confianca = float(scores[label])
    titulo = "Confiança simulada" if chave == "mock" else legenda
    linhas = []
    for classe in ("Negativo", "Neutro", "Positivo"):
        if classe not in scores.index:
            continue
        valor = float(scores[classe])
        destaque = " is-winner" if classe == label else ""
        linhas.append(
            f'<div class="dist-row{destaque}"><span>{classe}</span>'
            f'<div class="dist-track" role="progressbar" aria-label="{classe}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{valor*100:.2f}"><div style="width:{valor*100:.4f}%;background:{CORES[classe]}"></div></div>'
            f'<span class="dist-value">{percentual(valor)}</span></div>'
        )
    html = f'''<div class="sentiment-panel" style="--sentiment:{cor};--tint:{TONS[label]}">
<div class="sentiment-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M8.5 10h.01 M15.5 10h.01 M8 10h1 M15 10h1 {BOCAS[label]}"/></svg></div>
<div><div class="sentiment-label">SENTIMENTO IDENTIFICADO</div><div class="sentiment-name">{escape(label)}</div></div></div>
<div class="confidence"><div class="confidence-head"><span>{escape(titulo)}</span><strong>{percentual(confianca)}</strong></div><div class="confidence-track" role="progressbar" aria-label="{escape(titulo)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{confianca*100:.2f}"><div style="width:{confianca*100:.4f}%"></div></div></div>
<div class="distribution"><div class="distribution-title">Distribuição por sentimento</div>{''.join(linhas)}</div>'''
    st.markdown(html, unsafe_allow_html=True)
    if chave != "mock" and "SVM" in legenda:
        st.caption("Scores relativos calculados a partir das margens do SVM; não são probabilidades calibradas.")


def render_seletor_modelo(artefatos, opcoes):
    if st.session_state.get("modelo_ativo") not in opcoes:
        st.session_state["modelo_ativo"] = opcoes[0]
    with st.container(border=True, key="seletor_modelo"):
        chave = st.selectbox(
            "Modelo de análise",
            opcoes,
            format_func=lambda k: NOMES_AMIGAVEIS[k],
            key="modelo_ativo",
        )
        if chave == "mock" and not artefatos:
            st.caption("Nenhum modelo treinado disponível.")
        elif chave.startswith("bertimbau"):
            st.caption("A primeira análise pode demorar.")
    artefato = artefatos.get(chave)
    return chave, artefato, (chave, artefato)


def render_aviso_demo(chave):
    if chave == "mock":
        st.markdown(
            '<div class="demo-warning"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v6 M12 17h.01"/></svg><span>Modo de demonstração ativo. Os resultados das análises individual e empresarial são simulados.</span></div>',
            unsafe_allow_html=True,
        )


# ---------- leitura e lote CSV ----------

def ler_csv(conteudo):
    """Leitura da interface: preserva texto, IDs, zeros e campos vazios."""
    if not conteudo:
        raise ValueError("O arquivo está vazio.")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            texto_csv = conteudo.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Não foi possível identificar a codificação do CSV.")
    if "\x00" in texto_csv:
        raise ValueError("Formato ou codificação não suportado. Salve o CSV em UTF-8.")
    # O cabeçalho define a estrutura. A amostra completa pode confundir o
    # Sniffer em arquivos com comentários contendo vírgulas ou linhas novas.
    primeira = next((linha for linha in texto_csv.splitlines() if linha.strip()), "")
    if not primeira:
        raise ValueError("O arquivo está vazio.")
    try:
        separador = csv.Sniffer().sniff(primeira, delimiters=",;\t|").delimiter
    except csv.Error:
        separador = ","
    try:
        leitor = csv.reader(StringIO(texto_csv, newline=""), delimiter=separador, strict=True)
        cabecalho = next((linha for linha in leitor if linha and any(c.strip() for c in linha)), None)
        if not cabecalho or any(not c.strip() for c in cabecalho):
            raise ValueError("O CSV precisa de nomes de colunas não vazios.")
        if len({c.strip() for c in cabecalho}) != len(cabecalho):
            raise ValueError("O CSV contém nomes de colunas duplicados.")
        linhas = []
        for linha in leitor:
            if not linha:  # linha física em branco, não um campo vazio delimitado
                continue
            if len(linha) != len(cabecalho):
                raise ValueError(f"CSV com número incorreto de campos perto da linha {leitor.line_num}.")
            linhas.append(linha)
    except csv.Error as erro:
        raise ValueError("CSV malformado. Verifique as aspas e os separadores.") from erro
    return pd.DataFrame(linhas, columns=cabecalho, dtype=str)


def classificar_lote(df, coluna, chave, modelo):
    resultado = df.copy()
    textos = df[coluna].fillna("").astype(str).str.strip()
    validos = textos.map(lambda t: len(clean_text(t)) >= 3)
    entradas = textos[validos].tolist()
    rotulos = []
    if entradas:
        if chave == "mock":
            rotulos = [mock_predict(t)[0] for t in entradas]
        else:
            limpos = [clean_text(t) for t in entradas]
            for inicio in range(0, len(limpos), 64):
                lote = limpos[inicio:inicio + 64]
                X = carregar_embedder().encode(lote) if chave.startswith("bertimbau") else lote
                rotulos.extend(ID2LABEL[int(p)] for p in modelo.predict(X))
    nome = "sentimento"
    while nome in resultado.columns:
        nome += "_predito"
    resultado[nome] = "Não analisado"
    resultado.loc[validos, nome] = rotulos
    return resultado, nome


# ---------- métricas ----------

METRICAS = {
    "Accuracy": "Acurácia",
    "F1-Score": "F1-Macro",
    "Precision": "Precisão macro",
    "Recall": "Recall macro",
}


def validar_metricas(df):
    obrigatorias = ["Modelo", *METRICAS]
    if not set(obrigatorias).issubset(df.columns) or df.empty:
        raise ValueError("CSV vazio ou sem as colunas: " + ", ".join(obrigatorias))
    df = df[obrigatorias].copy()
    if df["Modelo"].isna().any() or df["Modelo"].astype(str).str.strip().eq("").any():
        raise ValueError("Há modelos sem identificação.")
    df["Modelo"] = df["Modelo"].astype(str).str.strip()
    if df["Modelo"].duplicated().any():
        raise ValueError("Há modelos duplicados no resumo.")
    for coluna in METRICAS:
        df[coluna] = pd.to_numeric(df[coluna], errors="raise")
        if not df[coluna].between(0, 1).all():
            raise ValueError("As métricas devem estar entre 0 e 1.")
    return df


def metricas_demo():
    matrizes = {
        "lr": [[85, 11, 4], [13, 71, 16], [3, 8, 89]],
        "svm": [[87, 9, 4], [12, 74, 14], [4, 7, 89]],
        "bertimbau_lr": [[91, 7, 2], [8, 83, 9], [1, 4, 95]],
        "bertimbau_svm": [[90, 8, 2], [9, 81, 10], [2, 5, 93]],
    }
    linhas = []
    for nome, matriz in matrizes.items():
        m = np.array(matriz)
        p = m.diagonal() / m.sum(axis=0)
        r = m.diagonal() / m.sum(axis=1)
        linhas.append({
            "Modelo": nome,
            "Accuracy": m.trace() / m.sum(),
            "Precision": p.mean(),
            "Recall": r.mean(),
            "F1-Score": (2 * p * r / (p + r)).mean(),
        })
    return pd.DataFrame(linhas), matrizes


# ---------- barra lateral (navegação) ----------

with st.sidebar:
    st.markdown(
        '''<div class="sidebar-brand">
            <div class="app-logo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true"><path d="M4 4h16a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H9l-5 4V5a1 1 0 0 1 1-1Z"/></svg></div>
            <div>
                <div class="sidebar-title">Análise de Sentimentos</div>
                <div class="sidebar-subtitle">B2W Reviews · PT-BR</div>
            </div>
        </div>''',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-section">NAVEGAÇÃO</div>', unsafe_allow_html=True)
    pagina = st.radio(
        "Navegação",
        PAGINAS,
        key="pagina_ativa",
        label_visibility="collapsed",
    )

# ---------- cabeçalho da página ----------

st.markdown(
    f'''<div class="app-heading">
        <div>
            <h1>{escape(pagina)}</h1>
            <p>{escape(SUBTITULOS_PAGINA[pagina])}</p>
        </div>
    </div>''',
    unsafe_allow_html=True,
)

artefatos = descobrir_modelos()
opcoes = [*artefatos, "mock"]

# --- página 1: análise individual ---

if pagina == "Análise individual":
    chave, artefato, identidade_modelo = render_seletor_modelo(artefatos, opcoes)

    with st.container(key="individual_cards"):
        col_entrada, col_resultado = st.columns(2, gap="large")
        with col_entrada:
            with st.container(border=True, key="entrada_card"):
                st.subheader("Entrada de dados")
                st.caption("Digite uma avaliação de consumidor para identificar seu sentimento.")
                texto = st.text_area(
                    "Avaliação",
                    height=186,
                    placeholder="Ex.: Produto chegou rápido e é excelente!",
                )
                analisar = st.button(
                    "Analisar sentimento",
                    type="primary",
                    key="btn_texto",
                    width="stretch",
                )
                if chave == "mock":
                    st.markdown('<div class="demo-status"><span></span>Modo de demonstração ativo.</div>', unsafe_allow_html=True)
        with col_resultado:
            with st.container(border=True, key="resultado_card"):
                st.subheader("Resultado da análise")
                identidade_texto = (identidade_modelo, texto)
                salvo_anterior = st.session_state.get("resultado_individual")
                if salvo_anterior and salvo_anterior[0] != identidade_texto:
                    st.session_state.pop("resultado_individual", None)
                if analisar:
                    st.session_state.pop("resultado_individual", None)
                    if len(clean_text(texto)) < 3:
                        st.warning("Digite um texto um pouco maior.")
                    else:
                        with st.spinner("Analisando..."):
                            try:
                                modelo = obter_modelo(chave, artefato)
                                label, scores, legenda = prever(chave, modelo, texto)
                                validar_resultado(label, scores)
                                st.session_state["resultado_individual"] = (identidade_texto, label, scores, legenda)
                            except Exception as erro:
                                st.error("Não foi possível analisar com o modelo selecionado. Verifique se o arquivo do modelo e suas dependências estão disponíveis.")
                                print(f"[Análise individual] {type(erro).__name__}: {erro}")
                salvo_individual = st.session_state.get("resultado_individual")
                if salvo_individual and salvo_individual[0] == identidade_texto:
                    _, label, scores, legenda = salvo_individual
                    mostrar_resultado(label, scores, legenda, chave)
                    st.caption(f"Modelo utilizado: {NOMES_AMIGAVEIS[chave]}")
                elif not analisar:
                    st.info("Insira uma avaliação e clique em 'Analisar sentimento' para visualizar o resultado.")

    render_aviso_demo(chave)

# --- página 2: análise empresarial ---

elif pagina == "Análise empresarial":
    chave, artefato, identidade_modelo = render_seletor_modelo(artefatos, opcoes)

    identidade = None
    df = None
    with st.container(key="empresarial_cards"):
        col_entrada, col_resultado = st.columns(2, gap="large")
        with col_entrada:
            with st.container(border=True, key="csv_entrada"):
                st.subheader("Entrada de dados")
                st.caption("Importe um arquivo CSV contendo avaliações de consumidores.")
                arquivo = st.file_uploader("Envie um CSV com uma coluna de texto", type="csv")
                if arquivo is not None:
                    conteudo = arquivo.getvalue()
                    try:
                        df = ler_csv(conteudo)
                    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as erro:
                        st.error(f"Não foi possível ler o CSV: {erro}")
                        df = None
                    if df is not None:
                        if df.empty:
                            st.warning("O arquivo não contém avaliações.")
                        else:
                            st.caption(f"Prévia dos dados · {len(df):,} linhas".replace(",", "."))
                            st.dataframe(df.head(5), width="stretch", hide_index=True)
                            colunas_csv = list(df.columns)
                            # Evita selecionar ID por padrão em arquivos conhecidos da equipe.
                            preferida = next(
                                (c for c in ("avaliacao", "avaliação", "texto_limpo", "review_text", "texto", "comentario", "comentário") if c in colunas_csv),
                                colunas_csv[0],
                            )
                            coluna = st.selectbox(
                                "Coluna com o texto",
                                colunas_csv,
                                index=colunas_csv.index(preferida),
                                key="coluna_" + sha256(conteudo).hexdigest(),
                            )
                            identidade = (sha256(conteudo).hexdigest(), coluna, identidade_modelo)
                            if st.button("Analisar arquivo", type="primary", key="btn_csv", width="stretch"):
                                st.session_state.pop("resultado_csv", None)
                                with st.spinner("Processando avaliações..."):
                                    try:
                                        modelo = obter_modelo(chave, artefato)
                                        resultado, nome = classificar_lote(df, coluna, chave, modelo)
                                        st.session_state["resultado_csv"] = (identidade, resultado, nome)
                                    except Exception as erro:
                                        st.error("Não foi possível concluir a análise. Verifique o arquivo e o modelo selecionado.")
                                        print(f"[Análise empresarial] {type(erro).__name__}: {erro}")
                if chave == "mock":
                    st.markdown('<div class="demo-status"><span></span>Modo de demonstração ativo.</div>', unsafe_allow_html=True)

        salvo = st.session_state.get("resultado_csv")
        if salvo and salvo[0] != identidade:
            st.session_state.pop("resultado_csv", None)
            salvo = None

        with col_resultado:
            with st.container(border=True, key="csv_dashboard"):
                st.subheader("Resultado da análise")
                if arquivo is not None and df is not None and not df.empty and salvo and salvo[0] == identidade:
                    _, resultado, nome = salvo
                    contagens = resultado[nome].value_counts().reindex(list(CORES), fill_value=0)
                    total = int(contagens.sum())
                    ignorados = len(resultado) - total
                    st.caption(f"Modelo utilizado: {NOMES_AMIGAVEIS[chave]} · Percentuais sobre as avaliações classificadas.")
                    linha1 = st.columns(2)
                    with linha1[0]:
                        st.metric("Total de avaliações", f"{len(resultado):,}".replace(",", "."))
                    with linha1[1]:
                        st.metric("Positivas", percentual(contagens["Positivo"] / total) if total else "—")
                    linha2 = st.columns(2)
                    with linha2[0]:
                        st.metric("Neutras", percentual(contagens["Neutro"] / total) if total else "—")
                    with linha2[1]:
                        st.metric("Negativas", percentual(contagens["Negativo"] / total) if total else "—")
                    if ignorados:
                        st.warning(f"{ignorados} avaliação(ões) não analisada(s): texto vazio ou muito curto.")
                    if total:
                        dados = contagens.rename_axis("Sentimento").reset_index(name="Avaliações")
                        fig = px.pie(
                            dados,
                            names="Sentimento",
                            values="Avaliações",
                            hole=0.65,
                            color="Sentimento",
                            color_discrete_map=CORES,
                        )
                        fig.update_traces(textinfo="percent", hovertemplate="%{label}: %{value} avaliações (%{percent})<extra></extra>")
                        fig.update_layout(
                            template="plotly_white",
                            font=dict(family="Inter, Arial, sans-serif", color="#414B5E"),
                            height=280,
                            margin=dict(l=10, r=10, t=10, b=10),
                            legend=dict(orientation="h", y=-0.1),
                            annotations=[dict(text=str(total), x=0.5, y=0.5, showarrow=False, font=dict(size=24))],
                        )
                        st.caption("Distribuição por sentimento")
                        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
                else:
                    st.info("Envie um arquivo CSV e clique em 'Analisar arquivo' para visualizar o resultado.")

    if arquivo is not None and df is not None and not df.empty and salvo and salvo[0] == identidade:
        _, resultado, _ = salvo
        with st.container(border=True, key="csv_tabela"):
            st.subheader("Avaliações processadas")
            st.dataframe(resultado, width="stretch", hide_index=True)
            st.download_button(
                "Baixar o resultado (CSV)",
                resultado.to_csv(index=False).encode("utf-8-sig"),
                file_name="resultado_sentimentos.csv",
                mime="text/csv",
                key="download_csv",
            )

    render_aviso_demo(chave)

# --- página 3: comparação de modelos ---

else:
    caminho = METRICS_DIR / "resumo_comparativo_modelos.csv"
    demonstracao = not caminho.exists()
    matrizes = {}
    dados = None
    with st.container(border=True, key="metricas_cards"):
        st.subheader("Desempenho dos modelos")
        st.caption("Comparação das abordagens de classificação de sentimentos. Os dados desta seção são independentes do modelo selecionado para análise.")
        if demonstracao:
            st.warning("Métricas fictícias para demonstração da interface. Não são resultados científicos.")
            dados, matrizes = metricas_demo()
        else:
            try:
                dados = validar_metricas(pd.read_csv(caminho))
                st.caption("Métricas salvas pelo treinamento. Esta seção não executa novos testes.")
            except (ValueError, OSError) as erro:
                st.error(f"Não foi possível carregar as métricas: {erro}")
        if dados is not None:
            for inicio in range(0, len(dados), 2):
                colunas = st.columns(2)
                for col, (_, linha) in zip(colunas, dados.iloc[inicio:inicio + 2].iterrows()):
                    with col:
                        nome = escape(NOMES_AMIGAVEIS.get(linha["Modelo"], linha["Modelo"]))
                        detalhes = "".join(
                            f'<div class="model-stat"><span>{titulo}</span><strong>{percentual(linha[k])}</strong></div>'
                            for k, titulo in METRICAS.items()
                            if k != "Accuracy"
                        )
                        st.markdown(
                            f'<div class="model-card"><div class="model-name">{nome}</div><div class="model-caption">Acurácia</div><div class="model-score">{percentual(linha["Accuracy"])}</div><div class="model-details">{detalhes}</div></div>',
                            unsafe_allow_html=True,
                        )
    if dados is not None:
        with st.container(border=True, key="metricas_chart"):
            st.subheader("Comparação de desempenho")
            metrica = st.selectbox("Métrica", list(METRICAS), index=1, format_func=METRICAS.get, key="comparacao_metrica")
            grafico = dados.assign(Nome=dados["Modelo"].map(lambda k: NOMES_AMIGAVEIS.get(k, k)), Percentual=dados[metrica] * 100)
            # Rotulos curtos evitam que o eixo ocupe toda a tela no celular.
            nomes_curtos = {
                "lr": "TF-IDF · LR",
                "svm": "TF-IDF · SVM",
                "bertimbau_lr": "BERTimbau · LR",
                "bertimbau_svm": "BERTimbau · SVM",
            }
            grafico["Curto"] = [nomes_curtos.get(k, f"Modelo {i + 1}") for i, k in enumerate(grafico["Modelo"])]
            grafico["Nome"] = grafico["Nome"].map(escape)
            fig = px.bar(
                grafico,
                x="Percentual",
                y="Curto",
                orientation="h",
                text_auto=".1f",
                custom_data=["Nome"],
                color_discrete_sequence=["#3B4CCA"],
            )
            fig.update_traces(texttemplate="%{x:.1f}%", textposition="auto", hovertemplate="%{customdata[0]}: %{x:.1f}%<extra></extra>")
            fig.update_xaxes(range=[0, 100], fixedrange=True, ticksuffix="%", title=None, nticks=5)
            fig.update_yaxes(fixedrange=True, title=None, autorange="reversed", automargin=True, tickfont=dict(size=11))
            fig.update_layout(
                template="plotly_white",
                font=dict(family="Inter, Arial, sans-serif", color="#414B5E"),
                height=max(240, 55 * len(dados) + 60),
                dragmode=False,
                margin=dict(l=4, r=12, t=10, b=10),
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False})
            st.caption("F1-Macro, precisão e recall atribuem o mesmo peso a cada classe.")
        with st.container(border=True, key="metricas_matrix"):
            st.subheader("Matriz de confusão")
            st.caption("Linhas: sentimento real. Colunas: sentimento previsto.")
            escolhido = st.selectbox("Modelo da matriz", dados["Modelo"].tolist(), format_func=lambda k: NOMES_AMIGAVEIS.get(k, k), key="comparacao_matriz")
            if demonstracao:
                fig = px.imshow(
                    np.array(matrizes[escolhido]),
                    x=["Negativo", "Neutro", "Positivo"],
                    y=["Negativo", "Neutro", "Positivo"],
                    text_auto=True,
                    color_continuous_scale=[[0, "#F4F6FA"], [1, "#3B4CCA"]],
                    zmin=0,
                    zmax=100,
                    aspect="auto",
                )
                fig.update_layout(
                    template="plotly_white",
                    font=dict(family="Inter, Arial, sans-serif", color="#414B5E"),
                    height=330,
                    dragmode=False,
                    margin=dict(l=0, r=0, t=10, b=10),
                    coloraxis_showscale=False,
                )
                fig.update_xaxes(title="Sentimento previsto", fixedrange=True)
                fig.update_yaxes(title="Sentimento real", fixedrange=True)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False})
                st.caption("Contagens fictícias: 100 exemplos por classe.")
            else:
                pasta = FIGURES_DIR.resolve()
                imagem = (pasta / f"matriz_confusao_{escolhido}.png").resolve()
                if imagem.parent == pasta and imagem.is_file():
                    try:
                        from PIL import Image
                        with Image.open(imagem) as arquivo_imagem:
                            arquivo_imagem.load()
                        st.image(str(imagem), width="stretch")
                    except (OSError, ValueError):
                        st.warning("A matriz de confusão não pôde ser exibida. Verifique o arquivo de imagem.")
                else:
                    st.info("Matriz real ainda não disponibilizada para este modelo.")
        with st.container(border=True, key="metricas_tabela"):
            st.subheader("Resumo comparativo")
            tabela = dados.rename(columns=METRICAS).copy()
            tabela["Modelo"] = tabela["Modelo"].map(lambda k: NOMES_AMIGAVEIS.get(k, k))
            for titulo in METRICAS.values():
                tabela[titulo] = tabela[titulo].map(percentual)
            st.dataframe(tabela, width="stretch", hide_index=True)
