# Análise de Sentimentos — B2W Reviews

Pipeline de análise de sentimentos em português para avaliações de e-commerce ([B2W-Reviews01](https://github.com/americanas-tech/b2w-reviews01)), classificando textos em **Negativo**, **Neutro** ou **Positivo** com modelos baseados em **TF-IDF** e **BERTimbau** (Regressão Logística e SVM Linear).

O projeto conta com uma interface web em **Streamlit** para:
- **Análise individual:** classificação de uma avaliação digitada na hora.
- **Análise empresarial:** classificação em lote a partir de um arquivo CSV, com painel de distribuição e download do resultado.
- **Comparação de modelos:** visualização das métricas (Acurácia, F1-Macro, Precisão e Recall) e matrizes de confusão.

## Instalação

Pré-requisito: **Python 3.10+**.

```bash
git clone https://github.com/PauloLucena2022/b2w-sentiment-analysis.git
cd b2w-sentiment-analysis
```

Crie e ative um ambiente virtual:

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install -r requirements.txt
```

## Como rodar

### 1. Treinar os modelos

Para treinar todos os modelos (TF-IDF + BERTimbau) e salvar as métricas:

```bash
python main.py --skip-plots
```

> **Dica (sem GPU):** o cálculo de embeddings do BERTimbau em CPU pode demorar. Para treinar rapidamente apenas os modelos baseline (TF-IDF + Regressão Logística e SVM Linear), use:
> ```bash
> python main.py --skip-plots --skip-bertimbau
> ```

### 2. Abrir a interface web

```bash
python -m streamlit run app.py
```

A aplicação ficará disponível em `http://localhost:8501`. Se ainda não houver modelos treinados em `outputs/models`, a interface abre automaticamente em **Modo de demonstração**.
