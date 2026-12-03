import argparse
import logging
import pandas as pd

from config.config import METRICS_DIR
from src.data_loader import load_raw_data, prepare_base_dataframe
from src.evaluate import evaluate_model
from src.models.baselines import train_baselines
from src.preprocessing import balance_classes, preprocess_corpus, split_dataset
from src.visualization import plot_distribution
from src.embeddings import BERTimbauEmbedder, get_or_create_embeddings
from src.models.embedding_classifiers import train_embedding_models


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline de Análise de Sentimentos - B2W Reviews"
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Força o download do CSV mesmo se existir em cache local.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Pula a geração dos gráficos exploratórios de distribuição.",
    )

    parser.add_argument(
        "--recompute-embeddings",
        action="store_true",
        help="Recalcula os embeddings do BERTimbau ignorando o cache .npy.",
    )
    parser.add_argument(
        "--skip-bertimbau",
        action="store_true",
        help="Executa apenas os baselines TF-IDF.",
    )

    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    # 1. Ingestão e preparação
    df_raw = load_raw_data(force_download=args.force_download)
    df = prepare_base_dataframe(df_raw)

    if not args.skip_plots:
        plot_distribution(
            df,
            column="overall_rating",
            title="Distribuição Original das Avaliações (1 a 5 Estrelas)",
            xlabel="Nota (Estrelas)",
            ylabel="Quantidade de Avaliações",
            filename="distribuicao_original_estrelas.png",
        )

    # 2. Limpeza, rotulagem e balanceamento
    df_clean = preprocess_corpus(df)
    if not args.skip_plots:
        plot_distribution(
            df_clean,
            column="sentimento",
            title="Distribuição das Classes (Desbalanceada)",
            xlabel="Classes",
            ylabel="Quantidade de Amostras",
            filename="distribuicao_classes_desbalanceadas.png",
        )

    df_balanced = balance_classes(df_clean)
    if not args.skip_plots:
        plot_distribution(
            df_balanced,
            column="label_sentimento",
            title="Distribuição das Classes (Balanceada)",
            xlabel="Classes - Label",
            ylabel="Quantidade de Amostras",
            filename="distribuicao_classes_balanceadas.png",
        )

    # 3. Split estratificado
    df_train, df_val, df_test = split_dataset(df_balanced, save_splits=True)
    X_train, y_train = df_train["texto_limpo"], df_train["label_sentimento"]
    X_test, y_test = df_test["texto_limpo"], df_test["label_sentimento"]

    # 4. Treino dos baselines
    models = train_baselines(X_train, y_train, save_models=True)

    # 5. Avaliação e consolidação das métricas
    all_results = []
    for name, model in models.items():
        preds = model.predict(X_test)
        res_df, _ = evaluate_model(y_test, preds, model_name=name)
        all_results.append(res_df)

     # 6. Extração de embeddings (BERTimbau) + Treino e Avaliação de ML
    if not args.skip_bertimbau:
        embedder = BERTimbauEmbedder()
        X_train_emb = get_or_create_embeddings(
            X_train,
            split_name="train",
            embedder=embedder,
            force_recompute=args.recompute_embeddings,
        )
        X_test_emb = get_or_create_embeddings(
            X_test,
            split_name="test",
            embedder=embedder,
            force_recompute=args.recompute_embeddings,
        )

        emb_models = train_embedding_models(X_train_emb, y_train, save_models=True)
        for name, model in emb_models.items():
            preds = model.predict(X_test_emb)
            res_df, _ = evaluate_model(y_test, preds, model_name=name)
            all_results.append(res_df)


    summary_df = pd.concat(all_results, ignore_index=True)
    summary_path = METRICS_DIR / "resumo_comparativo_modelos.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    logging.info("Resumo comparativo salvo em %s", summary_path)
    
if __name__ == "__main__":
    main()