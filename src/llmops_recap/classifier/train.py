"""Train and evaluate the question topic classifier.

The model is a plain scikit-learn pipeline (word 1-2-gram TF-IDF + logistic
regression). Fairness is measured as the accuracy gap between Portuguese and
English questions.

CLI: `python -m llmops_recap.classifier.train` trains on a stratified 80/20
split, prints the metrics and SHAP explanations for two example questions.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
DEFAULT_DATA_PATH = Path("data/golden/topic_train.jsonl")
EXAMPLE_QUESTIONS = (
    "Como faço rollback se a versão canary aumentar a taxa de erro?",
    "How do I check whether the input distribution drifted since last week?",
)


def load_topic_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the labelled questions (`question`, `topic`, `lang`) from JSONL."""
    return pd.read_json(path, lines=True, encoding="utf-8")


def train_topic_classifier(df: pd.DataFrame) -> Pipeline:
    """Fit TF-IDF (word 1-2-grams) + LogisticRegression on `df.question` -> `df.topic`."""
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    model.fit(df["question"].tolist(), df["topic"].tolist())
    return model


def _accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float((y_true == y_pred).mean()) if len(y_true) else float("nan")


def evaluate_classifier(model: Pipeline, df: pd.DataFrame) -> dict[str, float]:
    """Overall and per-language accuracy plus `fairness_gap = |acc_pt - acc_en|`."""
    pred = pd.Series(model.predict(df["question"].tolist()), index=df.index)
    is_pt, is_en = df["lang"] == "pt", df["lang"] == "en"
    acc_pt = _accuracy(df["topic"][is_pt], pred[is_pt])
    acc_en = _accuracy(df["topic"][is_en], pred[is_en])
    return {
        "accuracy": _accuracy(df["topic"], pred),
        "accuracy_pt": acc_pt,
        "accuracy_en": acc_en,
        "fairness_gap": abs(acc_pt - acc_en),
    }


def predict_topic(model: Pipeline, question: str) -> tuple[str, float]:
    """Most likely topic for `question` and its probability."""
    proba = model.predict_proba([question])[0]
    idx = int(proba.argmax())
    return str(model.classes_[idx]), float(proba[idx])


def main(argv: list[str] | None = None) -> None:
    # Imported here: explain depends on SHAP/matplotlib, only needed by the CLI.
    from llmops_recap.classifier.explain import explain_question, save_shap_summary

    parser = argparse.ArgumentParser(description="Treina o classificador de tópico.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--shap-png", type=Path, default=None, help="Salva o resumo SHAP (PNG).")
    args = parser.parse_args(argv)

    df = load_topic_data(args.data)
    # Stratify on topic x language so both languages are represented in every topic.
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["topic"] + "|" + df["lang"],
    )
    model = train_topic_classifier(train_df)
    metrics = evaluate_classifier(model, test_df)

    print(f"Dados: {len(df)} perguntas (treino {len(train_df)}, teste {len(test_df)})")
    print("Métricas no conjunto de teste:")
    print(f"  accuracy     = {metrics['accuracy']:.3f}")
    print(f"  accuracy_pt  = {metrics['accuracy_pt']:.3f}")
    print(f"  accuracy_en  = {metrics['accuracy_en']:.3f}")
    print(f"  fairness_gap = {metrics['fairness_gap']:.3f}  (|acurácia PT - acurácia EN|)")

    for question in EXAMPLE_QUESTIONS:
        topic, proba = predict_topic(model, question)
        print(f"\nPergunta: {question}")
        print(f"Tópico previsto: {topic} (probabilidade {proba:.2f})")
        print("Tokens que mais contribuíram (SHAP):")
        for token, value in explain_question(model, question):
            print(f"  {token:<28} {value:+.4f}")

    if args.shap_png:
        path = save_shap_summary(model, test_df, args.shap_png)
        print(f"\nResumo SHAP salvo em {path}")


if __name__ == "__main__":
    main()
