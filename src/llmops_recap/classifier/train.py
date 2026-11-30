"""Train and evaluate the question topic classifier.

The model is a plain scikit-learn pipeline: a `FeatureUnion` of word TF-IDF
(1-2-grams, PT-BR stopwords removed) and character TF-IDF (`char_wb`, 3-5
characters, robust to inflections and typos), followed by a logistic
regression. The training data is PT-BR only. Fairness is measured as the
accuracy gap between the best and the worst topic.

CLI: `python -m llmops_recap.classifier.train` trains on a stratified 80/20
split, prints the metrics and SHAP explanations for two example questions.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from llmops_recap.classifier.stopwords import PT_STOPWORDS

RANDOM_STATE = 42
DEFAULT_DATA_PATH = Path("data/golden/topic_train.jsonl")
EXAMPLE_QUESTIONS = (
    "Como faço rollback se a versão canary aumentar a taxa de erro?",
    # Kubernetes question (held out in the test split) that the model sends to
    # deploy-strategies: SHAP blames "deployment", a Kubernetes object whose name
    # looks like the release vocabulary ("deploy"). Good to discuss in class.
    "Qual a diferença entre um Deployment e um StatefulSet?",
)


def load_topic_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the labelled questions (`question`, `topic`, `lang`) from JSONL."""
    return pd.read_json(path, lines=True, encoding="utf-8")


def build_features() -> FeatureUnion:
    """Word 1-2-gram TF-IDF without PT-BR stopwords + `char_wb` 3-5-gram TF-IDF."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), stop_words=sorted(PT_STOPWORDS), sublinear_tf=True
                ),
            ),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )


def train_topic_classifier(df: pd.DataFrame) -> Pipeline:
    """Fit word + char TF-IDF features and LogisticRegression on `df.question` -> `df.topic`."""
    model = Pipeline(
        [
            ("features", build_features()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    model.fit(df["question"].tolist(), df["topic"].tolist())
    return model


def evaluate_classifier(model: Pipeline, df: pd.DataFrame) -> dict:
    """Accuracy overall and per topic, plus the best/worst topic and their gap.

    Returns `accuracy`, `accuracy_by_topic` ({topic: accuracy}), `best_topic`,
    `worst_topic` and `fairness_gap = acc(best) - acc(worst)`. Ties go to the
    topic that comes first alphabetically.
    """
    pred = pd.Series(model.predict(df["question"].tolist()), index=df.index)
    correct = pred == df["topic"]
    by_topic = {str(t): float(v) for t, v in correct.groupby(df["topic"]).mean().items()}
    best = min(by_topic, key=lambda t: (-by_topic[t], t))
    worst = min(by_topic, key=lambda t: (by_topic[t], t))
    return {
        "accuracy": float(correct.mean()),
        "accuracy_by_topic": by_topic,
        "best_topic": best,
        "worst_topic": worst,
        "fairness_gap": by_topic[best] - by_topic[worst],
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
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["topic"]
    )
    model = train_topic_classifier(train_df)
    metrics = evaluate_classifier(model, test_df)

    print(f"Dados: {len(df)} perguntas (treino {len(train_df)}, teste {len(test_df)})")
    print("Métricas no conjunto de teste:")
    print(f"  accuracy     = {metrics['accuracy']:.3f}")
    print("  acurácia por tópico:")
    for topic, acc in sorted(metrics["accuracy_by_topic"].items(), key=lambda kv: -kv[1]):
        print(f"    {topic:<20} {acc:.3f}")
    print(f"  melhor tópico = {metrics['best_topic']}, pior tópico = {metrics['worst_topic']}")
    print(f"  fairness_gap = {metrics['fairness_gap']:.3f}  (acurácia do melhor - do pior tópico)")

    for question in EXAMPLE_QUESTIONS:
        topic, proba = predict_topic(model, question)
        print(f"\nPergunta: {question}")
        print(f"Tópico previsto: {topic} (probabilidade {proba:.2f})")
        print("Palavras que mais contribuíram (SHAP):")
        for token, value in explain_question(model, question):
            print(f"  {token:<28} {value:+.4f}")

    if args.shap_png:
        path = save_shap_summary(model, test_df, args.shap_png)
        print(f"\nResumo SHAP salvo em {path}")


if __name__ == "__main__":
    main()
