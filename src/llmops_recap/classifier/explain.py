"""SHAP explanations for the topic classifier.

`shap.LinearExplainer` runs on the TF-IDF output of the pipeline. The baseline
is the empty question (all-zero TF-IDF vector), so a token's SHAP value is its
contribution to the predicted class's logit compared with "no text at all".
That needs no training data at explain time and is easy to read in class.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def _parts(model: Pipeline):
    return model.named_steps["tfidf"], model.named_steps["clf"]


def _explainer(model: Pipeline) -> shap.LinearExplainer:
    vectorizer, clf = _parts(model)
    background = np.zeros((1, len(vectorizer.vocabulary_)))
    return shap.LinearExplainer(clf, background)


def _class_values(shap_values, class_idx: np.ndarray) -> np.ndarray:
    """Per-row SHAP values (n_rows, n_features) for each row's class in `class_idx`."""
    if isinstance(shap_values, list):  # older shap: one array per class
        shap_values = np.stack(shap_values, axis=-1)
    values = np.asarray(shap_values)
    if values.ndim == 2:  # binary problem: a single output
        return values
    return values[np.arange(values.shape[0]), :, class_idx]


def explain_question(model: Pipeline, question: str, top_n: int = 8) -> list[tuple[str, float]]:
    """Tokens of `question` and their SHAP values for the predicted class.

    Sorted by contribution, most positive first; only tokens present in the
    question (and in the vocabulary) are returned.
    """
    vectorizer, clf = _parts(model)
    x = vectorizer.transform([question]).toarray()
    class_idx = np.array([int(clf.predict_proba(x)[0].argmax())])
    values = _class_values(_explainer(model).shap_values(x), class_idx)[0]
    names = vectorizer.get_feature_names_out()
    present = np.flatnonzero(x[0])
    ranked = sorted(present, key=lambda i: values[i], reverse=True)[:top_n]
    return [(str(names[i]), float(values[i])) for i in ranked]


def save_shap_summary(
    model: Pipeline, df: pd.DataFrame, path: str | Path, max_display: int = 20
) -> Path:
    """Bar chart of mean |SHAP| per token (predicted class of each row) saved as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vectorizer, clf = _parts(model)
    x = vectorizer.transform(df["question"].tolist()).toarray()
    class_idx = clf.predict_proba(x).argmax(axis=1)
    values = _class_values(_explainer(model).shap_values(x), class_idx)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(
        values,
        x,
        feature_names=list(vectorizer.get_feature_names_out()),
        plot_type="bar",
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP: tokens mais influentes (classe prevista)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")
    return path
