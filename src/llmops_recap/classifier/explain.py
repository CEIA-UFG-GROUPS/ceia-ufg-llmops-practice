"""SHAP explanations for the topic classifier.

`shap.LinearExplainer` runs on the TF-IDF output of the pipeline (word and
character features). The baseline is the empty question (all-zero vector), so
a feature's SHAP value is its contribution to the predicted class's logit
compared with "no text at all". That needs no training data at explain time
and is easy to read in class.

Character n-grams (" can", "anar", ...) are not readable on their own, so they
are folded back into the words of the question: each char n-gram's SHAP value
is split among the question words that contain it, in proportion to how many
times each word produces it. A word's contribution is then its word-unigram
SHAP value (if it is in the vocabulary, i.e. not a stopword) plus its share of
the char n-grams. Word bigrams ("taxa erro") are kept as their own entries.
Stopwords have no word feature but still show up through their char n-grams.
Since the explainer is linear, the reported values add up to the total SHAP
value of the question (minus punctuation-only "words", which are dropped).
"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


def _parts(model: Pipeline):
    union = model.named_steps["features"]
    vectorizers = dict(union.transformer_list)
    return union, vectorizers["word"], vectorizers["char"], model.named_steps["clf"]


def _explainer(model: Pipeline, n_features: int) -> shap.LinearExplainer:
    _, _, _, clf = _parts(model)
    return shap.LinearExplainer(clf, np.zeros((1, n_features)))


def _class_values(shap_values, class_idx: np.ndarray) -> np.ndarray:
    """Per-row SHAP values (n_rows, n_features) for each row's class in `class_idx`."""
    if isinstance(shap_values, list):  # older shap: one array per class
        shap_values = np.stack(shap_values, axis=-1)
    values = np.asarray(shap_values)
    if values.ndim == 2:  # binary problem: a single output
        return values
    return values[np.arange(values.shape[0]), :, class_idx]


def _strip_punct(word: str) -> str:
    return "".join(c for c in word if c.isalnum() or c in "-_.").strip("-_.")


def _word_contributions(
    question: str,
    values: np.ndarray,
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
) -> dict[str, float]:
    """Fold one question's SHAP values (word block then char block) into readable tokens."""
    n_word = len(word_vec.vocabulary_)
    word_vals, char_vals = values[:n_word], values[n_word:]
    contrib: dict[str, float] = defaultdict(float)

    # Word features present in the question: unigrams and bigrams, as they are.
    for token in set(word_vec.build_analyzer()(question)):
        idx = word_vec.vocabulary_.get(token)
        if idx is not None:
            contrib[token] += float(word_vals[idx])

    # Char n-grams: char_wb splits the preprocessed text on whitespace, so do the same.
    char_analyzer = char_vec.build_analyzer()
    words = char_vec.build_preprocessor()(question).split()
    grams_per_word = [Counter(char_analyzer(w)) for w in words]
    totals: Counter = Counter()
    for grams in grams_per_word:
        totals.update(grams)
    for word, grams in zip(words, grams_per_word, strict=True):
        key = _strip_punct(word)
        if not key:
            continue
        for gram, count in grams.items():
            idx = char_vec.vocabulary_.get(gram)
            if idx is not None:
                contrib[key] += float(char_vals[idx]) * count / totals[gram]
    return dict(contrib)


def _contributions(model: Pipeline, questions: list[str]) -> list[dict[str, float]]:
    union, word_vec, char_vec, clf = _parts(model)
    x = union.transform(questions).toarray()
    class_idx = clf.predict_proba(x).argmax(axis=1)
    values = _class_values(_explainer(model, x.shape[1]).shap_values(x), class_idx)
    return [
        _word_contributions(q, row, word_vec, char_vec)
        for q, row in zip(questions, values, strict=True)
    ]


def explain_question(model: Pipeline, question: str, top_n: int = 8) -> list[tuple[str, float]]:
    """Words (and word bigrams) of `question` with their SHAP values for the predicted class.

    Char n-gram contributions are folded into the words that contain them (see
    the module docstring). Sorted by contribution, most positive first.
    """
    contrib = _contributions(model, [question])[0]
    ranked = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return [(token, float(value)) for token, value in ranked]


def save_shap_summary(
    model: Pipeline, df: pd.DataFrame, path: str | Path, max_display: int = 20
) -> Path:
    """Bar chart of mean |SHAP| per word (predicted class of each row) saved as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = pd.DataFrame(_contributions(model, df["question"].tolist())).fillna(0.0)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(
        table.to_numpy(),
        feature_names=list(table.columns),
        plot_type="bar",
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP: palavras mais influentes (classe prevista)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")
    return path
