"""Non-neural baseline: weighted word counts (TF-IDF) and logistic regression.

It sees the same 10,000-word vocabulary as the networks but reads the whole review.
Settings are chosen on validation accuracy only.
"""
import json
import os
import warnings

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import data

warnings.filterwarnings("ignore", message=".*deprecated in version 1.10.*")


def as_text(reviews):
    return [" ".join(map(str, review)) for review in reviews]


def main():
    sets, scores, best = data.load(), {}, None
    train, val = as_text(sets["train"][0]), as_text(sets["val"][0])
    for name, longest in (("words", 1), ("words_and_pairs", 2)):
        vectorizer = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, longest),
                                     min_df=3, sublinear_tf=True)
        x, x_val = vectorizer.fit_transform(train), vectorizer.transform(val)
        for c in (1, 3, 10, 30):
            classifier = LogisticRegression(C=c, max_iter=1000).fit(x, sets["train"][1])
            score = data.accuracy(classifier.predict_proba(x_val)[:, 1], sets["val"][1])
            scores[f"{name}_C{c}"] = score
            print(f"{name:16} C={c:<3} validation {score:.4f}", flush=True)
            if best is None or score > best[0]:
                best = (score, f"{name}_C{c}", make_pipeline(vectorizer, classifier),
                        classifier.predict_proba(x_val)[:, 1])
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    joblib.dump(best[2], "models/baseline.joblib", compress=3)
    # Does a score of 70 really mean about 70% positive? The demo shows this score out of 100.
    bands = {}
    for low in range(0, 100, 20):
        rows = np.clip(best[3] * 100 // 20 * 20, 0, 80) == low
        bands[f"{low}-{low + 20}"] = {"reviews": int(rows.sum()), "actually_positive": float(sets["val"][1][rows].mean())}
    with open("results/baseline_validation.json", "w") as f:
        json.dump({"chosen": best[1], "validation_accuracy": scores, "score_bands": bands}, f, indent=1)


if __name__ == "__main__":
    main()
