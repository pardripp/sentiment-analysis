"""Packs the trained models into web/model.js so the demo runs in the browser with no server."""
import base64
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import joblib
import numpy as np
import tensorflow as tf

import data

NAMES = {"simple_rnn": "Original RNN", "gru": "GRU", "lstm": "LSTM", "bigru": "Bidirectional GRU"}

KINDS = {tf.keras.layers.SimpleRNN: "rnn", tf.keras.layers.GRU: "gru", tf.keras.layers.LSTM: "lstm"}


def pack(array, kind="<f4"):
    return base64.b64encode(np.asarray(array).astype(kind).tobytes()).decode()


def quantize(array):
    """16-bit integers plus one scale: half the size, and too fine to change a prediction."""
    scale = float(np.abs(array).max() / 32767)
    return {"scale": scale, "data": pack(np.round(array / scale), "<i2")}


def export_network(path):
    model = tf.keras.models.load_model(path)
    embedding = next(l for l in model.layers if isinstance(l, tf.keras.layers.Embedding)).get_weights()[0]
    dense = model.layers[-1].get_weights()
    recurrent = next(l for l in model.layers if isinstance(
        l, (tf.keras.layers.SimpleRNN, tf.keras.layers.GRU, tf.keras.layers.LSTM, tf.keras.layers.Bidirectional)))
    if isinstance(recurrent, tf.keras.layers.Bidirectional):
        cells = [(recurrent.forward_layer, False), (recurrent.backward_layer, True)]
    else:
        cells = [(recurrent, False)]
    return {
        "size": embedding.shape[1], "embedding": quantize(embedding),
        "cells": [{"type": KINDS[type(c)], "units": c.units,
                   "backwards": b, "kernel": pack(c.get_weights()[0]),
                   "recurrent": pack(c.get_weights()[1]), "bias": pack(c.get_weights()[2])} for c, b in cells],
        "dense": pack(dense[0][:, 0]), "bias": float(dense[1][0]),
    }


def export_baseline():
    vectorizer, classifier = (step for _, step in joblib.load("models/baseline.joblib").steps)
    terms = [list(map(int, t.split())) for t in vectorizer.get_feature_names_out()]
    first = np.array([t[0] for t in terms])
    second = np.array([t[1] if len(t) > 1 else 0 for t in terms])
    order = np.lexsort((second, first))
    documents = 25000 - data.VALIDATION
    frequency = np.round((1 + documents) / np.exp(vectorizer.idf_ - 1) - 1)
    return {"documents": documents, "count": len(terms), "first": pack(first[order], "<u2"),
            "second": pack(second[order], "<u2"), "frequency": pack(frequency[order], "<u2"),
            "weights": quantize(classifier.coef_[0][order]), "bias": float(classifier.intercept_[0])}


def main():
    results = json.load(open("results/test_results.json"))
    chosen, seed, rnn_seed = (results[k] for k in ("chosen_network", "chosen_seed", "simple_rnn_seed"))
    words = [""] * data.VOCAB
    for word, rank in data.word_index().items():
        if rank + data.OFFSET < data.VOCAB:
            words[rank + data.OFFSET] = word
    runs = results["networks"]
    model = {
        "maxlen": data.MAXLEN, "words": words,
        "models": [
            {"id": "baseline", "name": "Word counts", "accuracy": results["baseline_test_accuracy"],
             "baseline": export_baseline()},
            {"id": chosen, "name": NAMES[chosen], "accuracy": runs[chosen][str(seed)]["test_best_epoch"],
             "network": export_network(f"models/{chosen}_s{seed}_best.keras")},
            {"id": "simple_rnn", "name": NAMES["simple_rnn"],
             "accuracy": runs["simple_rnn"][str(rnn_seed)]["test_last_epoch"],
             "network": export_network(f"models/simple_rnn_s{rnn_seed}_last.keras")},
        ],
    }
    with open("web/model.js", "w") as f:
        f.write("globalThis.MODEL=" + json.dumps(model, separators=(",", ":")) + ";\n")
    print(f"web/model.js {os.path.getsize('web/model.js') / 1e6:.1f} MB,", model["models"][0]["baseline"]["count"], "word features")


if __name__ == "__main__":
    main()
