"""Trains one neural model:  python src/train.py simple_rnn --seed 1

simple_rnn is the original notebook's model and settings. Only training and validation
data are used here; evaluate.py is the only script that touches the test set.
"""
import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import layers

import data

CONFIGS = {
    "simple_rnn": dict(layer=lambda: layers.SimpleRNN(32), dropout=0.0, batch=32, epochs=5),
    "gru": dict(layer=lambda: layers.GRU(32), dropout=0.3, batch=64, epochs=6),
    "lstm": dict(layer=lambda: layers.LSTM(32), dropout=0.3, batch=64, epochs=6),
    "bigru": dict(layer=lambda: layers.Bidirectional(layers.GRU(32)), dropout=0.3, batch=64, epochs=6),
}


def build(name):
    config = CONFIGS[name]
    stack = [layers.Input((None,)), layers.Embedding(data.VOCAB, 32)]
    if config["dropout"]:
        stack.append(layers.SpatialDropout1D(config["dropout"]))
    stack.append(config["layer"]())
    if config["dropout"]:
        stack.append(layers.Dropout(config["dropout"]))
    stack.append(layers.Dense(1, activation="sigmoid"))
    model = tf.keras.Sequential(stack)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CONFIGS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads; 0 uses all of them")
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(args.threads)
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()

    sets, config = data.load(), CONFIGS[args.model]
    model, tag = build(args.model), f"{args.model}_s{args.seed}"
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    keep_best = tf.keras.callbacks.ModelCheckpoint(
        f"models/{tag}_best.keras", monitor="val_loss", save_best_only=True)
    history = model.fit(
        data.pad(sets["train"][0]), sets["train"][1],
        validation_data=(data.pad(sets["val"][0]), sets["val"][1]),
        epochs=config["epochs"], batch_size=config["batch"], callbacks=[keep_best], verbose=2)
    model.save(f"models/{tag}_last.keras")
    with open(f"results/history_{tag}.json", "w") as f:
        json.dump(history.history, f, indent=1)


if __name__ == "__main__":
    main()
