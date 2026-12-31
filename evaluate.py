"""Picks the network on validation data, then measures every model once on the test set."""
import concurrent.futures
import glob
import json
import multiprocessing
import os

import numpy as np

import data

NETWORKS = ("simple_rnn", "gru", "lstm", "bigru")


def predict(path):
    """Test-set probabilities of one saved Keras model (runs in its own process)."""
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    x = data.pad(data.load()["test"][0])
    return tf.keras.models.load_model(path).predict(x, batch_size=250, verbose=0)[:, 0]


def histories(name):
    return {int(p.split("_s")[-1][:-5]): json.load(open(p))
            for p in sorted(glob.glob(f"results/history_{name}_s*.json"))}


def main():
    import joblib
    from baseline import as_text
    networks, paths = {}, []
    for name in NETWORKS:
        runs = {}
        for seed, h in histories(name).items():
            best = int(np.argmin(h["val_loss"]))
            runs[seed] = {"best_epoch": best + 1, "val_best_epoch": h["val_accuracy"][best],
                          "val_last_epoch": h["val_accuracy"][-1]}
            paths += [f"models/{name}_s{seed}_{kind}.keras" for kind in ("best", "last")]
        networks[name] = runs
    mean_val = {n: float(np.mean([r["val_best_epoch"] for r in runs.values()]))
                for n, runs in networks.items()}
    chosen = max((n for n in NETWORKS if n != "simple_rnn"), key=mean_val.get)
    # The run used in the demo: the chosen network's best validation accuracy.
    chosen_seed = max(networks[chosen], key=lambda s: networks[chosen][s]["val_best_epoch"])
    # The original-model run used in the demo: the one with the middle validation accuracy.
    rnn = networks["simple_rnn"]
    rnn_seed = sorted(rnn, key=lambda s: rnn[s]["val_last_epoch"])[len(rnn) // 2]

    x, y = data.load()["test"]
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count(), context) as pool:
        predictions = dict(zip([os.path.basename(p)[:-6] for p in paths], pool.map(predict, paths)))
    predictions["baseline"] = joblib.load("models/baseline.joblib").predict_proba(as_text(x))[:, 1]
    for name, runs in networks.items():
        for seed, run in runs.items():
            for kind in ("best", "last"):
                run[f"test_{kind}_epoch"] = data.accuracy(predictions[f"{name}_s{seed}_{kind}"], y)

    # 123 test reviews also appear word for word in the training file. Check they do not matter.
    seen = {tuple(r) for part in ("train", "val") for r in data.load()[part][0]}
    fresh = np.array([tuple(r) not in seen for r in x])
    final = {
        "chosen_network": chosen, "chosen_seed": chosen_seed, "simple_rnn_seed": rnn_seed,
        "mean_validation_accuracy": mean_val, "networks": networks,
        "baseline_test_accuracy": data.accuracy(predictions["baseline"], y),
        "baseline_test_accuracy_without_repeats": data.accuracy(predictions["baseline"][fresh], y[fresh]),
        "test_reviews_repeated_from_training": int((~fresh).sum()),
    }
    json.dump(final, open("results/test_results.json", "w"), indent=1)
    np.savez_compressed("results/test_predictions.npz",
                        **{k: v.astype("float32") for k, v in predictions.items()})
    print("chosen on validation:", chosen, "seed", chosen_seed, mean_val)
    for name, runs in networks.items():
        for kind in ("last", "best"):
            s = [r[f"test_{kind}_epoch"] for r in runs.values()]
            print(f"{name:11}{kind:5} epoch  test mean {np.mean(s):.4f}  min {min(s):.4f}  max {max(s):.4f}")
    print(f"baseline  test {final['baseline_test_accuracy']:.4f}",
          f"without repeats {final['baseline_test_accuracy_without_repeats']:.4f}")


if __name__ == "__main__":
    main()
