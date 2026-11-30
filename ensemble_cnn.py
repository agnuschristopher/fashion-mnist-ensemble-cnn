"""Ensemble of CNNs vs. a single CNN on Fashion-MNIST (first 50 train / 50 test records)."""
import json
import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers


def load_data(n_records=50, val_size=0.2, seed=42):
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    # Use only the first n_records of each split
    x_train, y_train = x_train[:n_records], y_train[:n_records]
    x_test, y_test = x_test[:n_records], y_test[:n_records]

    # Normalize to [0, 1] and reshape to (28, 28, 1)
    x_train = (x_train.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
    x_test = (x_test.astype("float32") / 255.0).reshape(-1, 28, 28, 1)

    # Train / validation split
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=val_size, random_state=seed
    )
    return x_tr, y_tr, x_val, y_val, x_test, y_test


def build_model():
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def accuracy(probs, y):
    return float(np.mean(np.argmax(probs, axis=1) == y))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-records", type=int, default=50)
    p.add_argument("--n-models", type=int, default=5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    x_tr, y_tr, x_val, y_val, x_test, y_test = load_data(args.n_records, seed=args.seed)
    print(f"train={len(x_tr)} val={len(x_val)} test={len(x_test)}")

    # ---- Ensemble: bootstrap-aggregated CNNs ----
    val_probs, test_probs = [], []
    for i in range(args.n_models):
        idx = rng.choice(len(x_tr), size=len(x_tr), replace=True)  # sample with replacement
        model = build_model()
        model.fit(x_tr[idx], y_tr[idx], epochs=args.epochs, verbose=0)
        val_probs.append(model.predict(x_val, verbose=0))
        test_probs.append(model.predict(x_test, verbose=0))
        print(
            f"model {i + 1}/{args.n_models}: "
            f"val={accuracy(val_probs[-1], y_val):.3f} test={accuracy(test_probs[-1], y_test):.3f}"
        )

    ens_val = accuracy(np.mean(val_probs, axis=0), y_val)  # average probabilities
    ens_test = accuracy(np.mean(test_probs, axis=0), y_test)

    # ---- Single model on the full training set ----
    single = build_model()
    single.fit(x_tr, y_tr, epochs=args.epochs, verbose=0)
    single_val = accuracy(single.predict(x_val, verbose=0), y_val)
    single_test = accuracy(single.predict(x_test, verbose=0), y_test)

    results = {
        "config": vars(args),
        "sizes": {"train": len(x_tr), "val": len(x_val), "test": len(x_test)},
        "ensemble": {"val_accuracy": ens_val, "test_accuracy": ens_test},
        "single": {"val_accuracy": single_val, "test_accuracy": single_test},
    }

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    table = (
        "| Model | Validation Accuracy | Test Accuracy |\n"
        "|---|---|---|\n"
        f"| Ensemble ({args.n_models} CNNs) | {ens_val:.4f} | {ens_test:.4f} |\n"
        f"| Single CNN | {single_val:.4f} | {single_test:.4f} |\n"
    )
    (out / "results.md").write_text(table)
    print("\n" + table)


if __name__ == "__main__":
    main()