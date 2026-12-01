"""Train and publish the chronological Ecommerce Checkout LightGBM benchmark."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder

from scripts.benchmark_fraud import evaluate, file_sha256
from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, CHECKOUT_MODEL_NUMERIC, CHECKOUT_SOURCE, checkout_features, checkout_scores


DEFAULT_DATA = Path("data/external/ecommerce_fraud_first_100k.csv")
THRESHOLD = 0.5


def train(input_path, output, workers):
    import lightgbm

    raw = pd.read_csv(input_path)
    times = pd.to_datetime(raw["transaction_time"], utc=True, errors="raise")
    cutoff = times.sort_values(kind="stable").iloc[int(len(raw) * 0.8) - 1]
    train_mask = times.le(cutoff)
    labels = raw["is_fraud"]
    if set(labels[train_mask]) != {0, 1} or set(labels[~train_mask]) != {0, 1}:
        raise ValueError("Checkout train and test must each contain both labels")
    features = checkout_features(raw)
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), list(CHECKOUT_MODEL_NUMERIC)),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CHECKOUT_CATEGORICAL)),
    ], sparse_threshold=1.0)
    model = lightgbm.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=80,
                                    random_state=42, n_jobs=workers, deterministic=True, force_col_wise=True, verbosity=-1)
    model.fit(preprocessing.fit_transform(features.loc[train_mask]), labels[train_mask])
    bundle = {
        "source": CHECKOUT_SOURCE, "version": uuid4().hex, "threshold": THRESHOLD,
        "lightgbm_version": lightgbm.__version__, "model_text": model.booster_.model_to_string(),
        "medians": preprocessing.named_transformers_["numeric"].statistics_.astype(float).tolist(),
        "categories": [[None if pd.isna(value) else str(value) for value in column]
                       for column in preprocessing.named_transformers_["categorical"].categories_],
    }
    test = raw.loc[~train_mask]
    probabilities = checkout_scores(bundle, test)
    original = model.booster_.predict(preprocessing.transform(features.loc[~train_mask]), num_threads=workers)
    np.testing.assert_allclose(probabilities, original, atol=1e-12, rtol=0)
    metrics = evaluate(labels[~train_mask], probabilities >= THRESHOLD)
    digest = file_sha256(input_path)
    report = {
        "dataset": str(input_path), "data_sha256": digest, "model_version": bundle["version"],
        "lightgbm_version": lightgbm.__version__, "threshold": THRESHOLD,
        "train_until": cutoff.isoformat(), "test_start": times.loc[~train_mask].min().isoformat(),
        "counts": {"train": {"transactions": int(train_mask.sum()), "fraud": int(labels[train_mask].sum())},
                   "test": {"transactions": len(test), "fraud": int(labels[~train_mask].sum())}},
        "metrics": {"lightgbm": {**metrics, "accuracy": (metrics["tp"] + metrics["tn"]) / len(test),
                                 "average_precision": float(average_precision_score(labels[~train_mask], probabilities))}},
    }
    output.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=output, delete=False) as stream:
            temporary = Path(stream.name)
            joblib.dump(bundle, stream, compress=3)
        os.replace(temporary, output / "checkout.joblib")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    (output / "checkout_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    train(args.input, args.output_dir, args.workers)


if __name__ == "__main__":
    main()
