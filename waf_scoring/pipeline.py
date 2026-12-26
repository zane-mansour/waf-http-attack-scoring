from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import add_binary_target, load_split
from .metrics import classification_metrics, threshold_at_fpr


def build_char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        max_features=120_000,
    )


def build_word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def build_classifier() -> LogisticRegression:
    return LogisticRegression(
        max_iter=3000,
        C=2.0,
        class_weight="balanced",
    )


def _fit_model(frame, vectorizer):
    texts = frame["request"].fillna("").tolist()
    x = vectorizer.fit_transform(texts)
    model = build_classifier()
    model.fit(x, frame["y"].to_numpy())
    return vectorizer, model


def _scores(vectorizer, model, texts) -> np.ndarray:
    x = vectorizer.transform([str(t) if t is not None else "" for t in texts])
    return model.predict_proba(x)[:, 1]


def _latency_ms(vectorizer, model, texts, warmup: int = 20) -> dict[str, float]:
    samples = [str(t) if t is not None else "" for t in texts]
    for text in samples[:warmup]:
        vectorizer.transform([text])
        model.predict_proba(vectorizer.transform([text]))
    latencies = []
    for text in samples:
        start = time.perf_counter_ns()
        features = vectorizer.transform([text])
        model.predict_proba(features)
        latencies.append((time.perf_counter_ns() - start) / 1_000_000)
    return {
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "max_ms": float(np.max(latencies)),
        "n": len(latencies),
    }


def evaluate(
    data_dir: str | Path,
    results_dir: str | Path,
    target_fprs: tuple[float, ...] = (0.001, 0.005, 0.01),
) -> dict:
    """Train the proposed model and baseline, evaluate on the held-out test split."""
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train = add_binary_target(load_split(data_dir, "train"))
    validation = add_binary_target(load_split(data_dir, "validation"))
    test = add_binary_target(load_split(data_dir, "test"))

    char_vec, char_model = _fit_model(train, build_char_vectorizer())
    val_scores = _scores(char_vec, char_model, validation["request"])
    test_scores = _scores(char_vec, char_model, test["request"])

    word_vec, word_model = _fit_model(train, build_word_vectorizer())
    word_val_scores = _scores(word_vec, word_model, validation["request"])
    word_test_scores = _scores(word_vec, word_model, test["request"])

    primary_fpr = 0.005
    primary_threshold = threshold_at_fpr(validation["y"], val_scores, primary_fpr)
    word_threshold = threshold_at_fpr(validation["y"], word_val_scores, primary_fpr)

    metrics = {
        "dataset": {
            "name": "SecureAI-SE/http-attack-requests (CC-BY-4.0)",
            "splits": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
            },
            "normal_request_total": int((train["label"] == 0).sum() + (validation["label"] == 0).sum() + (test["label"] == 0).sum()),
            "attack_request_total": int((train["label"] != 0).sum() + (validation["label"] != 0).sum() + (test["label"] != 0).sum()),
        },
        "proposed_char_logistic": {
            "features": int(char_vec.transform(train["request"]).shape[1]),
            "primary_target_fpr": primary_fpr,
            "primary_test": classification_metrics(test["y"], test_scores, primary_threshold),
            "test_at_validation_fpr": {},
            "latency_ms_cpu": _latency_ms(char_vec, char_model, test["request"]),
        },
        "baseline_word_logistic": {
            "features": int(word_vec.transform(train["request"]).shape[1]),
            "primary_target_fpr": primary_fpr,
            "primary_test": classification_metrics(test["y"], word_test_scores, word_threshold),
        },
    }

    for target in target_fprs:
        threshold = threshold_at_fpr(validation["y"], val_scores, target)
        metrics["proposed_char_logistic"]["test_at_validation_fpr"][f"{target:.4f}"] = classification_metrics(
            test["y"], test_scores, threshold
        )

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump({"vectorizer": char_vec, "classifier": char_model}, results_dir / "waf_char_logistic.joblib")
    return metrics
