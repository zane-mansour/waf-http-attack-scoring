from waf_scoring.pipeline import evaluate


if __name__ == "__main__":
    metrics = evaluate("data", "results")
    primary = metrics["proposed_char_logistic"]["primary_test"]
    baseline = metrics["baseline_word_logistic"]["primary_test"]
    latency = metrics["proposed_char_logistic"]["latency_ms_cpu"]
    print(
        "Proposed char TF-IDF + logistic: "
        f"recall={primary['recall']:.4f}, fpr={primary['fpr']:.4f}, "
        f"precision={primary['precision']:.4f}, roc_auc={primary['roc_auc']:.4f}"
    )
    print(
        "Word baseline: "
        f"recall={baseline['recall']:.4f}, fpr={baseline['fpr']:.4f}, "
        f"precision={baseline['precision']:.4f}, roc_auc={baseline['roc_auc']:.4f}"
    )
    print(f"CPU latency: p50={latency['p50_ms']:.2f} ms, p99={latency['p99_ms']:.2f} ms")
