# WAF HTTP Attack Scoring

A reproducible request-scoring baseline for web attack detection, built on 7,000 labeled HTTP requests from [SecureAI-SE/http-attack-requests](https://huggingface.co/datasets/SecureAI-SE/http-attack-requests). The task is binary: distinguish malicious requests from normal requests before downstream rules or human review.

## Summary

- Character n-gram TF-IDF + logistic regression.
- Trained on 4,900 requests, threshold selected on 700 validation requests, evaluated on 1,400 held-out requests.
- **99.25% recall at 0.98% FPR** on the test split at the 0.5% validation FPR target (99.83% precision).
- At the 0.1% validation FPR target, test FPR was **0.49%** with **99.25% recall** (1 false positive / 204 normal requests).
- AUC **0.9987**, average precision **0.9998**.
- Word-only logistic baseline: 98.33% recall at 1.96% FPR, AUC 0.9912.
- CPU scoring latency (TF-IDF + logistic, single request, 1,400 requests): p50 **2.28 ms**, p99 **5.85 ms**. This is not a sub-millisecond serving claim.

## Dataset

- 7,000 full HTTP requests: 4,900 train / 700 validation / 1,400 test.
- Seven labels: normal, sqli, xss, ssrf, ssti, lfi, traversal (1,000 examples per class overall).
- Source: SecureAI-SE/http-attack-requests, CC-BY-4.0. Attack payloads are real; do not use them against systems without authorization.
- The dataset is constructed from real CSIC 2010 benign envelopes, with attack payloads from PayloadsAllTheThings and templated SSRF/SSTI examples. Hostnames are randomized to reduce shortcut learning.

## Method

1. Load the provided train/validation/test parquet splits.
2. Convert labels to binary: normal = 0, any attack = 1.
3. Fit a character n-gram TF-IDF vectorizer (3-5 grams, sublinear TF, maximum 120,000 features) on the training text.
4. Fit a class-balanced logistic regression model.
5. Select the threshold on the validation split for a target benign false-positive rate.
6. Evaluate recall, precision, FPR, AUC, and average precision once on the held-out test split.
7. Benchmark CPU scoring latency per request.

The word-only model uses the same logistic regression on word 1-2 gram TF-IDF features and is reported as a baseline.

## Reproduce

```powershell
python -m pip install -r requirements.txt
python download_data.py
python train.py
python -m unittest discover -s tests -v
```

The repository contains 4 unit tests covering metrics, labeling, and feature construction. The data files are not committed; `download_data.py` fetches the three parquet files. Results are written to `results/metrics.json`.

## Limitations

- This is a binary benign-vs-malicious prototype on a public benchmark, not a production WAF.
- The benchmark's attack classes are payload-driven; real traffic can be adversarial, encrypted, obfuscated, or distribution-shifted.
- A 0.5% validation FPR target produced a 0.98% measured test FPR because the test split is small.
- Latency is single-threaded CPU timing in this environment, not a deployed service SLO.
- No production traffic, customer data, or Cloudflare systems were used.

## Repository layout

- `waf_scoring/` — data loader, metrics, training/evaluation pipeline.
- `tests/` — standard-library unittest tests for metrics, labeling, and feature construction.
- `results/metrics.json` — stored evaluation output.
- `download_data.py` — dataset download script.
- `train.py` — reproducible training and evaluation entry point.

## Attribution

Dataset: [SecureAI-SE/http-attack-requests](https://huggingface.co/datasets/SecureAI-SE/http-attack-requests), CC-BY-4.0. Code in this repository is MIT-licensed.
