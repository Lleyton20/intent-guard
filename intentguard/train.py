"""Train both models, calibrate them, pick guardrail thresholds, and evaluate.

    python -m intentguard.train            # full run, writes results/ and artifacts/

Everything that's tuned (temperature, thresholds, the baseline's C, early
stopping) uses the validation split. The test split is used once, at the end.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from intentguard.calibration import expected_calibration_error, fit_temperature, reliability_bins, softmax  # noqa: E402
from intentguard.data import Dataset, Split, load_clinc150  # noqa: E402
from intentguard.guard import IntentGuard  # noqa: E402
from intentguard.models import NgramMLP, TfidfLogReg  # noqa: E402
from intentguard.policy import GuardPolicy, choose_policy, evaluate_policy  # noqa: E402


def _targets(split: Split, labels: list[str]) -> np.ndarray:
    """Class index per example; -1 for out-of-scope."""
    index = {label: i for i, label in enumerate(labels)}
    return np.array([index.get(label, -1) for label in split.labels])


def _latency_ms(model, texts: list[str]) -> dict:
    """Per-message latency, one message at a time, like a live chat."""
    model.logits(texts[:5])  # warm-up
    times = []
    for text in texts:
        start = time.perf_counter()
        model.logits([text])
        times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": statistics.median(times), "p95_ms": float(np.percentile(times, 95))}


def evaluate(model, data: Dataset, args) -> tuple[dict, dict]:
    """Returns (metrics, curves) for one trained model."""
    y_val, y_test = _targets(data.val, model.labels), _targets(data.test, model.labels)
    oos_val, oos_test = y_val < 0, y_test < 0
    logits_val, logits_test = model.logits(data.val.texts), model.logits(data.test.texts)

    temperature = fit_temperature(logits_val[~oos_val], y_val[~oos_val])

    def confidence_and_correct(logits, y, t):
        probs = softmax(logits, t)
        return probs.max(axis=1), probs.argmax(axis=1) == y  # oos rows are never "correct"

    conf_val, correct_val = confidence_and_correct(logits_val, y_val, temperature)
    conf_test, correct_test = confidence_and_correct(logits_test, y_test, temperature)
    raw_conf_test, _ = confidence_and_correct(logits_test, y_test, 1.0)

    policy = choose_policy(conf_val, correct_val, oos_val, args.max_false_decline, args.min_handled_accuracy)
    in_scope = ~oos_test

    metrics = {
        "in_scope_accuracy": float(correct_test[in_scope].mean()),
        "oos_auroc": float(roc_auc_score(oos_test, -conf_test)),
        "ece_before_calibration": expected_calibration_error(raw_conf_test[in_scope], correct_test[in_scope]),
        "ece_after_calibration": expected_calibration_error(conf_test[in_scope], correct_test[in_scope]),
        "temperature": temperature,
        "policy": policy.to_dict(),
        "guard_test": evaluate_policy(policy, conf_test, correct_test, oos_test),
        "guard_val": evaluate_policy(policy, conf_val, correct_val, oos_val),
        "val_in_scope_accuracy": float(correct_val[~oos_val].mean()),
        "val_oos_auroc": float(roc_auc_score(oos_val, -conf_val)),
    }
    curves = {
        "conf_test": conf_test,
        "correct_test": correct_test,
        "raw_conf_test": raw_conf_test,
        "in_scope": in_scope,
    }
    return metrics, curves


def train_baseline(data: Dataset) -> TfidfLogReg:
    """Pick C for the logistic regression by in-scope validation accuracy."""
    in_scope_val = [(t, l) for t, l in zip(data.val.texts, data.val.labels) if l != "oos"]
    best, best_acc = None, -1.0
    for C in (1.0, 10.0, 30.0, 100.0):
        model = TfidfLogReg(C=C).fit(data.train.texts, data.train.labels)
        preds = model.logits([t for t, _ in in_scope_val]).argmax(axis=1)
        acc = float(np.mean([model.labels[p] == l for p, (_, l) in zip(preds, in_scope_val)]))
        print(f"  baseline C={C}: val in-scope accuracy {acc:.4f}")
        if acc > best_acc:
            best, best_acc = model, acc
    return best


def _plot(results: dict, out_dir: Path, guards: dict) -> None:
    names = {"tfidf_logreg": "TF-IDF + logistic regression (scikit-learn)", "pytorch_ngram_mlp": "N-gram MLP (PyTorch)"}

    # Risk-coverage: how accurate the handled messages are as the agent handles more of them.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key, curves in results.items():
        order = np.argsort(-curves["conf_test"])
        correct_sorted = curves["correct_test"][order]
        coverage = np.arange(1, len(order) + 1) / len(order)
        accuracy = np.cumsum(correct_sorted) / np.arange(1, len(order) + 1)
        (line,) = ax.plot(coverage, accuracy, label=names[key])
        handled = (curves["conf_test"] >= guards[key].clarify_below)
        ax.scatter([handled.mean()], [curves["correct_test"][handled].mean()], color=line.get_color(), zorder=3)
    ax.set_xlabel("Share of messages the agent handles on its own (coverage)")
    ax.set_ylabel("Accuracy of handled messages")
    ax.set_title("Test set: accuracy vs. coverage (dots = chosen policy)")
    ax.set_ylim(0.6, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "risk_coverage.png", dpi=150)
    plt.close(fig)

    # Reliability: confidence vs. accuracy before and after temperature scaling.
    fig, axes = plt.subplots(1, len(results), figsize=(6.4 * len(results) / 1.4, 4.2), squeeze=False)
    for ax, (key, curves) in zip(axes[0], results.items()):
        mask = curves["in_scope"]
        for conf, label in ((curves["raw_conf_test"], "before"), (curves["conf_test"], "after temperature scaling")):
            bins = reliability_bins(conf[mask], curves["correct_test"][mask])
            ax.plot([b[0] for b in bins], [b[1] for b in bins], marker="o", markersize=3, label=label)
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect calibration")
        ax.set_title(names[key], fontsize=9)
        ax.set_xlabel("Model confidence")
        ax.set_ylabel("Actual accuracy")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/data_full.json")
    parser.add_argument("--results", default="results")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds for the PyTorch model")
    parser.add_argument("--max-false-decline", type=float, default=0.02)
    parser.add_argument("--min-handled-accuracy", type=float, default=0.98)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = load_clinc150(args.data)
    out_dir, art_dir = Path(args.results), Path(args.artifacts)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"train {len(data.train)} | val {len(data.val)} | test {len(data.test)} | {len(data.intents)} intents")

    report: dict = {"config": vars(args), "models": {}}
    curves_by_model, guards, models = {}, {}, {}
    latency_texts = data.test.texts[::18][:300]

    print("Training TF-IDF + logistic regression ...")
    t0 = time.perf_counter()
    baseline = train_baseline(data)
    train_seconds = time.perf_counter() - t0
    metrics, curves = evaluate(baseline, data, args)
    metrics["C"] = baseline.classifier.C
    metrics["train_seconds_incl_C_search"] = train_seconds
    metrics["latency"] = _latency_ms(baseline, latency_texts)
    report["models"][baseline.name] = metrics
    curves_by_model[baseline.name], models[baseline.name] = curves, baseline

    print("Training PyTorch n-gram MLP ...")
    seed_metrics, first = [], None
    for seed in args.seeds:
        t0 = time.perf_counter()
        model = NgramMLP().fit(data.train.texts, data.train.labels, data.val.texts, data.val.labels, seed=seed)
        train_seconds = time.perf_counter() - t0
        m, c = evaluate(model, data, args)
        m["seed"], m["train_seconds"], m["epochs_trained"] = seed, train_seconds, len(model.history)
        print(f"  seed {seed}: test in-scope accuracy {m['in_scope_accuracy']:.4f}, OOS AUROC {m['oos_auroc']:.4f}, {len(model.history)} epochs")
        seed_metrics.append(m)
        if first is None:
            first, curves_by_model[model.name], models[model.name] = m, c, model
    first = dict(first)
    first["latency"] = _latency_ms(models[NgramMLP.name], latency_texts)
    first["vocab_size"] = len(models[NgramMLP.name].vocab)
    first["parameters"] = sum(p.numel() for p in models[NgramMLP.name].net.parameters())
    first["across_seeds"] = {
        key: {"mean": statistics.mean(m[key] for m in seed_metrics), "std": statistics.pstdev(m[key] for m in seed_metrics)}
        for key in ("in_scope_accuracy", "oos_auroc", "ece_after_calibration")
    }
    first["across_seeds"]["guard_test"] = {
        key: {
            "mean": statistics.mean(m["guard_test"][key] for m in seed_metrics),
            "std": statistics.pstdev(m["guard_test"][key] for m in seed_metrics),
        }
        for key in seed_metrics[0]["guard_test"]
    }
    first["per_seed"] = [{k: m[k] for k in ("seed", "in_scope_accuracy", "oos_auroc", "epochs_trained")} for m in seed_metrics]
    report["models"][NgramMLP.name] = first

    # Default guard model: better average of validation in-scope accuracy and OOS AUROC.
    def val_score(name):
        m = report["models"][name]
        return (m["val_in_scope_accuracy"] + m["val_oos_auroc"]) / 2

    chosen = max(report["models"], key=val_score)
    report["default_guard_model"] = chosen
    report["environment"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "scikit_learn": sklearn.__version__,
        "cpu_threads": torch.get_num_threads(),
    }

    for name in models:
        guards[name] = GuardPolicy(**report["models"][name]["policy"])
    IntentGuard(models[chosen], report["models"][chosen]["temperature"], guards[chosen]).save(art_dir)

    _plot(curves_by_model, out_dir, guards)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Default guard model: {chosen}. Wrote {out_dir}/metrics.json, plots, and {art_dir}/")


if __name__ == "__main__":
    main()
