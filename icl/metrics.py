from math import log
from statistics import mean

import numpy as np
from sklearn.metrics import f1_score
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def summarize(rows, labels, bins=10):
    if not rows:
        raise ValueError("No evaluation predictions")
    gold = [row["true_label"] for row in rows]
    predicted = [row["pred"] for row in rows]
    indices = [labels.index(label) for label in gold]
    correct = np.array([p == y for p, y in zip(predicted, gold)], dtype=float)
    probs = np.asarray([[row["probabilities"][label] for label in labels] for row in rows])
    confidence = probs.max(axis=1)
    nll = [-log(max(p[i], 1e-12)) for p, i in zip(probs, indices)]
    onehot = np.eye(len(labels))[indices]
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    calibration = []
    for index in range(bins):
        mask = bin_ids == index
        if mask.any():
            calibration.append({"bin": index, "count": int(mask.sum()), "mean_confidence": float(confidence[mask].mean()),
                                "accuracy": float(correct[mask].mean())})
    ece = sum(item["count"] * abs(item["accuracy"] - item["mean_confidence"]) for item in calibration) / len(rows)
    return {
        "n": len(rows), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(gold, predicted, labels=list(labels), average="macro", zero_division=0)),
        "ece": ece, "brier": float(np.square(probs - onehot).sum(axis=1).mean()), "nll": mean(nll),
        "maxprob": float(confidence.mean()), "margin": mean(row["margin"] for row in rows),
        "entropy": mean(row["entropy"] for row in rows),
        "mean_exemplar_cosine": mean(row["exemplar_cosine"] for row in rows),
        "mean_latency_ms": mean(row["latency_ms"] for row in rows),
        "truncated_prompts": sum(row["truncated_prompt"] for row in rows),
        "reliability_bins": calibration,
    }


def paired_difference(reference, comparison, replicates=2000, seed=42):
    """Paired accuracy difference using identical sample IDs and shared seeds."""
    if set(reference) != set(comparison):
        raise ValueError("Paired methods must use identical run seeds")
    points = []
    sample_ids = None
    labels = None
    for run_seed in sorted(reference):
        first = {row["id"]: (row["true_label"], row["correct"]) for row in reference[run_seed]}
        second = {row["id"]: (row["true_label"], row["correct"]) for row in comparison[run_seed]}
        if len(first) != len(reference[run_seed]) or len(second) != len(comparison[run_seed]):
            raise ValueError("Paired predictions contain duplicate IDs")
        if set(first) != set(second) or any(first[i][0] != second[i][0] for i in first):
            raise ValueError("Paired evaluation requires matching sample IDs and gold labels")
        if sample_ids is None:
            sample_ids = sorted(first)
            labels = [first[i][0] for i in sample_ids]
        if set(first) != set(sample_ids) or [first[i][0] for i in sample_ids] != labels:
            raise ValueError("Evaluation sample IDs and labels must be fixed across seeds")
        points.append([int(first[i][1]) - int(second[i][1]) for i in sample_ids])
    delta = np.asarray(points)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        seeds = rng.integers(len(delta), size=len(delta))
        samples = rng.integers(delta.shape[1], size=delta.shape[1])
        draws.append(delta[np.ix_(seeds, samples)].mean())
    return {"reference_minus_comparison_pp": 100 * float(delta.mean()),
            "ci95_pp": (np.quantile(draws, [0.025, 0.975]) * 100).tolist(),
            "n_examples": len(sample_ids), "n_seeds": len(reference)}



def fit_temperature(rows, labels):
    indices = np.asarray([labels.index(row["true_label"]) for row in rows])
    logits = np.log(np.clip([[row["probabilities"][label] for label in labels] for row in rows], 1e-12, 1))
    def nll(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return (logsumexp(scaled, axis=1) - scaled[np.arange(len(rows)), indices]).mean()
    candidate = minimize_scalar(nll, bounds=(log(0.05), log(10)), method="bounded")
    return float(np.exp(candidate.x)) if candidate.success and candidate.fun < nll(0.0) else 1.0


def apply_temperature(rows, labels, temperature):
    calibrated = []
    for row in rows:
        logits = np.log(np.clip([row["probabilities"][label] for label in labels], 1e-12, 1)) / temperature
        probabilities = np.exp(logits - logsumexp(logits))
        ordered = sorted(probabilities, reverse=True)
        calibrated.append(row | {
            "raw_probabilities": row["probabilities"],
            "probabilities": dict(zip(labels, map(float, probabilities))),
            "max_prob": float(ordered[0]), "margin": float(ordered[0] - ordered[1]),
            "entropy": float(-(probabilities * np.log(np.clip(probabilities, 1e-12, 1))).sum()),
        })
    return calibrated
