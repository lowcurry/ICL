import argparse
import json
from collections import defaultdict
from dataclasses import asdict, replace
from statistics import mean, stdev

from icl.config import add_arguments, config_from_args, read_config
from icl.experiment import Resources, new_run_id, run_experiment, write_json
from icl.metrics import paired_difference
from icl.records import TARGETS
from offline_utils import resolve_project_path


def single_main():
    parser = argparse.ArgumentParser(description="Train and evaluate cross-task ICL exemplar selection")
    add_arguments(parser)
    args = parser.parse_args()
    result = run_experiment(config_from_args(args), data_only=args.data_only)
    if args.data_only:
        print(json.dumps(result, indent=2, ensure_ascii=False))


def suite_spec(suite, single_target):
    targets = [single_target] if single_target else suite.get("targets", list(TARGETS))
    seeds = suite.get("seeds")
    variants = suite.get("experiments", {"default": {}})
    if not targets or len(set(targets)) != len(targets) or any(target not in TARGETS for target in targets):
        raise ValueError("Suite must define distinct supported targets")
    if seeds is not None and (not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds)):
        raise ValueError("Suite seeds must be a nonempty list of distinct integers")
    if not variants or any(not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name)
                           for name in variants):
        raise ValueError("Experiment names may use only letters, digits, underscores and hyphens")
    return targets, seeds, variants


def batch_main():
    parser = argparse.ArgumentParser(description="Run paired comparisons or reuse models across targets")
    add_arguments(parser)
    parser.add_argument("--suite", type=str, help="YAML experiment matrix")
    args = parser.parse_args()
    if args.suite and args.config:
        parser.error("Use --suite or --config")
    if args.suite:
        args.config = resolve_project_path(args.suite)
    base = config_from_args(args, k=1)
    suite = read_config(args.config) if args.config else {}
    target = getattr(args, "target_dataset_name", None) or suite.get("defaults", {}).get("target_dataset_name")
    if args.config and "experiments" not in suite and "target_dataset_name" in suite and target is None:
        target = base.target_dataset_name
    targets, seeds, variants = suite_spec(suite, target)
    cli_seed = getattr(args, "seed", None)
    seeds = [cli_seed] if cli_seed is not None else seeds or [base.seed]
    reference = suite.get("reference")
    if reference and reference not in variants:
        parser.error("Suite reference must name one of its experiments")
    registry = []
    for name, overrides in variants.items():
        forbidden = {"target_dataset_name", "target_pool_size", "eval_sampling", "sample_seed", "seed",
                     "dataset_root", "results_dir", "output_mode"}
        if forbidden.intersection(overrides):
            parser.error(f"{name}: evaluation sample protocol must be shared across suite experiments")
        registry.append((name, replace(base, **overrides).validate()))
    resources = Resources()
    output = resolve_project_path(base.results_dir) / new_run_id()
    predictions = defaultdict(dict)
    results = []
    for dataset in targets:
        for name, config in registry:
            for seed in seeds:
                cfg = replace(config, target_dataset_name=dataset, seed=seed)
                dest = output / dataset / name / f"seed-{seed}"
                result = run_experiment(cfg, resources, dest, data_only=args.data_only)
                if args.data_only:
                    audit = result["audit"]
                    print(json.dumps({"experiment": name, "dataset": dataset, "seed": seed,
                                      "eval": len(audit["evaluation_ids"]), "train": len(audit["training_ids"]),
                                      "annotated_train": audit["annotated_training"],
                                      "dev": len(audit["dev_ids"]), "source": audit["source"]}, ensure_ascii=False))
                    continue
                predictions[dataset, name][seed] = result["predictions"]
                results.append({"dataset": dataset, "variant": name, "seed": seed,
                                "result_directory": result.get("directory"), **result["metrics"]})
    if args.data_only:
        return
    series = []
    comparisons = []
    for dataset in targets:
        for name, _ in registry:
            group = [row for row in results if row["dataset"] == dataset and row["variant"] == name]
            aggregate = {}
            for field in ("accuracy", "macro_f1", "nll", "brier", "ece", "mean_exemplar_cosine",
                          "mean_latency_ms", "training_seconds", "reward_score_requests", "eval_score_requests"):
                values = [row[field] for row in group]
                aggregate[field] = {"mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None}
            series.append({"dataset": dataset, "variant": name, "runs": len(group), "metrics": aggregate})
            if reference and name != reference:
                comparison = paired_difference(predictions[dataset, reference], predictions[dataset, name])
                comparisons.append({"dataset": dataset, "reference": reference, "comparison": name, **comparison})
    report = {"config": asdict(base), "run_metrics": results, "aggregate": series, "paired": comparisons}
    if base.output_mode == "full":
        write_json(output / "suite-summary.json", report)
        print(f"Suite report: {output / 'suite-summary.json'}")
    else:
        print(json.dumps(report, ensure_ascii=False))
