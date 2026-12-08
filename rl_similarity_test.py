"""Single-task accuracy and calibration entry point."""
from dataclasses import replace

from icl.cli import single_main
from icl.config import Config
from icl.experiment import run_experiment


def rl_based_selection(target_dataset_name, model_name, reward_model_name, device, **options):
    if "verbose" in options:
        options["quiet"] = not options.pop("verbose")
    cfg = replace(Config(), target_dataset_name=target_dataset_name, model_name=model_name,
                  reward_model_name=reward_model_name, device=device, **options)
    return 100 * run_experiment(cfg)["metrics"]["accuracy"]


if __name__ == "__main__":
    single_main()
