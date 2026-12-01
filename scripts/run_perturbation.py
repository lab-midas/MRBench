"""Run a configured noise, motion, scaling or magnitude experiment."""

import argparse

from cmrbench.experiment.config import ExperimentConfig
from cmrbench.experiment.perturbations import validate_perturbation
from cmrbench.run_experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML with a perturbation section")
    args = parser.parse_args()
    validate_perturbation(ExperimentConfig.load(args.config).perturbation)
    run_experiment(args.config)


if __name__ == "__main__":
    main()
