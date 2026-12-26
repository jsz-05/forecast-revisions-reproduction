"""Rerun all four models on the prepared study data."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MOIRAI_1 = "moirai-1.1-R-base"
MOIRAI_2 = "moirai-2.0-R-small"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chronos-python", default=sys.executable, help="Python with Chronos")
    parser.add_argument("--moirai-python", required=True, help="Python with uni2ts 1.2.0")
    parser.add_argument("--moirai2-python", required=True, help="Python with uni2ts 2.0.0")
    parser.add_argument("--model-root", type=Path, default=ROOT / "models")
    return parser.parse_args()


def run(script, *args, python=sys.executable):
    subprocess.run([python, str(ROOT / "src" / script), *map(str, args)], cwd=ROOT, check=True)


def run_primary(model, python):
    run("run_pauses.py", "--model", model, "--scope", "test", "--full", python=python)
    run("controls.py", "--model", model, "--refresh", python=python)
    run("check_inputs.py", "--model", model, python=python)
    run("oracle.py", "--model", model, python=python)


def run_moirai2(python):
    run("moirai2_interface_check.py", python=python)
    for interface in ("gluonts", "array"):
        run("moirai2_followup.py", "--interface", interface, python=python)
    run("moirai2_repair.py", python=python)


def main():
    args = parse_args()
    start = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    model_root = args.model_root.expanduser().resolve()
    os.environ["FORECAST_MODEL_ROOT"] = str(model_root)
    os.environ["MOIRAI2_MODEL_ROOT"] = str(model_root)

    # Check all four downloads before starting the first forecast.
    run("download_models.py", "--verify-only", "--model-root", model_root)
    run("download_models.py", "--verify-only", "--model", MOIRAI_2, "--model-root", model_root)
    run("prepare.py")
    run("prepare_air_quality.py")

    primary = {
        "chronos-2": args.chronos_python,
        "chronos-bolt-small": args.chronos_python,
        MOIRAI_1: args.moirai_python,
    }
    for model, python in primary.items():
        run_primary(model, python)
    run("encoding_control.py", python=args.moirai_python)
    run("etf_reference.py", "--infer", python=args.moirai_python)
    run("moirai_sample_check.py", python=args.moirai_python)
    for model in ("chronos-2", MOIRAI_1):
        run("phase_check.py", "--model", model, python=primary[model])
    run("baseline.py")
    run_moirai2(args.moirai2_python)

    models = {**primary, MOIRAI_2: args.moirai2_python}
    for model, python in models.items():
        for study in ("air", "config"):
            run(
                "run_robustness.py",
                "--model",
                model,
                "--study",
                study,
                "--refresh",
                python=python,
            )
        run("pause_controls.py", "--model", model, python=python)

    run("pause_summary.py", "--study", ROOT)
    for script in (
        "analyze_gaps.py",
        "analyze_controls.py",
        "sensitivity.py",
        "analyze_moirai2.py",
        "analyze_robustness.py",
        "audit.py",
        "audit_robustness.py",
    ):
        run(script)

    elapsed = round(time.perf_counter() - start, 2)
    print(json.dumps({"replay_seconds": elapsed, "inference": True}, indent=2))


if __name__ == "__main__":
    main()
