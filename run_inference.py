"""Rerun all experiments after downloading data and the four pinned models."""

from pathlib import Path
import argparse
import os
import subprocess
import sys
import time
import json

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.set_defaults(inference=True)
    p.add_argument("--chronos-python", default=sys.executable)
    p.add_argument("--moirai-python")
    p.add_argument(
        "--moirai2-python",
        help="Optional separate uni2ts 2.0.0 Python for the post-hoc replication",
    )
    p.add_argument("--model-root", type=Path, default=ROOT / "models")
    args = p.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    env = os.environ.copy()
    env["FORECAST_MODEL_ROOT"] = str(args.model_root.resolve())
    env["MOIRAI2_MODEL_ROOT"] = str(args.model_root.resolve())
    env.setdefault("MPLCONFIGDIR", "/tmp/forecast-contracts-mpl")
    start = time.perf_counter()

    def run(script, *extra, python=None):
        subprocess.run(
            [python or sys.executable, str(ROOT / script), *map(str, extra)],
            cwd=ROOT,
            env=env,
            check=True,
        )

    if args.inference:
        if not args.moirai_python or not args.moirai2_python:
            p.error(
                "Provide --moirai-python and --moirai2-python for the two uni2ts environments"
            )
        run("src/download_models.py", "--verify-only", "--model-root", args.model_root)
        run("src/prepare.py")
        run("src/prepare_air_quality.py")
        for model in ["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base"]:
            python = args.moirai_python if model.startswith("moirai") else args.chronos_python
            run(
                "src/run_pauses.py",
                "--model",
                model,
                "--scope",
                "test",
                "--full",
                python=python,
            )
            # Explicit full inference means replace the control caches too.
            for file in (ROOT / "results").glob(f"control_{model}_*.npz"):
                file.unlink()
            run("src/controls.py", "--model", model, python=python)
            run("src/check_inputs.py", "--model", model, python=python)
            run("src/oracle.py", "--model", model, python=python)
            for file in (ROOT / "results").glob(f"overnight_*_{model}_*.npz"):
                file.unlink()
            for study in ["air", "config"]:
                run("src/run_robustness.py", "--model", model, "--study", study, python=python)
        run("src/encoding_control.py", python=args.moirai_python)
        run("src/etf_reference.py", "--infer", python=args.moirai_python)
        run("src/moirai_sample_check.py", python=args.moirai_python)
        for model, python in [
            ("chronos-2", args.chronos_python),
            ("moirai-1.1-R-base", args.moirai_python),
        ]:
            run("src/phase_check.py", "--model", model, python=python)
        run("src/baseline.py")
        if args.moirai2_python:
            run(
                "src/download_models.py",
                "--verify-only",
                "--model",
                "moirai-2.0-R-small",
                "--model-root",
                args.model_root,
            )
            run("src/moirai2_interface_check.py", python=args.moirai2_python)
            for interface in ["gluonts", "array"]:
                run(
                    "src/moirai2_followup.py",
                    "--interface",
                    interface,
                    python=args.moirai2_python,
                )
            for file in (ROOT / "results").glob("overnight_*_moirai-2.0-R-small_*.npz"):
                file.unlink()
            for study in ["air", "config"]:
                run(
                    "src/run_robustness.py",
                    "--model",
                    "moirai-2.0-R-small",
                    "--study",
                    study,
                    python=args.moirai2_python,
                )
            run("src/moirai2_repair.py", python=args.moirai2_python)
        for model in [
            "chronos-2",
            "chronos-bolt-small",
            "moirai-1.1-R-base",
            "moirai-2.0-R-small",
        ]:
            python = args.chronos_python
            if model.startswith("moirai"):
                python = (
                    args.moirai2_python if model.startswith("moirai-2") else args.moirai_python
                )
            run("src/pause_controls.py", "--model", model, python=python)
        run("src/pause_summary.py", "--study", ROOT)
    for script in [
        "analyze_gaps.py",
        "analyze_controls.py",
        "sensitivity.py",
        "analyze_moirai2.py",
        "analyze_robustness.py",
        "audit.py",
        "audit_robustness.py",
    ]:
        run("src/" + script)
    print(
        json.dumps(
            {
                "replay_seconds": round(time.perf_counter() - start, 2),
                "inference": args.inference,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
