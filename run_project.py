"""Verify the release manifest and run analyses in a new directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

from materialize_inputs import restore

ROOT = Path(__file__).resolve().parent


def verify_files():
    manifest = json.loads((ROOT / "FILE_MANIFEST.json").read_text(encoding="utf-8"))
    for name, info in manifest.items():
        file = (ROOT / name).resolve()
        if not file.is_relative_to(ROOT) or not file.is_file():
            raise ValueError(f"Missing or invalid release path: {name}")
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if file.stat().st_size != info["bytes"] or actual != info["sha256"]:
            raise ValueError(f"Release member changed: {name}")
    print(f"Verified {len(manifest)} release files by SHA-256.", flush=True)


def run(script, cwd, *args, extra_env=None):
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONOPTIMIZE="0", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("STAT4073_REFIT_REFERENCE", None)
    env.update(extra_env or {})
    subprocess.run([sys.executable, "-X", "utf8", str(script), *map(str, args)],
                   cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--refit-clusters", action="store_true")
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    verify_files()
    if args.manifest_only:
        return
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(mkdtemp(prefix="main-", dir=args.runs_dir.resolve()))
    print(f"Run directory: {scratch}", flush=True)
    for name in ("source", "evidence", "report"):
        shutil.copytree(ROOT / name, scratch / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("Bonus/results/day7_metrics.csv", "Bonus/monitoring/results/policy_metrics.csv"):
        destination = scratch / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    shutil.copy2(ROOT / "duplicate_files.json", scratch)
    restore(scratch, ROOT)
    source = scratch / "source"
    first, second, third = (source / stage for stage in ("stage1", "stage2", "stage3"))
    run(source / "verify_submission.py", scratch)
    run(first / "src/check_stage1.py", first)
    if args.rebuild:
        rebuilt_first = scratch / "regenerated_stage1"
        rebuilt_inputs = scratch / "regenerated_stage2_inputs"
        run(first / "src/stage1.py", first, "--output", rebuilt_first)
        run(ROOT / "repro/compare.py", scratch, "stage1", first / "stage1", rebuilt_first)
        shutil.copytree(second / "inputs", rebuilt_inputs)
        for target in rebuilt_first.iterdir():
            if (rebuilt_inputs / target.name).is_file():
                shutil.copyfile(target, rebuilt_inputs / target.name)
        run(second / "run_stage2.py", second, "--inputs", rebuilt_inputs,
            "--frozen-inputs", second / "inputs")
        run(ROOT / "repro/compare.py", scratch, "stage2", ROOT / "source/stage2/results", second / "results")
        # The Stage 2 scorer should consume the same verified rebuilt features.
        second_inputs = second / "inputs"
        second_inputs.rename(second / "frozen_inputs")
        rebuilt_inputs.rename(second_inputs)
    run(second / "verify_and_plot.py", second)
    reference = {}
    if args.refit_clusters:
        reference = {"STAT4073_REFIT_REFERENCE": str(ROOT / "source/stage3/results/clustering/frozen_model.json")}
        run(third / "code/run_clustering.py", third)
    if args.rebuild or args.refit_clusters:
        for name in ("run_alignment.py", "run_profiles_and_paths.py"):
            run(third / "code" / name, third)
    run(third / "code/validate_results.py", third, extra_env=reference)
    if args.refit_clusters:
        run(ROOT / "repro/compare.py", scratch, "stage3", ROOT / "source/stage3/results", third / "results")
    if args.evidence:
        run(source / "build_report_evidence.py", scratch)
        run(source / "make_report_figures.py", scratch)
    print("All requested checks passed.", flush=True)


if __name__ == "__main__":
    main()
