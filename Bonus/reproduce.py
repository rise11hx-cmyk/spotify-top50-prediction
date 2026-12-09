"""Check the release, replay saved estimators, or rebuild in a new run directory."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RELEASE = "2026-11-27-r1"

REPLAY = [
    ("frontier/check.py",), ("foundation/run.py", "--replay"), ("monitoring/verify.py",),
]
RETRAIN = [
    ("frontier/train.py", "all"), ("foundation/run.py",), ("monitoring/monitor.py",),
    ("barrier/run.py",), ("audit/check_originals.py", "--refit"), ("frontier/check.py", "--refit"),
    ("foundation/run.py", "--replay"), ("monitoring/verify.py",), ("analysis/reallocate.py",),
    ("analysis/compare.py",), ("analysis/lead_time.py",), ("calibration/run.py",),
    ("coverage/run.py",), ("capacity/run.py",), ("asof/run.py",), ("audit/check_bonus.py",),
    ("capacity/verify.py",), ("coverage/verify.py",), ("audit/check_followup.py",),
]


def load(name):
    return json.loads((ROOT / "release" / name).read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_hashes(base, expected):
    bad = [name for name, sha in expected.items()
           if not (base / name).is_file() or digest(base / name) != sha]
    if bad:
        raise ValueError("Missing or different SHA-256: " + ", ".join(bad))
    return len(expected)


def check_tables():
    groups = defaultdict(list)
    with gzip.open(ROOT / "results/day7_scores.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["split"], row["model"]].append(
                (row["track_id"], int(row["y"]), float(row["score"]), float(row["threshold"]), int(row["alert"])))
    with (ROOT / "results/day7_metrics.csv").open(encoding="utf-8") as f:
        metrics = list(csv.DictReader(f))
    if len(metrics) != len(groups) or len(metrics) != 24:
        raise ValueError("D7 summary keys differ")
    for row in metrics:
        group = groups.pop((row["split"], row["model"]))
        n, pos, alerts = len(group), sum(x[1] for x in group), sum(x[4] for x in group)
        tp = sum(x[1] * x[4] for x in group)
        by_score = defaultdict(list)
        for _, y, score, threshold, alert in group:
            if alert != int(score >= threshold):
                raise ValueError("D7 alert differs at the archived threshold")
            by_score[score].append(y)
        seen = hits = ap = 0
        for score in sorted(by_score, reverse=True):
            labels = by_score[score]
            seen += len(labels)
            hits += sum(labels)
            ap += sum(labels) / pos * hits / seen
        counts = dict(n=n, positives=pos, alerts=alerts, tp=tp, fp=alerts-tp, fn=pos-tp, tn=n-alerts-pos+tp)
        if (len({x[0] for x in group}) != n or any(int(row[k]) != v for k, v in counts.items())
                or abs(float(row["f1"]) - 2*tp/(alerts+pos)) > 1e-12
                or not math.isclose(float(row["ap"]), ap, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"D7 summary mismatch: {row['split']} {row['model']}")
    with (ROOT / "results/day7_paired_intervals.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    design = {(r["split"], r["model"], r["metric"], int(r["block_months"])) for r in rows}
    expected = {(s, m, k, b) for s in ("D", "E") for m in ("TabM", "TabICLv2", "MLP")
                for k in ("AP", "F1") for b in (1, 2)}
    if (design != expected or len(rows) != len(expected)
            or any(r["reference"] != "LR_06" or int(r["replicates"]) != 3000 for r in rows)):
        raise ValueError("Official D7 interval design differs from the release protocol")
    return {"score_rows":sum(int(r["n"]) for r in metrics), "metric_rows":len(metrics),
            "canonical_interval_rows":len(rows)}


def environment(mode):
    packages = {}
    for filename in ["frontier/requirements.txt", "requirements.txt"]:
        for line in (ROOT / filename).read_text().splitlines():
            if "==" not in line or line.startswith("#"):
                continue
            name, pin = line.strip().split("==")
            try:
                installed = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed = None
            packages[name] = {"installed":installed, "required":pin}
    mismatch = [k for k,v in packages.items() if (v["installed"] or "").split("+")[0] != v["required"]]
    incompatible = [k for k in mismatch
                    if not (k == "scikit-learn" and packages[k]["installed"] == "1.7.2")
                    and not (mode == "replay" and k == "matplotlib")]
    return {"python":platform.python_version(), "executable":sys.executable, "platform":platform.platform(),
            "packages":packages, "version_mismatches":mismatch,
            "incompatible":incompatible if mode != "check" else []}


def prepare(run, mode, inputs, filenames):
    dest = run / "Bonus"
    if mode == "replay":
        shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns("release", "__pycache__", "*.pyc"))
    else:
        # A rebuild starts with empty outputs. Only the external foundation checkpoint is reused.
        sources = [*ROOT.glob("*/*.py"), ROOT / "frontier/protocol.json", ROOT / "foundation/config.json",
                   *ROOT.glob("foundation/models/*.ckpt")]
        for src in sources:
            target = dest / src.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
    for name in filenames:
        shutil.copyfile(inputs / name, run / name)
    verify_hashes(run, filenames)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="check", choices=["check","verify","replay","retrain","all"])
    parser.add_argument("--inputs", type=Path, help="Directory with the unchanged original filenames.")
    parser.add_argument("--runs-dir", type=Path, default=ROOT.parent/"Bonus_runs",
                        help="Parent directory for new independent run directories.")
    parser.add_argument("--device", choices=["auto","cpu"], default="auto",
                        help="By default use CUDA when available. cpu hides CUDA from all workers.")
    args = parser.parse_args()
    mode = {"verify":"check", "all":"retrain"}.get(args.mode, args.mode)
    runs = args.runs_dir.resolve()
    if runs.is_relative_to(ROOT):
        parser.error("--runs-dir must be outside the release directory")
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+mode+"-", dir=runs))
    print(f"{mode}: {run}", flush=True)
    record = {"release":RELEASE, "mode":mode, "release_dir":str(ROOT), "run_dir":str(run),
              "requested_device":args.device, "steps":[], "status":"running"}
    audit = run / "run.json"
    def save():
        audit.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    save()
    try:
        if sys.version_info < (3, 11):
            raise RuntimeError("Python 3.11 or later is required; the model environment used Python 3.13.0.")
        frozen = load("frozen_files.json")
        record["release_support_files"] = verify_hashes(ROOT, load("package_files.json"))
        record["frozen_files_before"] = verify_hashes(ROOT, frozen)
        record["D7"] = check_tables()
        record["environment"] = environment(mode)
        known = load("inputs.json")
        directory = (args.inputs or ROOT.parent).resolve()
        if mode == "check" and args.inputs is None:
            needed = {}
        elif mode == "replay":
            needed = {k:v for k,v in known.items() if k.startswith(("Top50", "Spotify_Stage2"))}
        else:
            needed = known
        record["inputs_dir"] = str(directory)
        record["verified_inputs"] = verify_hashes(directory, needed)
        record["input_sha256"] = needed
        if mode != "check":
            bad = record["environment"]["incompatible"]
            if bad:
                raise ValueError("Install the pinned model environment (Bonus/requirements.txt): " + ", ".join(bad))
            work = prepare(run, mode, directory, needed)
            env = {**os.environ, "BONUS_REFERENCE_ROOT":str(ROOT), "PYTHONOPTIMIZE":"0",
                   "PYTHONUTF8":"1", "PYTHONDONTWRITEBYTECODE":"1"}
            if args.device == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            for step in REPLAY if mode == "replay" else RETRAIN:
                log = run / (step[0].replace("/", "-").removesuffix(".py") + ("-replay" if "--replay" in step else "") + ".log")
                entry = {"command":list(step), "log":log.name, "status":"running"}
                record["steps"].append(entry)
                save()
                print(" ".join(step), flush=True)
                with log.open("w", encoding="utf-8") as stream:
                    rc = subprocess.run([sys.executable, "-X", "utf8", "-B", str(work/step[0]), *step[1:]],
                                        cwd=run, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
                entry.update(exit_code=rc, status="passed" if rc == 0 else "failed")
                if rc:
                    raise RuntimeError(f"{step[0]} exited {rc}. See {log}")
        record["status"] = "passed"
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        try:
            record["frozen_files_after"] = verify_hashes(ROOT, load("frozen_files.json"))
        except Exception as exc:
            record.update(status="failed", release_integrity_error=str(exc))
        save()
    print(f"{record['status']}: {audit}", flush=True)
    if record["status"] != "passed":
        print(record.get("error", record.get("release_integrity_error")), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
