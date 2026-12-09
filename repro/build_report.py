"""Compile the final report with XeLaTeX and copy out the checked PDF."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    engine = shutil.which("xelatex")
    if engine is None:
        parser.error("XeLaTeX is required. Install a standard TeX Live or MiKTeX distribution.")
    target = args.out.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stat4073-tex-") as work:
        source = Path(work) / "report"
        shutil.copytree(ROOT / "report", source, ignore=shutil.ignore_patterns("main.pdf", "main.log", "*.aux", "*.toc", "*.out"))
        command = [engine, "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        for _ in range(3):
            result = subprocess.run(command, cwd=source, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(result.stdout.decode("utf-8", errors="replace"))
        log = (source / "main.log").read_text(encoding="utf-8", errors="replace")
        for warning in ("undefined references", "undefined citations", "multiply defined", "Label(s) may have changed"):
            if warning in log:
                raise ValueError(f"LaTeX log contains: {warning}")
        if args.log:
            args.log.resolve().write_text(log, encoding="utf-8", newline="\n")
        shutil.copyfile(source / "main.pdf", target)
    print(f"Rebuilt {target}")


if __name__ == "__main__":
    main()
