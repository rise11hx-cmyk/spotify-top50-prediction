# Installation and reproduction

Use Python 3.11 or newer to verify the reviewed source companion and published evidence. This command does not install packages or train any model.

```text
python repro/check_publication.py --manifest
```

To render the figures that use released aggregate tables, use Python 3.12:

```text
python -m pip install -r requirements.txt
python repro/publication_figures.py --aggregate-only --out regenerated_figures
```

With XeLaTeX, rebuild the report with the supplied figures:

```text
python repro/build_report.py --out rebuilt_report.pdf
```

## Reproduce from a coursework edition

Exact retraining and individual-track verification require an authorized copy of an extracted coursework edition. The [input hashes and upstream source](docs/DATA_AND_MODELS.md) identify the required materials. From the coursework root:

```text
python -m pip install -r requirements.txt
python run_project.py
python run_project.py --rebuild --refit-clusters --evidence
python research/run.py --out rerun_research
python research/sensitivity.py --primary rerun_research --out rerun_research/timing_sensitivity
python repro/check_research.py rerun_research
```

Bonus uses its own Python 3.13 environment with `Bonus/requirements.txt` and PyTorch. For the Submission Edition, restore the official checkpoint first. The Full Research Edition already includes it.

```text
python repro/restore_checkpoint.py
python -B Bonus/reproduce.py replay --inputs bonus_inputs
python -B Bonus/reproduce.py retrain --inputs bonus_inputs
```

See `RUNNING.md` in the coursework archive for the detailed model environment, restore instructions and numerical tolerances. [Edition scope](docs/EDITIONS.md) · [Evidence map](docs/EVIDENCE.md).
