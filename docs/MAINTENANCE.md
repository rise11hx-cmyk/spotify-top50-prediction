# Maintenance, limitations and citation\n\n> This page carries the release metadata that the frozen `README.md` does not. The README is byte-pinned in `FILE_MANIFEST.json`; changing it would invalidate the v1.0.0 manifest check. A future documentation release can fold these sections into the README and regenerate the manifest.\n## Verification status

| What | How | Result |
| --- | --- | --- |
| Frozen evidence | `python repro/check_publication.py --manifest` | 118 manifest files, 21 metrics, 440 profile outcomes reconciled |
| Refit acceptance | `python -m unittest discover -s Bonus/audit -p "test_*.py"` | 5 tests |
| Release contract | `python -m unittest discover -s tests` | files, links, dependency pins, license |
| CI | GitHub Actions `verify` | Python 3.11, 3.12, 3.13 |

`repro/check_publication.py` uses the standard library only; it does not install packages or train models.

## Limitations

- One frozen chart snapshot (v173, 2017-01-01 to 2026-11-20). A fresh Kaggle download will not reproduce these numbers.
- The design is observational and time-ordered. Results describe association under the stated folds, not a causal effect of any feature.
- The 2025-2026 period was examined after the 2024 evaluation; it is a later hold-out, not a preregistered test.
- The monitoring comparison is retrospective. Notice times are computed from chart history, not from a deployed alerting system.
- Exact retraining and per-track verification require an authorized coursework edition with the original handoffs. The public companion covers aggregate reproduction and frozen-evidence checks.

## License

Code and documentation: MIT (see [LICENSE](../LICENSE)). The chart archive remains CC BY-SA 4.0 by its original author, and the TabICLv2 checkpoint remains BSD-3-Clause; see [NOTICE.md](../NOTICE.md) and [data and model access](DATA_AND_MODELS.md). These licenses are separate: the MIT grant does not relicense upstream data or weights.

## Maintenance

- Issues are for reproduction problems and documentation errors. Use the reproduction template and include OS, Python version, exact command and full output.
- Pull requests should change one thing, keep `python repro/check_publication.py --manifest` green, and add a test when behavior changes.
- The `v1.0.0` release and its assets are frozen. Documentation and CI updates ship as a new tag.
- This is a research release, not a maintained library; there is no response-time guarantee.

## Citation

```bibtex
@software{hu2026spotifytop50,
  title  = {Spotify Top 50 Prediction: Early Prediction of Spotify Global Top 50 Entry},
  author = {Hu, Xing and Gao, Xiaohan and Lin, Yanze},
  year   = {2026},
  version = {1.0.0},
  url    = {https://github.com/rise11hx-cmyk/spotify-top50-prediction}
}
```

A machine-readable record is in [CITATION.cff](../CITATION.cff).
