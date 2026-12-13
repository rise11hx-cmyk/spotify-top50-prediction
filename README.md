# Spotify Top 50 Prediction

**Early Prediction of Spotify Global Top 50 Entry: An Empirical Study of Feature Representation, Model Complexity, and Dynamic Monitoring**

Can a track's first week on the Spotify Global Top 200 tell us whether it will reach the Top 50 soon enough to make an alert useful? We follow a track from its first visible chart day. The first seven consecutive calendar days, including that day, form the observation window. For tracks still outside the Top 50, we predict first entry during the next 21 days.

[Report](Spotify_Top50_Prediction_Report.pdf) · [Evidence map](docs/EVIDENCE.md) · [Install and reproduce](RUNNING.md) · [Data and model access](docs/DATA_AND_MODELS.md) · [Editions](docs/EDITIONS.md) · [v1.0.0 downloads](https://github.com/rise11hx-cmyk/spotify-top50-prediction/releases/tag/v1.0.0)

![Research workflow from chart audit and frozen forecasts to representation tests and monitoring](report/figures/study_map.svg)

## What we found

The frozen v173 Global snapshot contains **722,195** chart rows. After eligibility and temporal checks, the forecasting cohort contains **8,297** track IDs and **440** Top 50 entries. Four forward folds selected logistic regression. Its alert threshold was then chosen on 2023 tracks and held fixed for both evaluation periods.

- **A useful linear baseline.** F1 was **0.667** in 2024 and **0.427** in 2025–2026. The seven-method comparison includes day-7 rank, decision tree, naive Bayes, nearest neighbors, logistic regression, random forest and histogram boosting. TabM and TabICLv2 did not yield consistent improvements over the selected logistic baseline.
- **Representation changes the comparison.** With seven daily measurements, boosting led logistic regression by **0.031** and **0.021** AP in the two periods. With 25 engineered summaries of those observations, logistic regression led by **0.062** and **0.048**. This is evidence about the two models compared under controlled conditions.
- **Fresher observations can matter more than model choice.** In a fixed day-14 risk set in the later period, replacing the first week with the latest seven days increased boosting AP by **0.243**. The comparison shifted again when we changed the representation and at D21. The follow-up is retrospective and keeps the original test periods outside fitting and threshold selection.
- **Extra hits come with a shorter warning.** Weekly review recovered **17** more of 57 later-period breakthroughs, with **31** additional false alerts. The extra hits came with a median of **two chart days** of notice. At the same historical workload and a seven-day notice requirement, day-7 TabICLv2 alerted 17 later hits in time, compared with 13 for weekly logistic review.

![Paired AP differences between histogram boosting and logistic regression under daily and engineered inputs](report/figures/followup_features_web.svg)

## From chart history to a decision

![Seven consecutive calendar days of inputs, followed by the 21-day outcome window and optional weekly reviews](report/figures/prediction_clock.svg)

**Feature engineering.** Movement from rank 176 to 122 tells us more than either rank in isolation. The model separates overall improvement from recent improvement and compares track streams with the same day's rank-50 stream count. Missing chart observations are represented explicitly. Position, momentum, proximity to the threshold and observation stability form the 25-input specification.

**Temporal evaluation and error analysis.** Models train on earlier calendar periods, choose cutoff rules in 2023, and evaluate in 2024 and 2025–2026. Features use information available through D7. Clustering starts only after a successful track enters the Top 50 and aligns its next seven chart days; it explains miss patterns rather than supplying predictor features. Of 46 missed breakthroughs, 21 fell in the sustained profile.

![Frozen AP and F1 for seven methods in 2024 and 2025–2026](report/figures/model_comparison.svg)

**Why test newer models?** TabM shares parameters across neural ensemble members. TabICLv2 conditions a pretrained tabular model on labeled training rows. Both see the same day-7 task. Their results motivated the separate LR/HGB follow-up, where representation and information age could be changed while holding the evaluation target and risk set fixed. The report gives the paired intervals, learning-curve evidence and scope. Its monitoring chapter compares detection, false alerts and usable notice under multiple operating assumptions.

## Repository structure

| Path | Contents |
| --- | --- |
| [`report/`](report/) | Editable LaTeX and publication figures |
| [`source/stage1/`](source/stage1/) | Archive checks, cohort, labels and first-week features |
| [`source/stage2/`](source/stage2/) | Chronological fits, cutoffs and prediction evaluation |
| [`source/stage3/`](source/stage3/) | Post-entry profiles and prediction linkage |
| [`Bonus/`](Bonus/) | TabM, TabICLv2, monitoring and follow-on analyses |
| [`research/`](research/) | Controlled follow-up, sensitivity and aggregate evidence |
| [`repro/`](repro/) | Integrity comparisons, weight recovery and report build |
| [`docs/`](docs/) | Edition scope, evidence sources, availability and reproducibility |

## Quick start

Python 3.11+ is enough to check the companion's hashes, aggregate results and documentation links.

```text
python repro/check_publication.py --manifest
```

Use [the reproduction guide](RUNNING.md) to rebuild the PDF or redraw the aggregate charts. Exact retraining and per-track verification use an authorized coursework edition with the frozen chart snapshot and original handoffs.

## Contributors and references

Hu Xing prepared the archive, cohort and feature engineering and led the advanced-tabular and repeated-alert analyses. Gao Xiaohan developed and evaluated the seven-method prediction pipeline. Lin Yanze developed the post-entry profiles and linked them back to the forecasts. The explanatory follow-up is joint project work, with the original one-third contribution shares retained.

Methods draw on [TabM](https://arxiv.org/abs/2410.24210), [TabICLv2](https://arxiv.org/abs/2602.11139), and [landmarking](https://doi.org/10.1111/j.1467-9469.2006.00529.x). See the [report](Spotify_Top50_Prediction_Report.pdf) for the full bibliography and [data and model licensing](docs/DATA_AND_MODELS.md) for attribution.

## Scope and limitations

- One frozen chart snapshot (v173, 2017-01-01 to 2026-11-20). A fresh download will not reproduce these numbers.
- The design is observational and time-ordered. Results describe association under the stated folds, not a causal effect of any feature.
- The 2025–2026 period was examined after the 2024 evaluation; it is a later hold-out, not a preregistered test.
- The monitoring comparison is retrospective. Notice times are computed from chart history, not from a deployed alerting system.
- Exact retraining and per-track verification require an authorized coursework edition with the original handoffs. This public companion covers aggregate reproduction and frozen-evidence checks.

## License

Code and documentation are MIT (see [LICENSE](LICENSE)). The chart archive remains CC BY-SA 4.0 by its original author, and the TabICLv2 checkpoint remains BSD-3-Clause; see [NOTICE.md](NOTICE.md) and [data and model terms](docs/DATA_AND_MODELS.md). These licenses are separate: the MIT grant does not relicense upstream data or weights.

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

A machine-readable record is in [CITATION.cff](CITATION.cff).
