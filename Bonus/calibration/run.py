"""Fit C-only probability maps and evaluate them with paired calendar resampling."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
MODELS = ("LR_06", "MLP", "TabM", "TabICLv2")
BANDS = (0, .02, .05, .1, .2, .5, 1)
DRAWS = 2000


def fitted_map(z, y, slope_free, weights=None):
    """MLE; use logaddexp so very small risks have finite binary log loss."""
    if weights is None:
        weights = np.ones(len(y))
    if min(weights[y == 0].sum(), weights[y == 1].sum()) == 0:
        raise ValueError("Both classes are needed for estimation.")
    weights = weights / weights.sum()

    def objective(params):
        slope = params[1] if slope_free else 1.
        eta = params[0] + slope*z
        residual = weights*(expit(eta)-y)
        error = weights @ (np.logaddexp(0., eta) - y*eta)
        grad = [residual.sum(), residual @ z] if slope_free else [residual.sum()]
        return error, np.array(grad)

    fit = minimize(objective,[0., 1.] if slope_free else [0.],jac=True,method="BFGS",
                   options={"gtol":1e-8})
    if np.max(np.abs(fit.jac)) > 1e-6:
        raise RuntimeError(f"Calibration fit failed: {fit.message}")
    return float(fit.x[0]), float(fit.x[1]) if slope_free else 1.


def month_draws(dates, rng):
    months = pd.PeriodIndex(dates,freq="M")
    calendar = pd.period_range(months.min(),months.max(),freq="M")
    counts = rng.multinomial(len(calendar),np.full(len(calendar),1/len(calendar)),size=DRAWS)
    return counts[:,calendar.get_indexer(months)].astype("int16")


def losses(z, y):
    return np.square(expit(z)-y), np.logaddexp(0., z)-y*z


def main():
    OUT.mkdir(exist_ok=True)
    scores = pd.read_csv(HERE.parent/"results/day7_scores.csv.gz",float_precision="round_trip")
    metrics, bins, intervals, records = [], [], [], []
    maps = {}
    for name in MODELS:
        data = scores[scores.model.eq(name)].sort_values("track_id")
        assert data.track_id.is_unique and data.score.between(0,1,inclusive="neither").all()
        c = data[data.split.eq("C")]
        zc, yc = logit(c.score.to_numpy()), c.y.to_numpy()
        assert len(c)==687 and yc.sum()==35
        params = {"raw":(0.,1.),"C_intercept":fitted_map(zc,yc,False),
                  "C_logistic":fitted_map(zc,yc,True),"C_prevalence":(float(logit(yc.mean())),0.)}
        if name == "LR_06":
            params["inverse_weight"] = (-np.log(2.),1.)
        maps[name] = params
        rng = np.random.default_rng(4073)
        fit_draws = []
        for weights in month_draws(c.prediction_date,rng):
            try:
                fit_draws.append(fitted_map(zc,yc,True,weights))
            except (RuntimeError,ValueError):
                fit_draws.append((np.nan,np.nan))
        fits = np.array(fit_draws)
        for split in "DE":
            g = data[data.split.eq(split)]
            z, y = logit(g.score.to_numpy()), g.y.to_numpy()
            cut = logit(g.threshold.unique().item())
            for method,(a,b) in params.items():
                eta = a+b*z
                p = expit(eta) if method!="raw" else g.score.to_numpy()
                alert_check = None
                if method != "C_prevalence":
                    assert b>0 and np.array_equal(eta >= a+b*cut, g.alert.astype(bool))
                    np.testing.assert_allclose(average_precision_score(y,p),average_precision_score(y,g.score),atol=1e-12)
                    alert_check = expit(a+b*cut)
                metrics.append(dict(model=name,split=split,method=method,n=len(g),hits=y.sum(),expected=p.sum(),
                    observed_rate=y.mean(),mean_forecast=p.mean(),brier=brier_score_loss(y,p),
                    log_loss=log_loss(y,p),equivalent_alert_threshold=alert_check))
                rec = g[["track_id","prediction_date","y"]].assign(model=name,split=split,method=method,probability=p)
                records.append(rec)
                for low, high in zip(BANDS,BANDS[1:]):
                    mask = (p>=low) & ((p<high) if high<1 else (p<=high))
                    bins.append(dict(model=name,split=split,method=method,lower=low,upper=high,
                        tracks=mask.sum(),hits=y[mask].sum(),expected=p[mask].sum()))

            test_weights = month_draws(g.prediction_date,rng)
            valid = np.isfinite(fits).all(axis=1) & (test_weights.sum(axis=1)>0)
            weights = test_weights[valid]
            slopes = fits[valid,1,None]
            resampled = fits[valid,0,None] + slopes*z
            a,b=params["C_logistic"]
            for metric,boot_loss,base_loss,fitted_loss in zip(("brier","log_loss"),losses(resampled,y),losses(z,y),losses(a+b*z,y)):
                d = (weights*(boot_loss-base_loss)).sum(axis=1)/weights.sum(axis=1)
                lo,hi=np.quantile(d,[.025,.975])
                intervals.append(dict(model=name,split=split,metric=metric,contrast="C_logistic minus raw",
                    estimate=(fitted_loss-base_loss).mean(),low95=lo,high95=hi,valid=len(d),draws=DRAWS))
    pd.DataFrame(metrics).to_csv(OUT/"scores.csv",index=False)
    pd.DataFrame(bins).to_csv(OUT/"risk_bands.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"paired_uncertainty.csv",index=False)
    pd.concat(records).to_csv(OUT/"probabilities.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (OUT/"maps.json").write_text(json.dumps(maps,indent=2),encoding="utf-8")
    print("Saved C-only maps, D/E forecast comparisons and month-resampling intervals.")


if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    main()
