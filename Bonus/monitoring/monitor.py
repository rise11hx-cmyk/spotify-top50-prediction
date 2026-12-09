"""Build, train and replay the D7/D14/D21 Spotify monitoring experiment."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HOME_DIR = Path(__file__).resolve().parent
ARCHIVE_HASH = 'f951aed60ab6cda9ea79c9779f9809a1aab70c147bf7ecee550ab1cc04c8c952'
LANDMARKS = (7, 14, 21)
RATES = (0.015, 0.03, 0.06)
POLICIES = ('base', 'updated', 'rank', 'stale', 'upfront')
FEATURES = [
    'at14', 'at21', 'current_rank', 'current_log_q', 'week_best_rank',
    'week_onchart_days', 'recent_onchart_days', 'week_rank_slope',
    'week_log_q_slope', 'recent_rank_slope', 'recent_log_q_slope',
    'best_rank_to_date', 'days_since_observed',
]


def csv_in(archive, name):
    with archive.open(name) as file:
        return pd.read_csv(file, compression='gzip' if name.endswith('.gz') else None,
                           float_precision='round_trip')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding='utf-8')


def load_archive(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE_HASH, 'Unrecognized source'
    with ZipFile(path) as archive:
        idx = csv_in(archive, 'inputs/sample_index.csv')
        labels = csv_in(archive, 'inputs/labels_21d.csv')
        tracks = idx.merge(labels[['track_id', 'y', 'first_top50_day']],
                           on='track_id', validate='1:1')
        tracks = tracks.loc[tracks.split.isin(list('BCDE'))].set_index('track_id')
        prefix = csv_in(archive, 'inputs/first_week_daily.csv.gz')
        future = csv_in(archive, 'inputs/future_daily.csv.gz')
        panel = pd.concat([prefix, future], ignore_index=True)
        panel = panel.loc[panel.track_id.isin(tracks.index)]
        with ZipFile(io.BytesIO(archive.read('inputs/Spotify_expanded_v173.zip'))) as raw:
            chart = csv_in(raw, 'global_daily.csv')
        threshold = chart.loc[chart['rank'].eq(50)].set_index('date').streams
        assert threshold.index.is_unique
        panel['log_q'] = np.log(panel.streams / panel.date.map(threshold))
        assert panel.log_q.notna().equals(panel.streams.notna())
        assert panel.date.eq(
            (pd.to_datetime(panel.track_id.map(tracks.first_date))
             + pd.to_timedelta(panel.day - 1, unit='D')).dt.strftime('%Y-%m-%d')
        ).all()
        assert panel.notna().groupby(panel.track_id).day.sum().eq(28).all()
        assert not panel.duplicated(['track_id', 'day']).any()
        hits = panel[panel['rank'].le(50)].groupby('track_id').day.min()
        np.testing.assert_equal(hits.reindex(tracks.index).values, tracks.first_top50_day.values)
        np.testing.assert_equal(tracks.y.values, tracks.first_top50_day.notna().astype(int).values)
        # Use only the verified source ZIP's original model. The supplied checks below
        # validate its outputs when running with a different local sklearn patch version.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', InconsistentVersionWarning)
            frozen = joblib.load(io.BytesIO(archive.read('results/models/LR_06.joblib')))
        config = json.loads(archive.read('results/model_config.json').decode('utf-8-sig'))
        original = config['models']['LR_06']
        x = csv_in(archive, 'inputs/features_25.csv').set_index('track_id')
        tracks['stale'] = frozen.predict_proba(x.loc[tracks.index, original['features']])[:, 1]
        ref = csv_in(archive, 'results/predictions_DE.csv').set_index('track_id')
        np.testing.assert_allclose(tracks.loc[ref.index, 'stale'], ref.score, atol=1e-12, rtol=0)
        # On C the marginal score at the maximizing cutoff can differ only in last bits
        # across BLAS versions. Reconcile the threshold in its sorted C score gap.
        original_metrics = csv_in(archive, 'results/metrics_CDE.csv')
        original_metrics = original_metrics.loc[original_metrics.model_id.eq('LR_06')]
        c = tracks.loc[tracks.split.eq('C')].sort_values('stale', ascending=False)
        n_c = int(original_metrics.set_index('split').loc['C', 'alerts'])
        cutoff = float(c.stale.iloc[n_c - 1])
        assert abs(cutoff - original['threshold']) < 1e-12
        tracks['base_alert'] = tracks.stale.ge(cutoff)
        assert tracks.loc[ref.index, 'base_alert'].eq(ref.y_pred.astype(bool)).all()
        for split, group in tracks.groupby('split'):
            if split != 'B':
                expected = original_metrics.set_index('split').loc[split]
                assert group.base_alert.sum() == expected.alerts
                assert group.loc[group.base_alert, 'y'].sum() == expected.tp
    tracks['tie'] = [hashlib.sha256(i.encode('utf-8')).hexdigest() for i in tracks.index]
    return tracks, panel, cutoff


def observed_slope(values):
    """Row-wise OLS against actual day offsets; at least two observed points."""
    ok = np.isfinite(values)
    t = np.arange(values.shape[1])[None, :]
    count = ok.sum(axis=1)
    sx = (ok * t).sum(axis=1)
    sxx = (ok * t**2).sum(axis=1)
    sy = np.nansum(values, axis=1)
    sxy = np.nansum(values * t, axis=1)
    denom = count * sxx - sx**2
    return np.divide(count * sxy - sx * sy, denom, where=denom > 0,
                     out=np.full(len(values), np.nan))


def make_landmark(rows, panel, day):
    """Filter past/contemporaneous first hits using observed ranks; truncate before extraction."""
    history = panel.loc[panel.day.le(day)]
    rp = history.pivot(index='track_id', columns='day', values='rank').loc[rows.index]
    qp = history.pivot(index='track_id', columns='day', values='log_q').loc[rows.index]
    risk = rp.min(axis=1).gt(50)
    assert risk.equals(rows.first_top50_day.fillna(29).gt(day))
    data = rows.loc[risk].copy()
    ranks = rp.loc[risk].to_numpy()
    log_q = qp.loc[risk].to_numpy()
    assert ranks.shape[1] == day
    recent = ranks[:, -7:]
    on = np.isfinite(ranks)
    data['landmark'] = day
    data['landmark_date'] = (
        pd.to_datetime(data.first_date) + pd.Timedelta(days=day - 1)
    ).dt.strftime('%Y-%m-%d')
    data['at14'] = int(day == 14)
    data['at21'] = int(day == 21)
    data['current_rank'] = ranks[:, -1]
    data['current_log_q'] = log_q[:, -1]
    data['week_best_rank'] = pd.DataFrame(recent).min(axis=1).to_numpy()
    data['week_onchart_days'] = on[:, -7:].sum(axis=1)
    data['recent_onchart_days'] = on[:, -3:].sum(axis=1)
    data['week_rank_slope'] = observed_slope(recent)
    data['week_log_q_slope'] = observed_slope(log_q[:, -7:])
    data['recent_rank_slope'] = observed_slope(ranks[:, -3:])
    data['recent_log_q_slope'] = observed_slope(log_q[:, -3:])
    data['best_rank_to_date'] = np.nanmin(ranks, axis=1)  # D1 always observed
    data['days_since_observed'] = np.argmax(on[:, ::-1], axis=1)
    data['rank'] = (201 - data.current_rank).fillna(0)  # ordering, not imputation
    return data.reset_index()


def fit_model(rows):
    model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                          StandardScaler(), LogisticRegression(C=1, max_iter=2000,
                                                              random_state=4073))
    model.fit(rows[FEATURES], rows.y)
    assert model[-1].n_iter_.max() < 2000
    return model


def add_updated(frame, model):
    result = frame.copy()
    result['updated'] = model.predict_proba(frame[FEATURES])[:, 1]
    return result


def score_quality(frame, sources):
    records = []
    for (split, day), rows in frame.groupby(['split', 'landmark']):
        for source in sources:
            records.append(dict(split=split, landmark=day, score=source, n=len(rows),
                                positives=int(rows.y.sum()), prevalence=rows.y.mean(),
                                ap=average_precision_score(rows.y, rows[source]),
                                brier=brier_score_loss(rows.y, rows[source])
                                if source == 'updated' else None))
    return records


def forward_checks(design):
    stats = []
    for year in range(2019, 2023):
        start, end = f'{year}-01-01', f'{year+1}-01-01'
        train = design.loc[design.label_end.lt(start)]
        test = design.loc[design.prediction_date.ge(start) & design.label_end.lt(end)]
        assert set(train.track_id).isdisjoint(test.track_id)
        fitted = fit_model(train)
        for row in score_quality(add_updated(test, fitted), ['rank', 'updated']):
            # Stale official D7 scores use B, so exclude from B-fold comparisons.
            stats.append(dict(fold=year, training_rows=len(train),
                              training_tracks=train.track_id.nunique(),
                              train_latest_label_end=train.label_end.max(), **row))
    return pd.DataFrame(stats)


def round_count(x):
    return int(np.floor(x + 0.5))


def top_cut(rows, score, n):
    assert 0 < n <= len(rows)
    ordered = rows.sort_values([score, 'tie'], ascending=[False, True])
    border = ordered.iloc[n-1]
    return dict(score=score, cutoff=float(border[score]), tie_max=border.tie)


def above(rows, rule):
    s = rows[rule['score']]
    return s.gt(rule['cutoff']) | (s.eq(rule['cutoff']) & rows.tie.le(rule['tie_max']))


def learn_policies(calibration, tracks, base_cutoff):
    all_rules = {}
    for rate in RATES:
        n_per = round_count(rate * len(tracks) / 2)
        for policy in POLICIES:
            alerted = set(tracks.index[tracks.base_alert])
            cuts = {}
            for day in ((7,) if policy == 'upfront' else (14, 21)):
                if policy == 'base':
                    break
                risk = calibration.loc[(calibration.landmark == day)
                                       & ~calibration.track_id.isin(alerted)]
                score = 'stale' if policy == 'upfront' else policy
                cut = top_cut(risk, score, n_per * (2 if policy == 'upfront' else 1))
                new = risk.loc[above(risk, cut), 'track_id']
                assert len(new) == n_per * (2 if policy == 'upfront' else 1)
                alerted.update(new)
                cuts[str(day)] = cut
            all_rules[f'{rate}/{policy}'] = cuts
    return dict(original_d7_cutoff=base_cutoff, rates=list(RATES), primary_rate=0.03,
                tie_rule='SHA256(track_id UTF8), ascending, only for equal scores',
                rules=all_rules)


def replay(scores, tracks, policy, rate, rules, matched=None):
    """Apply rules in temporal order; outcome fields used only after an alert."""
    first = pd.Series(np.nan, index=tracks.index)
    first.loc[tracks.base_alert] = 7
    added = pd.Series(False, index=tracks.index)
    operating = []
    for day in LANDMARKS:
        risk = scores.loc[scores.landmark.eq(day)]
        candidates = risk.loc[risk.track_id.map(first.isna())]
        rule = rules.get(str(day))
        observed_rule = rule
        if rule is not None and matched is not None:
            n = sum(matched.values()) if policy == 'upfront' else matched[day]
            observed_rule = top_cut(candidates, rule['score'], n) if n else None
        if observed_rule is not None:
            new = candidates.loc[above(candidates, observed_rule), 'track_id']
            first.loc[new] = day
            added.loc[new] = True
        first_now = first.index[first.eq(day)]
        operating.append(dict(landmark=day, risk=len(risk), future_hits=int(risk.y.sum()),
                              eligible_extra=len(candidates),
                              eligible_extra_future_hits=int(candidates.y.sum()),
                              extra_alerts=int((first.eq(day) & added).sum()),
                              all_new_alerts=len(first_now),
                              new_tp=int(tracks.loc[first_now,'y'].sum())))
    events = tracks[['split','prediction_date','first_date','label_end','y','first_top50_day',
                     'base_alert']].copy()
    events['policy'] = policy
    events['extra_rate'] = rate
    events['matched'] = matched is not None
    events['alert_day'] = first
    events['extra_alert'] = added
    events['lead_days'] = events.first_top50_day - events.alert_day
    assert events.lead_days.dropna().gt(0).all()
    for row in operating:
        row.update(policy=policy, extra_rate=rate, matched=matched is not None,
                   split=tracks.split.iloc[0])
    return events.reset_index(), operating


def measure(g):
    alert = g.alert_day.notna()
    pos = g.y.eq(1)
    tp = int((alert & pos).sum())
    n = len(g)
    alerts = int(alert.sum())
    positives = int(pos.sum())
    x = g.extra_alert
    extra_leads = g.loc[x,'lead_days'].dropna()
    return dict(n=n, positives=positives, alerts=alerts, tp=tp, fp=alerts-tp,
                fn=positives-tp, tn=n-positives-alerts+tp,
                alerts_per100=100*alerts/n, precision=tp/alerts, recall=tp/positives,
                f1=2*tp/(alerts+positives), extra_alerts=int(x.sum()),
                extra_tp=int((x & pos).sum()), extra_fp=int((x & ~pos).sum()),
                median_lead_days_given_tp=g.lead_days.median(),
                median_extra_lead_days_given_extra_tp=extra_leads.median() if len(extra_leads) else None,
                hits_with_3d_notice=int(g.lead_days.ge(3).sum()),
                hits_with_7d_notice=int(g.lead_days.ge(7).sum()),
                extra_hits_with_3d_notice=int((x & g.lead_days.ge(3)).sum()),
                extra_hits_with_7d_notice=int((x & g.lead_days.ge(7)).sum()))


def uncertainty(events):
    """Resample whole months of D7 enrollment, keeping policy comparisons paired."""
    main = events.loc[events.extra_rate.eq(.03) & events.split.isin(['D','E'])].copy()
    main['comparison'] = np.where(main.matched, main.policy + '_matched', main.policy)
    main['month'] = main.prediction_date.str[:7]
    main['tp'] = (main.y.eq(1) & main.alert_day.notna()).astype(int)
    main['fp'] = (main.y.eq(0) & main.alert_day.notna()).astype(int)
    main['three'] = main.lead_days.ge(3).astype(int)
    rng = np.random.default_rng(4073)
    records = []
    for split, period in main.groupby('split'):
        first = pd.Period(period.prediction_date.min(), freq='M')
        last = pd.Period(period.prediction_date.max(), freq='M')
        months = pd.period_range(first, last, freq='M').astype(str)
        group = period.groupby(['comparison','month'])[['y','tp','fp','three']].sum()
        weights = rng.multinomial(len(months), np.ones(len(months))/len(months), 3000)
        for policy in ['base','upfront','rank','stale','upfront_matched','rank_matched','stale_matched']:
            updated = group.loc['updated'].reindex(months, fill_value=0).values
            compare = group.loc[policy].reindex(months, fill_value=0).values
            outcomes = []
            for w in [np.ones((1,len(months))), weights]:
                au, ac = w @ updated, w @ compare
                ok = au[:,0] > 0
                outcomes.append(dict(
                    delta_recall=(au[ok,1]-ac[ok,1])/au[ok,0],
                    delta_fp_count=au[:,2]-ac[:,2],
                    delta_3d_recall=(au[ok,3]-ac[ok,3])/au[ok,0]))
            for name, values in outcomes[1].items():
                lo, hi = np.quantile(values, [.025,.975])
                records.append(dict(split=split, contrast=f'updated-minus-{policy}',
                                    measure=name, estimate=outcomes[0][name][0],
                                    low=lo, high=hi, months=len(months), draws=len(values)))
    return pd.DataFrame(records)


def calibration_sensitivity(scores, tracks, cutoff):
    """Delete one C enrollment month, recalibrate budgets, and replay a fixed model."""
    c = tracks.loc[tracks.split.eq('C')]
    months = c.prediction_date.str[:7]
    rows = []
    for omit in sorted(months.unique()):
        keep = c.loc[months.ne(omit)]
        reduced = scores.loc[scores.track_id.isin(keep.index)]
        cuts = learn_policies(reduced, keep, cutoff)['rules']
        for split in ['D','E']:
            period = scores.loc[scores.split.eq(split)]
            group = tracks.loc[tracks.split.eq(split)]
            for policy in ['updated','rank','stale','upfront']:
                events, _ = replay(period,group,policy,.03,cuts[f'0.03/{policy}'])
                rows.append(dict(omitted_c_month=omit,calibration_tracks=len(keep),split=split,
                                 policy=policy,**measure(events)))
    return pd.DataFrame(rows)


def main(path, out):
    out.mkdir(exist_ok=True, parents=True)
    tracks, panel, cutoff = load_archive(path)
    frame = pd.concat([make_landmark(tracks,panel,day) for day in LANDMARKS], ignore_index=True)
    b = frame.loc[frame.split.eq('B')]
    forward_checks(b).to_csv(out/'forward_checks.csv', index=False)
    model = fit_model(b)
    joblib.dump(model, out/'landmark_model.joblib', compress=3)
    weights = pd.DataFrame(dict(feature=model[0].get_feature_names_out(FEATURES),
                                standardized_coefficient=model[-1].coef_[0]))
    weights.to_csv(out/'coefficients.csv', index=False)
    score_c = add_updated(frame.loc[frame.split.eq('C')],model)
    rules = learn_policies(score_c, tracks.loc[tracks.split.eq('C')], cutoff)
    write_json(out/'frozen_policies.json',rules)
    scores = add_updated(frame.loc[frame.split.isin(['C','D','E'])],model)
    # The model has no training-fitted identifiers, dates, labels, or alert policies as inputs.
    pd.DataFrame(score_quality(scores,['updated','rank','stale'])).to_csv(
        out/'landmark_ranking.csv', index=False)
    feature_columns = ['track_id','split','landmark','landmark_date','label_end','y',*FEATURES]
    frame[feature_columns].to_csv(out/'landmark_features.csv.gz',index=False)
    scores[['track_id','split','prediction_date','landmark','landmark_date','first_top50_day',
            'y','base_alert','updated','rank','stale']].to_csv(
                out/'landmark_scores.csv.gz',index=False)
    event_files, operating = [], []
    for split, period in scores.groupby('split'):
        group = tracks.loc[tracks.split.eq(split)]
        for rate in RATES:
            for policy in POLICIES:
                result, operational = replay(period,group,policy,rate,rules['rules'][f'{rate}/{policy}'])
                event_files.append(result)
                operating.extend(operational)
                if policy == 'updated':
                    observed = {r['landmark']:r['extra_alerts'] for r in operational}
            if split != 'C' and rate == .03:
                for policy in ['rank','stale','upfront']:
                    result, operational = replay(period,group,policy,rate,
                        rules['rules'][f'{rate}/{policy}'],matched=observed)
                    assert int(result.extra_alert.sum()) == sum(observed.values())
                    event_files.append(result)
                    operating.extend(operational)
    events = pd.concat(event_files, ignore_index=True)
    keys = ['split','extra_rate','policy','matched']
    assert not events.duplicated(['track_id',*keys]).any()
    stats = pd.DataFrame([dict(**dict(zip(keys,k)),**measure(g)) for k,g in events.groupby(keys)])
    events.to_csv(out/'track_policies.csv.gz',index=False)
    stats.to_csv(out/'policy_metrics.csv',index=False)
    pd.DataFrame(operating).to_csv(out/'operations.csv',index=False)
    uncertainty(events).to_csv(out/'paired_month_bootstrap.csv',index=False)
    calibration_sensitivity(scores,tracks,cutoff).to_csv(out/'leave_one_c_month_out.csv',index=False)
    main_events = events.loc[events.extra_rate.eq(.03)&~events.matched&events.y.eq(1)].copy()
    main_events['event_week'] = ((main_events.first_top50_day - 1)//7 + 1).astype(int)
    timing = main_events.groupby(['split','policy','event_week']).agg(
        positives=('y','size'),anticipated=('alert_day','count'),extra_tp=('extra_alert','sum'),
        median_lead_days_given_tp=('lead_days','median')).reset_index()
    timing.to_csv(out/'breakthrough_week.csv',index=False)
    # Model/rank/stale compared on the *same* operational subset. Risk-only ranking
    # above includes difficult-to-interpret rows that had already received an alert.
    residual_stats = []
    primary = events.loc[events.extra_rate.eq(.03)&~events.matched&events.policy.eq('updated')]
    joined = scores.merge(primary[['track_id','alert_day']],on='track_id',validate='m:1')
    remaining = joined.loc[joined.alert_day.isna()|joined.alert_day.ge(joined.landmark)]
    residual_stats.extend(score_quality(remaining,['updated','rank','stale']))
    pd.DataFrame(residual_stats).to_csv(out/'ranking_among_unalerted.csv',index=False)
    checks = dict(input_sha256=ARCHIVE_HASH, tracks=len(tracks), landmark_rows=len(frame),
                  model_features=FEATURES, model_intercept=float(model[-1].intercept_[0]),
                  landmark_fit_rows=len(b), forward_folds=[2019,2020,2021,2022],
                  verified=['full calendar and 28 rows per track', 'independently reconstructed first hits',
                            'D7 archived LR scores within 1e-12 and exact C/D/E confusion',
                            'no repeated ID within a policy', 'every true alert strictly precedes event',
                            'no track straddles forward fit and validation',
                            'exact workload on C and for matched controls'],
                  python=platform.python_version(),
                  software={s:version(s) for s in ['pandas','numpy','scipy','scikit-learn','joblib','threadpoolctl']})
    write_json(out/'run_checks.json',checks)


if __name__ == '__main__':
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path)
    cli.add_argument('--output',type=Path,default=HOME_DIR/'results')
    args = cli.parse_args()
    source = args.source or next(HOME_DIR.parents[1].glob('Spotify_Stage2_*.zip'))
    with threadpool_limits(limits=3):
        main(source,args.output)
