"""Independent check from the original chart. No training or monitor.py imports."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def slope(t, v):
    keep = np.isfinite(v)
    if keep.sum() < 2:
        return np.nan
    x = t[keep] - t[keep].mean()
    return np.dot(x, v[keep]-v[keep].mean()) / np.dot(x,x)


def verify(source, out):
    features = read(out/'landmark_features.csv.gz')
    scores = read(out/'landmark_scores.csv.gz')
    policies = read(out/'track_policies.csv.gz')
    checks = json.loads((out/'run_checks.json').read_text(encoding='utf-8'))
    frozen = json.loads((out/'frozen_policies.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == checks['input_sha256']
    with ZipFile(source) as archive:
        idx = read(archive.open('inputs/sample_index.csv'))
        catalog = read(archive.open('inputs/track_catalog.csv'))
        original = json.loads(archive.read('results/model_config.json'))['models']['LR_06']
        ref = read(archive.open('results/predictions_DE.csv')).set_index('track_id')
        x = read(archive.open('inputs/features_25.csv')).set_index('track_id')
        lr = joblib.load(io.BytesIO(archive.read('results/models/LR_06.joblib')))
        replay = lr.predict_proba(x.loc[ref.index, original['features']])[:, 1]
        lr_error = float(np.max(np.abs(replay - ref.score.to_numpy())))
        np.testing.assert_allclose(replay, ref.score, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(replay >= original['threshold'], ref.y_pred)
        with ZipFile(io.BytesIO(archive.read('inputs/Spotify_expanded_v173.zip'))) as raw:
            daily = read(raw.open('global_daily.csv'))
    rawrank = daily.set_index(['track_id','date'])['rank']
    rawstream = daily.set_index(['track_id','date']).streams
    daily50 = daily.loc[daily['rank'].eq(50)].set_index('date').streams
    ref_index = idx.loc[idx.split.isin(list('BCDE'))].reset_index(drop=True)
    d1 = pd.to_datetime(ref_index.first_date).values
    dates = (d1[:,None]+np.arange(28).astype('timedelta64[D]')).astype('datetime64[D]').astype(str)
    keys = pd.MultiIndex.from_arrays([np.repeat(ref_index.track_id,28),dates.ravel()])
    ranks = rawrank.reindex(keys).to_numpy().reshape(-1,28)
    q = np.log(rawstream.reindex(keys).to_numpy().reshape(-1,28)
               / daily50.reindex(dates.ravel()).to_numpy().reshape(-1,28))
    hits = ranks <= 50
    first_hit = np.where(np.any(hits,axis=1), hits.argmax(axis=1)+1,np.nan)
    hit_map = pd.Series(first_hit,index=ref_index.track_id)
    assert not hits[:,:7].any()
    checked = 0
    for day in (7,14,21):
        eligible = np.isnan(first_hit) | (first_hit > day)
        ids = ref_index.track_id[eligible]
        stored = features.loc[features.landmark.eq(day)].set_index('track_id')
        assert len(stored) == len(ids) and set(stored.index) == set(ids)
        t = np.arange(1,day+1)
        derived = []
        for r, v in zip(ranks[eligible,:day],q[eligible,:day]):
            lastweek = r[-7:]
            observed = np.flatnonzero(np.isfinite(r))
            assert len(observed)
            derived.append([int(day==14),int(day==21),r[-1],v[-1],
                            np.nanmin(lastweek) if np.isfinite(lastweek).any() else np.nan,
                            np.isfinite(lastweek).sum(),np.isfinite(r[-3:]).sum(),
                            slope(t[-7:],lastweek),slope(t[-7:],v[-7:]),
                            slope(t[-3:],r[-3:]),slope(t[-3:],v[-3:]),
                            np.nanmin(r),day-1-observed[-1]])
        np.testing.assert_allclose(stored.loc[ids,checks['model_features']].values,derived,
                                   rtol=1e-8,atol=1e-12)
        checked += len(ids)
    model = joblib.load(out/'landmark_model.joblib')
    independent = scores.merge(features,on=['track_id','landmark'],validate='1:1')
    probs = model.predict_proba(independent[checks['model_features']])[:,1]
    np.testing.assert_allclose(probs,independent.updated,rtol=0,atol=1e-12)
    operations_count = 0
    for (split,rate,policy,matched),df in policies.groupby(['split','extra_rate','policy','matched']):
        assert df.track_id.is_unique
        indexed = df.set_index('track_id')
        assert set(indexed.index) == set(ref_index.loc[ref_index.split.eq(split),'track_id'])
        np.testing.assert_equal(indexed.first_top50_day.values,hit_map.loc[indexed.index].values)
        expected = pd.Series(np.nan,index=indexed.index)
        expected.loc[indexed.base_alert] = 7.
        relative = scores.loc[scores.split.eq(split)]
        cuts = frozen['rules'][f'{rate}/{policy}']
        updates = policies.loc[policies.split.eq(split)&policies.extra_rate.eq(rate)
                               &~policies.matched&policies.policy.eq('updated')
                               &policies.extra_alert]
        for d,cut in cuts.items():
            day = int(d)
            candidates = relative.loc[relative.landmark.eq(day)].set_index('track_id')
            candidates = candidates.loc[candidates.index.intersection(expected[expected.isna()].index)].copy()
            assert hit_map[candidates.index].fillna(29).gt(day).all()
            candidates['tiebreak'] = [hashlib.sha256(i.encode()).hexdigest() for i in candidates.index]
            ordered = candidates.sort_values([cut['score'],'tiebreak'],ascending=[False,True])
            if matched:
                n = len(updates) if policy == 'upfront' else updates.alert_day.eq(day).sum()
                chosen = ordered.iloc[:n].index
            else:
                chosen = [r.Index for r in ordered.itertuples()
                          if (-getattr(r,cut['score']),r.tiebreak)<=(-cut['cutoff'],cut['tie_max'])]
            expected.loc[chosen] = day
        np.testing.assert_equal(indexed.alert_day.values,expected.values)
        operations_count += len(df)
    # Exact event dates and alert dates; keep catalog metadata exclusively for illustrations.
    example = policies.loc[policies.extra_rate.eq(.03)&~policies.matched
                           &policies.policy.eq('updated')&policies.extra_alert].copy()
    example['alert_date'] = (pd.to_datetime(example.first_date)
                             + pd.to_timedelta(example.alert_day-1,unit='D')).dt.strftime('%Y-%m-%d')
    example['hit_date'] = (pd.to_datetime(example.first_date)
                           + pd.to_timedelta(example.first_top50_day-1,unit='D')).dt.strftime('%Y-%m-%d')
    examples = example.merge(catalog,on='track_id',validate='1:1')
    examples = examples.merge(scores[['track_id','landmark','rank','updated','stale']],
                              left_on=['track_id','alert_day'],right_on=['track_id','landmark'],
                              validate='1:1')
    examples = examples.rename(columns={'rank':'rank_ordering_score'})
    examples['observed_chart_rank'] = (201-examples.rank_ordering_score).where(
        examples.rank_ordering_score.ne(0))
    examples.to_csv(out/'primary_extra_alerts.csv',index=False)
    # The example was documented as a missed D7 alert in the original Stage 2 report.
    case = ref_index.index[ref_index.track_id.eq('2FAZskT9yRjp2Oow9szJD8')][0]
    case_days = pd.DataFrame(dict(track_id=ref_index.track_id[case],day=np.arange(1,29),
                                  date=dates[case],observed_rank=ranks[case],
                                  observed_log_q=q[case]))
    lookup = scores.loc[scores.track_id.eq(ref_index.track_id[case]),
                        ['landmark','updated','stale','base_alert']].rename(columns={'landmark':'day'})
    case_days = case_days.merge(lookup,on='day',how='left',validate='1:1')
    case_days.to_csv(out/'case_the_days_remix.csv',index=False)
    result = dict(raw_source='nested global_daily.csv',independent_worker='verify.py',
                  archived_lr_DE_tracks=len(ref), archived_lr_max_score_error=lr_error,
                  archived_lr_changed_alerts=0,
                  feature_rows_reconstructed=checked,columns_per_feature_row=len(checks['model_features']),
                  saved_scores_reproduced=len(independent),track_policy_rows_replayed=operations_count,
                  earliest_true_lead=int(policies.lead_days.min()),status='passed')
    (out/'independent_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    if (Path(__file__).resolve().parents[1] / "release/frozen_files.json").is_file():
        raise SystemExit("Published snapshot. Use reproduce.py check, replay, or retrain.")
    home_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,default=home_dir/'results')
    args = parser.parse_args()
    source = args.source or next(home_dir.parents[1].glob('Spotify_Stage2_*.zip'))
    with threadpool_limits(3):
        verify(source,args.output)
