"""Fixed-7-day Part 3 profiles on B/C real chart records only.

This fitting step uses only B/C development breakthroughs. All handed-off D/E
predictions are retained by run_alignment.py for subsequent historical evaluation.
"""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from itertools import groupby
import json
import math
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_samples, adjusted_rand_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'results/clustering'
OUT.mkdir(parents=True, exist_ok=True)
ROOT = HERE.parent
BASE = ROOT / 'data'
STAGE = BASE / 'stage1'
KEY = 'track_id'
COLS = ['break_time_normalized', 'post_continuous_share', 'break_depth', 'post_offchart_share']


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return clean(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    return obj


def dump(name, obj):
    (OUT / name).write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                            encoding='utf-8', newline='\n')


def save(name, frame):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')


def longest(flags):
    return max((len(list(g)) for v, g in groupby(flags) if v), default=0)


def fit(x, k, scale=True, seed=42):
    scaler = StandardScaler().fit(x) if scale else None
    xx = scaler.transform(x) if scale else np.asarray(x)
    model = KMeans(n_clusters=k, init='k-means++', n_init=30, random_state=seed).fit(xx)
    return scaler, model, xx


def profile(frame, group_col='cluster'):
    rows = []
    for cluster, g in frame.groupby(group_col):
        row = {group_col: cluster, 'n': len(g), 'share': len(g) / len(frame)}
        for col in ['T', 'L', 'P', 'U', *COLS, 'top50_days_7', 'top50_entries_7']:
            for q, tag in [(.25, 'q25'), (.5, 'median'), (.75, 'q75')]:
                row[f'{col}_{tag}'] = g[col].quantile(q)
            row[f'{col}_mean'] = g[col].mean()
        row['possible_alternative_ID_share'] = g.possible_alternative_ID.mean()
        row['Dec20_26_break_share'] = g.break_Dec20_26.mean()
        row['any_offchart_share'] = g.U.gt(0).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    protocol = {
        'version': '2026-11-26-fixed7-BC-only',
        'status': 'exploratory_revision_based_on_prior_results',
        'input_source': 'Stage1 pinned global v173 raw daily chart',
        'cohort': 'Only B/C eligible IDs; true y=1 for clustering',
        'evaluation_policy': 'All 1650 official D/E predictions retained downstream; development fitting uses B/C only',
        'prediction_files_read': [],
        'forecast_label_unchanged': 'At least one rank<=50 in D8-D28; none in D1-D7',
        'profile_window': 'First Top50 breakthrough T through T+6 inclusive, confirmed complete daily charts',
        'cluster_features': COLS,
        'fit': 'StandardScaler then KMeans; n_init=30; random_state=42',
        'K_candidates': [2, 3, 4, 5],
        'minimum_size': 'max(10,ceil(.05*N))',
        'stability': '50 independent 80% subsets without replacement; refit scaler and centers; ARI over original B/C positive cohort',
        'stability_gate_median_ARI': .7,
        'selection': 'Smallest eligible K within .02 silhouette of best eligible K',
        'identity_policy': 'Retain track IDs; exact same title+artist during offchart dates is a possible-alternative flag, not a canonical merge',
        'fixed7_formula': {'T': '(T-8)/20', 'continuity': 'longest Top50 run / 7', 'depth': '(50-minimum rank)/49', 'offchart': 'days absent from confirmed complete Top200 / 7'},
        'new_results_status': 'Full frozen Part2 prediction linkage is implemented in run_alignment.py',
    }
    dump('protocol.json', protocol)
    idx = pd.read_csv(STAGE / 'sample_index.csv', parse_dates=['first_date', 'prediction_date', 'label_end'])
    idx = idx[idx.split.isin(['B', 'C'])].copy()
    labels = pd.read_csv(STAGE / 'labels_21d.csv')
    cohort = idx.merge(labels, on=KEY, validate='one_to_one')
    positives = cohort[cohort.y.eq(1)].sort_values(KEY)
    archive = BASE / 'source/Spotify_expanded_v173.zip'
    assert sha256(archive.read_bytes()).hexdigest() == '9f4da1e63c5d572a63742412a74dd95290b65ecd4601c1f88fe7e659aff43834'
    with ZipFile(archive) as z:
        assert z.testzip() is None
        raw = pd.read_csv(z.open('global_daily.csv'), parse_dates=['date'])
        tracks = pd.read_csv(z.open('tracks.csv'), keep_default_na=False)
    full_dates = set(raw.groupby('date')['rank'].agg(lambda a: set(a) == set(range(1, 201))).loc[lambda a: a].index)
    raw_rank = raw.set_index([KEY, 'date'])['rank']
    # Conservatively match exact normalized title and artist; no fuzzy identity inference.
    tracks['identity_key'] = tracks.track_name.str.strip().str.casefold() + '\t' + tracks.artist.str.strip().str.casefold()
    tracks.loc[tracks.track_name.eq('') | tracks.artist.eq(''), 'identity_key'] = None
    idkey = tracks.set_index(KEY).identity_key
    repeated = tracks.groupby('identity_key').size().loc[lambda s: s.gt(1)].index
    alternate = raw.assign(identity_key=raw[KEY].map(idkey))
    alternate = alternate[alternate.identity_key.isin(repeated)].groupby(['identity_key', 'date'])
    rows, timeline, missing, alternate_events = [], [], [], []
    for row in positives.itertuples(index=False):
        t = int(row.first_top50_day)
        break_date = row.first_date + pd.Timedelta(days=t - 1)
        dates = pd.date_range(break_date, periods=7)
        if not all(day in full_dates for day in dates):
            missing.append({KEY: row.track_id, 'reason': 'incomplete_fixed7_calendar'})
            continue
        ranks = raw_rank.reindex(pd.MultiIndex.from_product([[row.track_id], dates])).to_numpy(dtype=float)
        assert 1 <= ranks[0] <= 50
        top = np.isfinite(ranks) & (ranks <= 50)
        L, U, P = longest(top), int(np.isnan(ranks).sum()), int(np.nanmin(ranks))
        identity = idkey[row.track_id]
        matched_days = 0
        matched_top50_days = 0
        for offset, (day, rank) in enumerate(zip(dates, ranks)):
            state = 0 if not np.isfinite(rank) else 3 if rank <= 50 else 2 if rank <= 100 else 1
            timeline.append({KEY: row.track_id, 'relative_to_break': offset, 'date': day, 'rank': rank, 'state': state})
            if np.isfinite(rank) or identity not in repeated or (identity, day) not in alternate.groups:
                continue
            alt = alternate.get_group((identity, day))
            alt = alt[alt[KEY].ne(row.track_id)]
            matched_days += int(len(alt) > 0)
            matched_top50_days += int(alt['rank'].le(50).any())
            for other in alt.itertuples(index=False):
                alternate_events.append({KEY: row.track_id, 'date': day, 'alternative_id': other.track_id, 'alternative_rank': other.rank})
        # Cross-check the original D8-D28 label against raw records, not a filled panel.
        all_dates = pd.date_range(row.first_date + pd.Timedelta(days=7), row.label_end)
        raw_future = raw_rank.reindex(pd.MultiIndex.from_product([[row.track_id], all_dates])).to_numpy(dtype=float)
        hits = np.flatnonzero(np.isfinite(raw_future) & (raw_future <= 50))
        assert len(hits) > 0 and int(hits[0] + 8) == t
        rows.append({KEY: row.track_id, 'T': t, 'break_date': break_date, 'fixed7_end': dates[-1], 'H': 7, 'L': L, 'P': P, 'U': U,
                     'break_time_normalized': (t - 8) / 20, 'post_continuous_share': L / 7, 'break_depth': (50 - P) / 49,
                     'post_offchart_share': U / 7, 'top50_days_7': int(top.sum()),
                     'top50_entries_7': int(top[0]) + int((~top[:-1] & top[1:]).sum()),
                     'possible_alternative_ID': matched_days > 0, 'offchart_days_other_ID': matched_days,
                     'offchart_days_other_ID_top50': matched_top50_days,
                     'break_Dec20_26': break_date.month == 12 and 20 <= break_date.day <= 26})
    data = positives.merge(pd.DataFrame(rows), on=KEY, validate='one_to_one').merge(tracks.drop(columns='identity_key'), on=KEY, validate='one_to_one')
    assert len(cohort) == 6647 and len(positives) == 337 and len(data) == 337
    assert data.fixed7_end.lt('2024-01-01').all()
    assert (data.post_continuous_share + data.post_offchart_share).le(1 + 1e-12).all()
    assert data.L.between(1, 7).all() and data.U.between(0, 6).all()
    save('four_metrics_BC.csv', data)
    save('fixed7_daily_BC.csv', pd.DataFrame(timeline))
    save('fixed7_missing.csv', pd.DataFrame(missing, columns=[KEY, 'reason']))
    save('possible_alternative_ID_observations.csv', pd.DataFrame(alternate_events, columns=[KEY, 'date', 'alternative_id', 'alternative_rank']))
    for method in ['pearson', 'spearman']:
        data[COLS].corr(method=method).to_csv(OUT / f'correlation_{method}.csv', encoding='utf-8-sig')
    x = data[COLS].to_numpy()
    minimum_n = max(10, math.ceil(.05 * len(data)))
    cand, stability, fits = [], [], {}
    for k in [2, 3, 4, 5]:
        sc, model, xx = fit(x, k)
        sil = silhouette_samples(xx, model.labels_)
        aris = []
        rng = np.random.default_rng(20261125)
        for rep in range(50):
            chosen = rng.choice(len(x), int(np.floor(.8 * len(x))), replace=False)
            ssc, smodel, _ = fit(x[chosen], k, seed=42 + rep)
            ari = adjusted_rand_score(model.labels_, smodel.predict(ssc.transform(x)))
            aris.append(ari)
            stability.append({'K': k, 'repetition': rep + 1, 'ARI': ari})
        sizes = np.bincount(model.labels_, minlength=k)
        cand.append({'K': k, 'silhouette': sil.mean(), 'negative_silhouette_share': (sil < 0).mean(),
                     'cluster_sizes': '|'.join(map(str, sorted(sizes))), 'min_n': sizes.min(),
                     'ARI_median': np.median(aris), 'ARI_q25': np.quantile(aris, .25), 'ARI_q75': np.quantile(aris, .75),
                     'eligible': bool(sizes.min() >= minimum_n and np.median(aris) >= .7)})
        fits[k] = sc, model, xx, sil
    candidates = pd.DataFrame(cand)
    save('K_comparison.csv', candidates)
    save('resample_stability.csv', pd.DataFrame(stability))
    eligible = candidates[candidates.eligible]
    if eligible.empty:
        dump('analysis_summary.json', {'K': None, 'reason': 'No candidate met prespecified criteria', 'n': len(data), 'prediction_outputs_used_for_fit': False})
        print(candidates.round(4).to_string(index=False))
        return
    k = int(eligible.loc[eligible.silhouette.ge(eligible.silhouette.max() - .02), 'K'].min())
    sc, model, xx, sil = fits[k]
    order = data.assign(old_cluster=model.labels_).groupby('old_cluster')[['post_continuous_share', 'break_depth', 'break_time_normalized']].mean().sort_values(['post_continuous_share', 'break_depth', 'break_time_normalized']).index.tolist()
    mapping = {int(old): i + 1 for i, old in enumerate(order)}
    data['cluster'] = [mapping[int(v)] for v in model.labels_]
    data['silhouette'] = sil
    distances = model.transform(xx)
    data['distance_to_center'] = distances.min(axis=1)
    ds = np.sort(distances, axis=1)
    data['distance_margin'] = ds[:, 1] - ds[:, 0]
    save('assignments_BC.csv', data)
    save('profiles_BC.csv', profile(data))
    save('profiles_by_B_or_C.csv', pd.concat([profile(g).assign(split=split) for split, g in data.groupby('split')], ignore_index=True))
    dump('frozen_model.json', {'K': k, 'feature_order': COLS, 'mean': sc.mean_, 'scale': sc.scale_, 'centers_standardized': model.cluster_centers_, 'centers_raw': sc.inverse_transform(model.cluster_centers_), 'canonical_ID_mapping': mapping, 'fit_population': 'B+C real positive IDs only', 'prediction_results_used': False})
    sensitivity = []
    _, natural, _ = fit(x, k, scale=False)
    ward = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(xx)
    sensitivity.append({'check': 'natural_0_1_scale', 'n': len(data), 'ARI': adjusted_rand_score(model.labels_, natural.labels_), 'min_group_n': np.bincount(natural.labels_).min()})
    sensitivity.append({'check': 'Ward', 'n': len(data), 'ARI': adjusted_rand_score(model.labels_, ward), 'min_group_n': np.bincount(ward).min()})
    for name, mask in [('exclude_possible_alternative_ID', ~data.possible_alternative_ID), ('exclude_Dec20_26', ~data.break_Dec20_26), ('exclude_either', ~(data.possible_alternative_ID | data.break_Dec20_26))]:
        _, mm, _ = fit(x[mask], k)
        min_group = np.bincount(mm.labels_).min()
        sensitivity.append({'check': name, 'n': int(mask.sum()), 'ARI': adjusted_rand_score(model.labels_[mask], mm.labels_), 'min_group_n': min_group, 'minimum_size_rule_met': bool(min_group >= max(10, math.ceil(.05 * mask.sum())))})
    save('sensitivity.csv', pd.DataFrame(sensitivity))
    # Fixed descriptive first-week features, without classifier outputs or tests.
    features = pd.read_csv(STAGE / 'features_25.csv')
    early = cohort.merge(features, on=KEY, validate='one_to_one').merge(data[[KEY, 'cluster']], on=KEY, how='left', validate='one_to_one')
    early['profile'] = early.cluster.map(lambda v: f'cluster_{int(v)}' if pd.notna(v) else 'no_breakthrough')
    erows = []
    for name, g in early.groupby('profile'):
        row = {'profile': name, 'n': len(g), 'day7_offchart_share': g.day7_offchart.mean()}
        for col in ['day7_rank', 'q_day7', 'rank_speed', 'rank_recent_speed', 'onchart_days']:
            row[col + '_valid_n'] = g[col].notna().sum()
            for q, tag in [(.25, 'q25'), (.5, 'median'), (.75, 'q75')]:
                row[col + '_' + tag] = g[col].quantile(q)
        erows.append(row)
    save('early_feature_profiles.csv', pd.DataFrame(erows))
    tdf = pd.DataFrame(timeline).merge(data[[KEY, 'cluster']], on=KEY, validate='many_to_one')
    state = tdf.groupby(['cluster', 'relative_to_break', 'state']).size().rename('n').reset_index()
    state['share'] = state.n / state.groupby(['cluster', 'relative_to_break']).n.transform('sum')
    save('daily_state_shares.csv', state)
    examples = []
    for cluster, g in data.groupby('cluster'):
        for role, group in [('nearest', g.nsmallest(2, 'distance_to_center')), ('farthest', g.nlargest(1, 'distance_to_center')), ('boundary', g.nsmallest(1, 'distance_margin'))]:
            for _, row in group.iterrows():
                rank = tdf[tdf[KEY].eq(row[KEY])].sort_values('relative_to_break')['rank']
                examples.append({**row.to_dict(), 'role': role, 'ranks_T_to_T6': '|'.join('off' if pd.isna(v) else str(int(v)) for v in rank)})
    save('actual_examples.csv', pd.DataFrame(examples))
    summary = {'cohort_BC': len(cohort), 'true_breakthroughs_BC': len(data), 'K': k, 'min_group_rule': minimum_n,
               'fixed7_missing_n': len(missing), 'latest_profile_end': data.fixed7_end.max(),
               'possible_alternative_ID_n': int(data.possible_alternative_ID.sum()),
               'Dec20_26_break_n': int(data.break_Dec20_26.sum()), 'prediction_outputs_used_for_fit': False,
               'classifier_link': 'Full original handoff linked in the next step; classifier remains unchanged.',
               'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}
    dump('analysis_summary.json', summary)
    print('K comparison:\n' + candidates.round(4).to_string(index=False))
    cols = ['cluster', 'n', 'share', 'T_median', 'L_median', 'P_median', 'U_median', 'post_continuous_share_median', 'post_offchart_share_median', 'possible_alternative_ID_share', 'Dec20_26_break_share']
    print('\nProfiles:\n' + profile(data)[cols].round(4).to_string(index=False))
    print('\nSensitivity:\n' + pd.DataFrame(sensitivity).round(4).to_string(index=False))
    print('\nSummary:\n' + json.dumps(clean(summary), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
