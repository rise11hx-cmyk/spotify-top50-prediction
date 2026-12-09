"""Rebuild the Stage 1 handoff from the untouched, pinned chart archive."""
import argparse
from collections import Counter
from itertools import groupby
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from common import DATA, STAGE, dump, sha256

SOURCE = DATA / 'source' / 'Spotify_expanded_v173.zip'
SOURCE_SHA = '9f4da1e63c5d572a63742412a74dd95290b65ecd4601c1f88fe7e659aff43834'
CUTS = pd.to_datetime(['2023-01-01', '2024-01-01', '2025-01-01'])
FOLDS = [('2019-01-01', '2020-01-01'), ('2020-01-01', '2021-01-01'),
         ('2021-01-01', '2022-01-01'), ('2022-01-01', '2023-01-01')]
DAYS = np.arange(1, 8)
KEY = 'track_id'

GROUPS = {
    'position': ['day7_rank', 'first_rank', 'best_rank', 'day7_log_streams', 'mean_log_streams'],
    'momentum': ['rank_gain', 'rank_speed', 'rank_recent_speed', 'rank_acceleration', 'stream_speed',
                 'stream_recent_speed', 'stream_recent_growth'],
    'threshold': ['q_day7', 'q_speed', 'q_recent_speed'],
    'stability': ['day7_offchart', 'improving_pair_ratio', 'onchart_days', 'longest_streak', 'exit_count',
                  'rank_std', 'log_stream_std', 'early_valid_n', 'recent_valid_n', 'comparable_pairs'],
}
FEATURES = [name for group in GROUPS.values() for name in group]
POSITION_BASELINE = ['day7_rank', 'day7_offchart']
GAP = ['gap_d7', 'gap_days_to_close', 'gap_recent_acceleration', 'gap_threshold_speed']

DICTIONARY = {
    'day7_rank': 'Actual day-7 chart rank. Blank when off-chart.',
    'first_rank': 'Rank on the first observed chart day.',
    'best_rank': 'Minimum observed rank on days 1–7.',
    'day7_log_streams': 'log(1 + observed streams) on day 7.',
    'mean_log_streams': 'Mean log(1 + observed streams) across on-chart days 1–7.',
    'rank_gain': 'Day-1 rank minus day-7 rank. Positive means improvement.',
    'rank_speed': 'Negative OLS slope of observed ranks on day number, days 1–7.',
    'rank_recent_speed': 'Negative OLS slope of observed ranks, days 5–7.',
    'rank_acceleration': 'Recent rank improvement slope minus the days 1–3 improvement slope.',
    'stream_speed': 'OLS slope of log(1 + streams), days 1–7.',
    'stream_recent_speed': 'OLS slope of log(1 + streams), days 5–7.',
    'stream_recent_growth': 'Day-7 observed streams divided by day-5 observed streams minus 1.',
    'q_day7': 'Day-7 observed streams divided by that date’s rank-50 streams.',
    'q_speed': 'OLS slope of q, days 1–7.',
    'q_recent_speed': 'OLS slope of q, days 5–7.',
    'day7_offchart': '1 if absent from a complete day-7 Top200 table, 0 otherwise.',
    'improving_pair_ratio': 'Share of comparable adjacent calendar-day pairs with a rank improvement.',
    'onchart_days': 'Number of on-chart observations in days 1–7.',
    'longest_streak': 'Longest uninterrupted run of on-chart days in days 1–7.',
    'exit_count': 'Number of adjacent on-chart to off-chart transitions in days 1–7.',
    'rank_std': 'Sample standard deviation of observed first-week ranks (ddof=1).',
    'log_stream_std': 'Sample standard deviation of observed log(1 + streams) (ddof=1).',
    'early_valid_n': 'On-chart observations on days 1–3.',
    'recent_valid_n': 'On-chart observations on days 5–7.',
    'comparable_pairs': 'Number of adjacent calendar-day pairs where both ranks are observed.',
    'gap_d7': 'Negative log(q) on day 7. A positive value is a deficit relative to rank 50.',
    'gap_days_to_close': 'When slope(log(q)) > 0 and day-7 q is observed, min(60, deficit/max(slope, 0.0001)).',
    'gap_recent_acceleration': 'Slope of log(q) in days 5–7 minus the slope in days 1–3.',
    'gap_threshold_speed': 'OLS slope of log(rank-50 streams), days 5–7, over the full daily chart.',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def longest(flags):
    return max((sum(1 for _ in block) for value, block in groupby(flags) if value), default=0)


def slope(values, days=DAYS):
    good = np.isfinite(values)
    if good.sum() < 2:
        return np.nan
    x, y = days[good], values[good]
    return float((x - x.mean()) @ (y - y.mean()) / ((x - x.mean()) ** 2).sum())


def sd(values):
    values = values[np.isfinite(values)]
    return float(values.std(ddof=1)) if len(values) > 1 else np.nan


def read_source(archive):
    require(sha256(archive) == SOURCE_SHA, 'Source archive SHA-256 differs from pinned v173 snapshot.')
    with ZipFile(archive) as z:
        require(z.testzip() is None, 'Source ZIP CRC failed.')
        meta = json.loads(z.read('metadata.json'))
        from hashlib import sha256 as hash_bytes
        for name, spec in meta['files'].items():
            data = z.read(name)
            require(len(data) == spec['bytes'] and hash_bytes(data).hexdigest() == spec['sha256'],
                    f'Embedded source member differs from manifest: {name}')
        day = pd.read_csv(z.open('global_daily.csv'), parse_dates=['date'], dtype={KEY: str})
        songs = pd.read_csv(z.open('tracks.csv'), dtype={KEY: str}, keep_default_na=False)
        reference = pd.read_csv(z.open('top50_song_cohort.csv'), dtype={KEY: str},
                                parse_dates=['first_seen_date', 'prediction_date', 'label_end_date'])
    require(not day.isna().any().any() and day['rank'].between(1, 200).all() and day.streams.gt(0).all(),
            'Null date/rank/ID/streams, nonpositive streams, or rank outside 1–200.')
    require(day[KEY].str.fullmatch('[A-Za-z0-9]{22}').all(), 'Invalid Spotify track ID.')
    require(not day.duplicated(['date', 'rank']).any() and not day.duplicated(['date', KEY]).any(),
            'Conflicting chart keys must be resolved upstream.')
    require(songs[KEY].is_unique and set(day[KEY]) == set(songs[KEY]), 'Track catalog key mismatch.')
    return day, songs, reference, meta


def chart_calendar(daily):
    grouped = {d: set(g['rank']) for d, g in daily.groupby('date')}
    expected = set(range(1, 201))
    rows = []
    for day in pd.date_range(daily.date.min(), daily.date.max()):
        ranks = grouped.get(day, set())
        status = 'complete' if ranks == expected else 'partial' if ranks else 'missing'
        rows.append([day, status, len(ranks), '|'.join(map(str, sorted(expected - ranks)))])
    return pd.DataFrame(rows, columns=['date', 'status', 'rows', 'missing_ranks'])


def cohort(daily, calendar):
    first = daily.groupby(KEY).date.min().rename('first_date').reset_index()
    first['prediction_date'] = first.first_date + pd.Timedelta(days=6)
    first['label_end'] = first.first_date + pd.Timedelta(days=27)
    week_top = daily[daily['rank'].le(50)].merge(first[[KEY, 'prediction_date']], on=KEY)
    week_top_ids = set(week_top.loc[week_top.date.le(week_top.prediction_date), KEY])
    failed_days = calendar.loc[calendar.status.ne('complete'), 'date']
    # Apply sequential reasons in the same order as the supplied cohort's audit.
    first['exclusion_reason'] = np.select(
        [first.first_date.lt(calendar.date.min() + pd.Timedelta(days=90)),
         first.label_end.gt(calendar.date.max()),
         np.logical_or.reduce([first.first_date.le(day) & first.label_end.ge(day) for day in failed_days],
                              axis=0) if len(failed_days) else np.zeros(len(first), dtype=bool),
         first[KEY].isin(week_top_ids)],
        ['washout', 'incomplete_followup', 'incomplete_chart', 'already_top50'], default='eligible')
    samples = first[first.exclusion_reason.eq('eligible')].drop(columns='exclusion_reason').copy()
    b, c, d = CUTS
    samples['split'] = np.select(
        [samples.label_end.lt(b), samples.prediction_date.ge(b) & samples.label_end.lt(c),
         samples.prediction_date.ge(c) & samples.label_end.lt(d), samples.prediction_date.ge(d)],
        ['B', 'C', 'D', 'E'], default='boundary')
    samples = samples.sort_values(['prediction_date', KEY]).reset_index(drop=True)
    return samples, first


def panel(daily, samples):
    simple = samples[[KEY, 'first_date']].merge(pd.DataFrame({'day': np.arange(1, 29)}), how='cross')
    simple['date'] = simple.pop('first_date') + pd.to_timedelta(simple.day - 1, unit='D')
    joined = simple.merge(daily, on=[KEY, 'date'], how='left', validate='one_to_one')
    joined['state'] = np.select(
        [joined['rank'].isna(), joined['rank'].gt(100), joined['rank'].gt(50)],
        [0, 1, 2], default=3)
    joined['rank'] = joined['rank'].astype('Int64')
    joined['streams'] = joined.streams.astype('Int64')
    return joined


def compute_features(week, threshold):
    rank = week['rank'].to_numpy(dtype=float, na_value=np.nan)
    streams = week.streams.to_numpy(dtype=float, na_value=np.nan)
    log = np.log1p(streams)
    bar = week.date.map(threshold).to_numpy(dtype=float)
    q = streams / bar
    logq = np.log(q)
    observed = np.isfinite(rank)
    pairs = observed[:-1] & observed[1:]
    recently = DAYS[4:]
    early = DAYS[:3]
    accel = -slope(rank[4:], recently) + slope(rank[:3], early)
    recent = -slope(rank[4:], recently)
    distance, velocity = -logq[-1], slope(logq)
    eta = min(60., distance / max(velocity, .0001)) if np.isfinite(distance) and velocity > 0 else np.nan
    features = {
        'day7_rank': rank[-1], 'first_rank': rank[0], 'best_rank': np.nanmin(rank),
        'day7_log_streams': log[-1], 'mean_log_streams': np.nanmean(log),
        'rank_gain': rank[0] - rank[-1], 'rank_speed': -slope(rank), 'rank_recent_speed': recent,
        'rank_acceleration': accel, 'stream_speed': slope(log),
        'stream_recent_speed': slope(log[4:], recently),
        'stream_recent_growth': streams[-1] / streams[4] - 1,
        'q_day7': q[-1], 'q_speed': slope(q), 'q_recent_speed': slope(q[4:], recently),
        'day7_offchart': int(not observed[-1]), 'improving_pair_ratio':
            float((pairs & (rank[:-1] > rank[1:])).sum() / pairs.sum()) if pairs.any() else np.nan,
        'onchart_days': int(observed.sum()), 'longest_streak': longest(observed),
        'exit_count': int((observed[:-1] & ~observed[1:]).sum()), 'rank_std': sd(rank),
        'log_stream_std': sd(log), 'early_valid_n': int(observed[:3].sum()),
        'recent_valid_n': int(observed[4:].sum()), 'comparable_pairs': int(pairs.sum()),
    }
    gaps = [distance, eta, slope(logq[4:], recently) - slope(logq[:3], early),
            slope(np.log(bar[4:]), recently)]
    return features, gaps


def make_features(first_week, daily, ids):
    bar = daily.loc[daily['rank'].eq(50)].set_index('date').streams
    feature_rows, gap_rows = [], []
    for ident, week in first_week.groupby(KEY, sort=False):
        require(week.day.tolist() == list(range(1, 8)), 'Week panel must contain days 1–7 only.')
        row, gap = compute_features(week, bar)
        feature_rows.append({KEY: ident, **row})
        gap_rows.append([ident, *gap])
    features = pd.DataFrame(feature_rows)[[KEY, *FEATURES]].set_index(KEY).reindex(ids).reset_index()
    gaps = pd.DataFrame(gap_rows, columns=[KEY, *GAP]).set_index(KEY).reindex(ids).reset_index()
    return features, gaps


def make_labels(future, ids):
    rows = []
    for ident, sequence in future.groupby(KEY, sort=False):
        require(sequence.day.tolist() == list(range(8, 29)), 'Label panel must contain days 8–28 only.')
        top = sequence.state.eq(3).to_numpy()
        hits = sequence.day[top]
        run = longest(top)
        rows.append([ident, int(top.any()), int(run >= 3),
                     int(hits.iloc[0]) if top.any() else pd.NA, int(top.sum()), run])
    columns = [KEY, 'y', 'y3', 'first_top50_day', 'top50_days_future', 'longest_top50_streak']
    frame = pd.DataFrame(rows, columns=columns).set_index(KEY).reindex(ids).reset_index()
    frame['first_top50_day'] = frame.first_top50_day.astype('Int64')
    return frame


def validate(daily, calendar, samples, features, labels, first_week, future, reference, meta):
    assert len(daily) == meta['daily_rows'] and daily[KEY].nunique() == meta['unique_spotify_track_ids']
    assert calendar.status.eq('complete').sum() == meta['complete_chart_dates']
    assert calendar.loc[calendar.status.ne('complete'), 'date'].dt.strftime('%Y-%m-%d').tolist() == meta['missing_or_incomplete_dates']
    assert len(samples) == meta['project_eligible_songs']
    assert features.columns.tolist() == [KEY, *FEATURES] and len(FEATURES) == len(set(FEATURES)) == 25
    for frame in [samples, features, labels]:
        assert frame[KEY].is_unique and frame[KEY].tolist() == samples[KEY].tolist()
    for frame, count, lo, hi in [(first_week, 7, 1, 7), (future, 21, 8, 28)]:
        assert not frame.duplicated([KEY, 'day']).any()
        assert frame.groupby(KEY).size().eq(count).all() and frame.day.between(lo, hi).all()
        assert frame['rank'].isna().eq(frame.streams.isna()).all()
        assert frame['rank'].isna().eq(frame.state.eq(0)).all()
        assert frame.date.isin(calendar.loc[calendar.status.eq('complete'), 'date']).all()
    assert first_week['rank'].dropna().gt(50).all()
    assert features.day7_offchart.eq(features.day7_rank.isna()).all()
    for left, right in zip(['B', 'C', 'D'], ['C', 'D', 'E']):
        a, b = samples[samples.split.eq(left)], samples[samples.split.eq(right)]
        assert a.label_end.max() < b.prediction_date.min()

    # Independent relational recomputation directly from the input chart.
    hits = daily.loc[daily['rank'].le(50), [KEY, 'date']].merge(samples, on=KEY, validate='many_to_one')
    hits = hits[hits.date.gt(hits.prediction_date) & hits.date.le(hits.label_end)].sort_values([KEY, 'date'])
    totals = hits.groupby(KEY).size().reindex(labels[KEY], fill_value=0)
    assert np.array_equal(totals.to_numpy(), labels.top50_days_future)
    assert np.array_equal(totals.gt(0).to_numpy(), labels.y)
    blocks = hits.groupby(KEY).date.diff().dt.days.ne(1).cumsum()
    streak = hits.groupby([KEY, blocks], sort=False).size().groupby(level=0).max().reindex(labels[KEY], fill_value=0)
    assert np.array_equal(streak.to_numpy(), labels.longest_top50_streak)
    assert np.array_equal(streak.ge(3).to_numpy(), labels.y3)
    first_hits = (hits.date - hits.first_date).dt.days.add(1).groupby(hits[KEY]).min().reindex(labels[KEY])
    assert np.allclose(first_hits, labels.first_top50_day.to_numpy(dtype=float, na_value=np.nan), equal_nan=True)

    check = samples.merge(labels, on=KEY)
    assert set(check[KEY]) == set(reference[KEY])
    z = check.merge(reference, on=KEY, suffixes=('', '_ref'), validate='one_to_one')
    for left, right in [('first_date', 'first_seen_date'), ('prediction_date', 'prediction_date_ref'),
                        ('label_end', 'label_end_date'), ('y', 'breakthrough_top50')]:
        assert z[left].eq(z[right]).all(), (left, right)
    assert z.top50_days_future.eq(z.top50_days_future_ref).all()
    assert np.allclose(z.first_top50_day.to_numpy(dtype=float, na_value=np.nan), z.first_breakthrough_day, equal_nan=True)
    assert labels.y.sum() == meta['future_21_day_top50_breakthroughs']

    # Independent first-week aggregates check derived features without training.
    raw_week = daily.merge(samples[[KEY, 'first_date', 'prediction_date']], on=KEY, validate='many_to_one')
    raw_week = raw_week[raw_week.date.ge(raw_week.first_date) & raw_week.date.le(raw_week.prediction_date)]
    agg = raw_week.groupby(KEY).agg(n=('rank', 'size'), best=('rank', 'min'), total=('streams', 'sum'))
    aligned = features.set_index(KEY).join(agg).join(reference.set_index(KEY)[['first_week_observed_streams']])
    assert aligned.onchart_days.eq(aligned.n).all() and aligned.best_rank.eq(aligned.best).all()
    assert aligned.total.eq(aligned.first_week_observed_streams).all()
    assert len(first_week) == 7 * len(samples) and len(future) == 21 * len(samples)
    return {'status': 'PASS', 'source_reference_matched_ids_dates_labels': len(z),
            'independent_raw_positive_labels': int(totals.gt(0).sum()),
            'independent_raw_sustained_labels': int(streak.ge(3).sum()), 'rows_with_verified_week_aggregates': len(aligned),
            'feature_input_days': [1, 7], 'label_input_days': [8, 28], 'feature_columns_excluding_key': len(FEATURES)}


def csv(frame, path):
    kwargs = {'compression': {'method': 'gzip', 'mtime': 0}} if path.suffix == '.gz' else {}
    frame.to_csv(path, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d', **kwargs)


def run(archive=SOURCE, target=STAGE):
    target.mkdir(parents=True, exist_ok=True)
    raw, tracks, reference, meta = read_source(archive)
    calendar = chart_calendar(raw)
    samples, decisions = cohort(raw, calendar)
    daily = panel(raw, samples)
    first_week, future = daily[daily.day.le(7)], daily[daily.day.ge(8)]
    ids = samples[KEY]
    features, gaps = make_features(first_week, raw, ids)
    labels = make_labels(future, ids)
    verification = validate(raw, calendar, samples, features, labels, first_week, future, reference, meta)
    counts = decisions.exclusion_reason.value_counts().to_dict()
    source_reasons = {
        'washout': 'left_boundary_90_day_washout',
        'already_top50': 'already_top50_first_week',
        'incomplete_chart': 'missing_or_incomplete_chart_date',
        'incomplete_followup': 'incomplete_future_window',
    }
    assert {key: counts[key] for key in source_reasons} == {
        key: meta['eligibility_exclusions'][value] for key, value in source_reasons.items()
    }
    verification['source_exclusion_counts_match'] = True
    split_rows = samples.merge(labels[[KEY, 'y', 'y3']], on=KEY).groupby('split').agg(
        n=('y','size'), positives=('y','sum'), sustained=('y3','sum'),
        first_prediction=('prediction_date','min'), last_prediction=('prediction_date','max'),
        last_label=('label_end','max')).reset_index()
    bad = calendar[calendar.status.ne('complete')].copy()
    bad.date = bad.date.dt.strftime('%Y-%m-%d')
    audit = {'source_sha256': SOURCE_SHA, 'source_version': meta['source_version'],
             'raw_rows': len(raw), 'track_ids': raw[KEY].nunique(), 'date_start': str(calendar.date.min().date()),
             'date_end': str(calendar.date.max().date()), 'complete_dates': int(calendar.status.eq('complete').sum()),
             'partial_dates': int(calendar.status.eq('partial').sum()),
             'absent_dates': int(calendar.status.eq('missing').sum()), 'incomplete_details': bad.to_dict('records'),
             'missing_track_names': int(tracks.track_name.eq('').sum()), 'missing_artist_names': int(tracks.artist.eq('').sum()),
             'metadata_timing': 'Source catalog is a snapshot; names/credits are identifiers for interpretation, not main model features.',
             'eligibility_counts': {key: int(value) for key, value in counts.items()},
             'analysis_songs': len(samples), 'positives': int(labels.y.sum()),
             'split_counts': json.loads(split_rows.to_json(orient='records', date_format='iso')),
             'first_week_offchart_rows': int(first_week.state.eq(0).sum()),
             'future_offchart_rows': int(future.state.eq(0).sum()),
             'older_source_comparison': meta['older_source_comparison']}
    items = {
        'features_25.csv': features, 'feature_gap_4.csv': gaps, 'labels_21d.csv': labels, 'sample_index.csv': samples,
        'first_week_daily.csv.gz': first_week, 'future_daily.csv.gz': future, 'calendar_audit.csv': calendar,
        'cohort_decisions.csv': decisions, 'track_catalog.csv': tracks, 'split_counts.csv': split_rows,
        'feature_dictionary.csv': pd.DataFrame([{'group': group, 'feature': name, 'definition': DICTIONARY[name],
            'source_days': '1–7', 'input_role': 'core' if group != 'gap_extension' else 'optional'}
            for group, names in (GROUPS | {'gap_extension': GAP}).items() for name in names]),
        'missingness.csv': pd.DataFrame([{'role': role, 'feature': name, 'present': int(rows[name].notna().sum()), 'n': len(rows)}
            for role, rows in samples.merge(features, on=KEY).groupby('split') for name in FEATURES]),
    }
    for name, frame in items.items():
        csv(frame, target / name)
    dump(target / 'data_quality.json', audit)
    dump(target / 'stage1_verification.json', verification)
    dump(target / 'feature_contract.json', {'schema': 'top50-stage1-v2', 'join_key': KEY, 'ordered_25': FEATURES,
         'groups': GROUPS, 'ranking_baseline_inputs': POSITION_BASELINE, 'optional_gap_4': GAP,
         'dates': {'B_end_exclusive': '2023-01-01', 'C_end_exclusive': '2024-01-01', 'D_end_exclusive': '2025-01-01'},
         'forward_folds': FOLDS, 'features_are_unimputed': True,
         'future_files': ['labels_21d.csv', 'future_daily.csv.gz']})
    print(f'Stage 1: {len(samples):,} tracks, {int(labels.y.sum())} positive, independently verified.', flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=type(SOURCE), default=SOURCE, help='Pinned expansion ZIP.')
    parser.add_argument('--output', type=type(STAGE), default=STAGE, help='Directory for Stage 1 contract and data.')
    args = parser.parse_args()
    run(args.source, args.output)


if __name__ == '__main__':
    main()


