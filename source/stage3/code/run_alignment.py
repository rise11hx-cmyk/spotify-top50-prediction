"""Align Part 3 to the unchanged Part 2 handoff authorized on 2026-11-26.

No model, score, threshold, label, split, or source handoff file is changed.
The B/C fixed-7-day profile centers are frozen before D/E prediction linkage.
"""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from itertools import groupby
import csv
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, brier_score_loss

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE.parent / 'results/linkage'
OUT.mkdir(parents=True, exist_ok=True)
PART2 = ROOT / 'data/part2_original'
BASE = ROOT / 'data'
STAGE = BASE / 'stage1'
BC = ROOT / 'results/clustering'
KEY = 'track_id'
CHECKS = {}
NAMES = {1: '原ID短暂突破后高脱榜', 2: '短暂触及或在门槛附近波动', 3: '突破后固定7天内持续Top50'}


def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)): return [clean(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating, np.bool_)): return clean(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj): return None
    if isinstance(obj, (pd.Timestamp, Path)): return str(obj)
    return obj


def dump(name, obj):
    (OUT / name).write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def save(name, df):
    df.to_csv(OUT / name, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d', float_format='%.17g')


def check(name, condition, detail=True):
    assert bool(condition), name
    CHECKS[name] = detail


def load_prediction(path):
    # Native float parsing preserves the original binary double representation.
    with path.open(encoding='utf-8-sig', newline='') as f:
        frame = pd.DataFrame(list(csv.DictReader(f)))
    for col in ['p_y1', 'score', 'threshold']:
        frame[col] = frame[col].map(float)
    for col in ['y_true', 'y_pred']:
        frame[col] = frame[col].map(int)
    frame['prediction_date'] = pd.to_datetime(frame.prediction_date)
    return frame


def longest(flags):
    return max((len(list(g)) for value, g in groupby(flags) if value), default=0)


def wilson(tp, n):
    if n == 0: return np.nan, np.nan
    z = 1.959963984540054
    p = tp / n
    center = (p + z*z/(2*n)) / (1+z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return max(0., center-half), min(1., center+half)


def describe_groups(frame, groups, features):
    rows = []
    for key, g in frame.groupby(groups, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groups, key)) | {'n': len(g)}
        for col in features:
            row[col + '_valid_n'] = g[col].notna().sum()
            for q, tag in [(.25, 'q25'), (.5, 'median'), (.75, 'q75')]:
                row[col + '_' + tag] = g[col].quantile(q)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    # Snapshot all Part 2 files before doing any computation.
    before = {str(p.relative_to(PART2)): sha256(p.read_bytes()).hexdigest() for p in PART2.rglob('*') if p.is_file()}
    frozen_bytes = (BC / 'frozen_model.json').read_bytes()
    frozen_hash = sha256(frozen_bytes).hexdigest()
    frozen = json.loads(frozen_bytes)
    cols = frozen['feature_order']
    index = pd.read_csv(PART2 / 'sample_index.csv', parse_dates=['first_date', 'prediction_date', 'label_end'])
    labels = pd.read_csv(PART2 / 'labels_21d.csv')
    features = pd.read_csv(STAGE / 'features_25.csv')
    catalog = pd.read_csv(PART2 / 'track_catalog.csv', keep_default_na=False)
    future = pd.read_csv(PART2 / 'future_daily.csv.gz', parse_dates=['date'])
    pred = load_prediction(PART2 / 'predictions_DE.csv')
    config = json.loads((PART2 / 'model_config.json').read_text())
    check('frozen_part2_model', config['selected_model_id'] == 'LR_06' and pred.model_id.eq('LR_06').all())
    check('unique_prediction_keys', not pred.duplicated([KEY, 'prediction_date', 'model_id']).any() and pred[KEY].is_unique)
    check('complete_package_evaluation_IDs', set(pred[KEY]) == set(index.loc[index.split.isin(['D','E']), KEY]))
    check('evaluation_counts', pred.groupby('split').size().to_dict() == {'D': 571, 'E': 1079})
    check('threshold_unchanged', pred.threshold.eq(config['models']['LR_06']['threshold']).all())
    check('probability_and_score', pred.p_y1.between(0, 1).all() and pred.p_y1.eq(pred.score).all())
    check('threshold_decisions_recomputed', np.array_equal(pred.y_pred, pred.p_y1.ge(pred.threshold)))
    expected_outcome = np.select([pred.y_true.eq(1)&pred.y_pred.eq(1), pred.y_true.eq(0)&pred.y_pred.eq(1), pred.y_true.eq(1)&pred.y_pred.eq(0)], ['TP', 'FP', 'FN'], default='TN')
    check('confusion_categories_recomputed', np.array_equal(pred.outcome, expected_outcome))
    separate = pd.concat([load_prediction(PART2/'predictions_D.csv'), load_prediction(PART2/'predictions_E.csv')], ignore_index=True)
    check('separate_and_combined_predictions_equal', pred.sort_values(KEY).reset_index(drop=True).equals(separate.sort_values(KEY).reset_index(drop=True)))
    for name in ['sample_index.csv', 'labels_21d.csv', 'first_week_daily.csv.gz', 'future_daily.csv.gz', 'track_catalog.csv', 'split_counts.csv', 'feature_dictionary.csv']:
        check('same_stage1_snapshot:' + name, (PART2/name).read_bytes() == (STAGE/name).read_bytes())
    joined = pred.merge(index, on=[KEY, 'prediction_date', 'split'], how='left', validate='one_to_one', indicator=True)
    check('all_prediction_dates_and_splits_match', joined['_merge'].eq('both').all())
    joined = joined.drop(columns='_merge').merge(labels, on=KEY, validate='one_to_one')
    check('all_true_labels_match', joined.y_true.eq(joined.y).all(), len(joined))
    check('all_dates_match_research_windows', joined.prediction_date.eq(joined.first_date + pd.Timedelta(days=6)).all() and joined.label_end.eq(joined.first_date + pd.Timedelta(days=27)).all())
    excluded = pd.read_csv(PART2 / 'excluded_samples.csv')
    decisions = pd.read_csv(STAGE / 'cohort_decisions.csv')
    ex_ids = set(decisions.loc[decisions.exclusion_reason.ne('eligible'), KEY]) | set(index.loc[index.split.eq('boundary'), KEY])
    check('exclusion_list_matches_stage1_and_boundary', excluded[KEY].is_unique and set(excluded[KEY]) == ex_ids, len(excluded))
    # Report metric arithmetic only; original probability generation cannot be
    # replayed without the fitted classifier/preprocessor, which are not included.
    reported = pd.read_csv(PART2 / 'metrics_CDE.csv')
    metric_rows = []
    for split, g in pred.groupby('split'):
        cnt = g.outcome.value_counts()
        row = {'split': split, 'model_id': 'LR_06', 'n': len(g), 'positives': int(g.y_true.sum()),
               **{c.lower(): int(cnt.get(c, 0)) for c in ['TP','FP','FN','TN']},
               'precision': precision_score(g.y_true, g.y_pred), 'recall': recall_score(g.y_true,g.y_pred),
               'f1': f1_score(g.y_true,g.y_pred), 'accuracy': g.y_true.eq(g.y_pred).mean(),
               'ap': average_precision_score(g.y_true,g.p_y1), 'brier': brier_score_loss(g.y_true,g.p_y1)}
        reference = reported[reported.model_id.eq('LR_06') & reported.split.eq(split)].iloc[0]
        for col in ['n','positives','tp','fp','fn','tn','precision','recall','f1','accuracy','ap','brier']:
            check(f'metric_recomputed:{split}:{col}', np.isclose(row[col],reference[col],rtol=1e-12,atol=1e-12))
        metric_rows.append(row)
    save('part2_metrics_verified_unchanged.csv', pd.DataFrame(metric_rows))
    # Confirm the recorded C threshold search internally; no re-tuning is done.
    trace = pd.read_csv(PART2 / 'C_threshold_trace.csv')
    tr = trace[trace.model_id.eq('LR_06')].copy()
    recomputed_f1 = 2*tr.tp/(2*tr.tp+tr.fp+tr.fn)
    check('C_trace_F1_arithmetic', np.allclose(tr.f1,recomputed_f1))
    best = tr.loc[tr.f1.eq(tr.f1.max())].threshold.max()
    check('C_recorded_threshold_is_best_recorded_F1', np.isclose(best, pred.threshold.iloc[0], atol=1e-15, rtol=0))
    # Build fixed7 profiles from the same raw source, extending only Part 3.
    archive = BASE / 'source/Spotify_expanded_v173.zip'
    check('same_pinned_raw_source', sha256(archive.read_bytes()).hexdigest() == '9f4da1e63c5d572a63742412a74dd95290b65ecd4601c1f88fe7e659aff43834')
    with ZipFile(archive) as z:
        check('raw_source_CRC', z.testzip() is None)
        raw = pd.read_csv(z.open('global_daily.csv'), parse_dates=['date'])
    complete = set(raw.groupby('date')['rank'].agg(lambda a:set(a)==set(range(1,201))).loc[lambda s:s].index)
    lookup = raw.set_index([KEY,'date'])['rank']
    eligible = index[index.split.isin(['B','C','D','E'])].merge(labels,on=KEY,validate='one_to_one')
    positives = eligible[eligible.y.eq(1)].sort_values(KEY)
    # Exact normalized metadata agreement is an interpretation flag, not an ID merge.
    identity = catalog.track_name.str.strip().str.casefold()+'\t'+catalog.artist.str.strip().str.casefold()
    identity = identity.where(catalog.track_name.ne('')&catalog.artist.ne(''),None)
    idkey = pd.Series(identity.to_numpy(),index=catalog[KEY])
    repeated = set(idkey.value_counts().loc[lambda s:s.gt(1)].index)
    alt = raw.assign(identity_key=raw[KEY].map(idkey))
    alt = alt[alt.identity_key.isin(repeated)].groupby(['identity_key','date'])
    rows, timelines, unavailable, alternate_events = [],[],[],[]
    source_panel = future.set_index([KEY,'date'])['rank']
    for r in positives.itertuples(index=False):
        t = int(r.first_top50_day)
        dates = pd.date_range(r.first_date+pd.Timedelta(days=t-1),periods=7)
        if not all(day in complete for day in dates):
            unavailable.append({KEY:r.track_id,'split':r.split,'reason':'incomplete_fixed7_calendar'})
            continue
        ranks = lookup.reindex(pd.MultiIndex.from_product([[r.track_id],dates])).to_numpy(dtype=float)
        check('first_break_rank_top50:'+r.track_id, np.isfinite(ranks[0]) and ranks[0]<=50)
        top = np.isfinite(ranks)&(ranks<=50)
        L,U,P = longest(top),int(np.isnan(ranks).sum()),int(np.nanmin(ranks))
        n_alt,n_alt50 = 0,0
        for offset,(day,rank) in enumerate(zip(dates,ranks)):
            relative_day = t+offset
            if relative_day<=28:
                supplied = source_panel.loc[(r.track_id,day)]
                check('fixed7_overlap_matches_package:'+r.track_id+':'+str(offset), (pd.isna(supplied) and pd.isna(rank)) or supplied==rank)
            state = 0 if np.isnan(rank) else 3 if rank<=50 else 2 if rank<=100 else 1
            timelines.append({KEY:r.track_id,'split':r.split,'offset_from_break':offset,'relative_day':relative_day,'date':day,'rank':rank,'state':state,'beyond_D28':relative_day>28})
            key = idkey[r.track_id]
            if np.isfinite(rank) or key not in repeated or (key,day) not in alt.groups: continue
            candidates = alt.get_group((key,day))
            candidates = candidates[candidates[KEY].ne(r.track_id)]
            n_alt += int(len(candidates)>0)
            n_alt50 += int(candidates['rank'].le(50).any())
            for other in candidates.itertuples(index=False):
                alternate_events.append({KEY:r.track_id,'date':day,'alternative_id':other.track_id,'alternative_rank':other.rank})
        rows.append({KEY:r.track_id,'T':t,'break_date':dates[0],'fixed7_end':dates[-1],'H':7,'L':L,'P':P,'U':U,
                     'break_time_normalized':(t-8)/20,'post_continuous_share':L/7,'break_depth':(50-P)/49,'post_offchart_share':U/7,
                     'top50_days_7':int(top.sum()),'top50_entries_7':1+int((~top[:-1]&top[1:]).sum()),
                     'possible_alternative_ID':n_alt>0,'offchart_days_other_ID':n_alt,'offchart_days_other_ID_top50':n_alt50,
                     'break_Dec20_26':dates[0].month==12 and 20<=dates[0].day<=26,'needs_post_D28_records':t>=23})
    metrics = pd.DataFrame(rows)
    check('fixed7_complete_formal_population', len(metrics)==440 and len(unavailable)==0)
    check('metric_bounds', metrics.L.between(1,7).all() and metrics.U.between(0,6).all() and metrics.P.between(1,50).all() and (metrics.post_continuous_share+metrics.post_offchart_share).le(1+1e-12).all())
    xx = (metrics[cols].to_numpy()-np.array(frozen['mean']))/np.array(frozen['scale'])
    distances = np.linalg.norm(xx[:,None,:]-np.array(frozen['centers_standardized'])[None,:,:],axis=2)
    mapping = {int(old):canon for old,canon in frozen['canonical_ID_mapping'].items()}
    metrics['cluster'] = [mapping[int(v)] for v in distances.argmin(axis=1)]
    metrics['profile_name'] = metrics.cluster.map(NAMES)
    metrics['distance_to_center'] = distances.min(axis=1)
    sorted_dist = np.sort(distances,axis=1)
    metrics['distance_margin'] = sorted_dist[:,1]-sorted_dist[:,0]
    pos = positives.merge(metrics,on=KEY,validate='one_to_one').merge(catalog,on=KEY,validate='one_to_one')
    original_BC = pd.read_csv(BC/'assignments_BC.csv').set_index(KEY)
    reproduced_BC = pos[pos.split.isin(['B','C'])].set_index(KEY).reindex(original_BC.index)
    check('all_337_frozen_BC_assignments_reproduced', np.array_equal(original_BC.cluster,reproduced_BC.cluster))
    check('all_337_BC_metric_values_reproduced', np.allclose(original_BC[cols],reproduced_BC[cols]))
    check('BC_profile_dates_before_D_predictions', reproduced_BC.fixed7_end.max()<joined.loc[joined.split.eq('D'),'prediction_date'].min())
    bc_p95 = original_BC.distance_to_center.quantile(.95)
    metrics['far_from_center_flag'] = metrics.distance_to_center.gt(bc_p95)
    joined = joined.merge(metrics,on=KEY,how='left',validate='one_to_one').merge(catalog,on=KEY,how='left',validate='one_to_one')
    joined = joined.merge(features,on=KEY,how='left',validate='one_to_one')
    check('all_prediction_rows_preserved',len(joined)==1650)
    check('only_true_breakthroughs_assigned',joined.loc[joined.y_true.eq(1),'cluster'].notna().all() and joined.loc[joined.y_true.eq(0),'cluster'].isna().all())
    check('negative_retrospective_metrics_remain_undefined',joined.loc[joined.y_true.eq(0),cols].isna().all().all())
    joined['far_from_center_flag'] = joined.far_from_center_flag.astype('boolean')
    save('all_1650_predictions_with_part3.csv',joined)
    save('all_440_breakthrough_profiles.csv',pos)
    save('fixed7_daily_records.csv',pd.DataFrame(timelines))
    save('fixed7_unavailable.csv',pd.DataFrame(unavailable,columns=[KEY,'split','reason']))
    save('possible_alternative_ID_observations.csv',pd.DataFrame(alternate_events,columns=[KEY,'date','alternative_id','alternative_rank']))
    recalled = joined[joined.y_true.eq(1)].copy()
    recall_rows = []
    for (split,cluster),g in recalled.groupby(['split','cluster']):
        tp,n = int(g.y_pred.sum()),len(g)
        low,high = wilson(tp,n)
        recall_rows.append({'split':split,'cluster':int(cluster),'profile_name':NAMES[int(cluster)],'n':n,'TP':tp,'FN':n-tp,
                            'recall':tp/n,'recall_Wilson95_low':low,'recall_Wilson95_high':high,'score_median':g.p_y1.median(),
                            'possible_alternative_ID_n':g.possible_alternative_ID.sum(),'late_T23_28_n':g['T'].ge(23).sum(),
                            'far_from_center_n':g.far_from_center_flag.sum()})
    by_type = pd.DataFrame(recall_rows)
    save('recall_by_profile_and_period.csv',by_type)
    for split,g in by_type.groupby('split'):
        main = pred[pred.split.eq(split)]
        check('subgroups_reconcile_TP:'+split,g.TP.sum()==main.outcome.eq('TP').sum())
        check('subgroups_reconcile_FN:'+split,g.FN.sum()==main.outcome.eq('FN').sum())
    profile_features = ['T','L','P','U',*cols,'top50_days_7','top50_entries_7']
    profiles = describe_groups(pos,['split','cluster'],profile_features)
    save('profiles_by_period.csv',profiles)
    early_features = ['p_y1','day7_rank','q_day7','rank_speed','rank_recent_speed','onchart_days','day7_offchart']
    save('TP_FN_early_features_within_profile.csv',describe_groups(recalled,['split','cluster','outcome'],early_features))
    save('all_early_features_by_outcome.csv',describe_groups(joined,['split','outcome'],early_features))
    # False positives have no breakthrough profile; their actual D8-D28 results
    # are described separately without changing their frozen y=0 label.
    best_future = future.groupby(KEY)['rank'].min().rename('best_rank_D8_D28')
    negatives = joined[joined.y_true.eq(0)].copy().join(best_future,on=KEY)
    negatives['future_rank_band'] = pd.cut(negatives.best_rank_D8_D28,[50,60,100,200],labels=['51-60','61-100','101-200']).astype('string').fillna('no_onchart_day')
    save('nonbreakthrough_outcomes.csv',negatives[[KEY,'split','outcome','p_y1','y_pred','best_rank_D8_D28','future_rank_band','track_name','artist']])
    bands = negatives.groupby(['split','outcome','future_rank_band'],observed=True).size().rename('n').reset_index()
    save('FP_TN_future_rank_bands.csv',bands)
    # Inspect actual trajectories for both identified and missed breakthroughs.
    timeline = pd.DataFrame(timelines)
    examples = []
    for (split,cluster,outcome),g in recalled.groupby(['split','cluster','outcome']):
        for _,r in g.nsmallest(1,'distance_to_center').iterrows():
            seq = timeline[timeline[KEY].eq(r[KEY])].sort_values('offset_from_break')['rank']
            examples.append({KEY:r[KEY],'split':split,'cluster':int(cluster),'outcome':outcome,'track_name':r.track_name,'artist':r.artist,
                             'p_y1':r.p_y1,'T':r['T'],'L':r.L,'P':r.P,'U':r.U,'day7_rank':r.day7_rank,'rank_speed':r.rank_speed,
                             'ranks_T_to_T6':'|'.join('off' if pd.isna(v) else str(int(v)) for v in seq)})
    save('representative_TP_FN_examples.csv',pd.DataFrame(examples))
    # Descriptive (not causal) separation of mixture and within-profile changes.
    dd = by_type[by_type.split.eq('D')].set_index('cluster')
    ee = by_type[by_type.split.eq('E')].set_index('cluster')
    wd,we = dd.n/dd.n.sum(),ee.n/ee.n.sum()
    rd,re = dd.recall,ee.recall
    decomp = pd.DataFrame({'cluster':dd.index,'D_share':wd,'E_share':we,'D_recall':rd,'E_recall':re,
                           'within_profile_component':(wd+we)/2*(re-rd),'composition_component':(rd+re)/2*(we-wd)}).reset_index(drop=True)
    save('recall_change_descriptive_decomposition.csv',decomp)
    check('descriptive_decomposition_sums_to_total_change',np.isclose(decomp.within_profile_component.sum()+decomp.composition_component.sum(),recall_score(pred.loc[pred.split.eq('E'),'y_true'],pred.loc[pred.split.eq('E'),'y_pred'])-recall_score(pred.loc[pred.split.eq('D'),'y_true'],pred.loc[pred.split.eq('D'),'y_pred'])))
    after = {str(p.relative_to(PART2)):sha256(p.read_bytes()).hexdigest() for p in PART2.rglob('*') if p.is_file()}
    check('every_Part2_file_unchanged',before==after,len(before))
    check('BC_profile_model_unchanged',sha256((BC/'frozen_model.json').read_bytes()).hexdigest()==frozen_hash)
    dump('validation.json',{'status':'PASS','checks':CHECKS,'part2_source_file_hashes':before,'frozen_BC_model_sha256':frozen_hash,
                             'not_verified':'Probability-generation replay: no fitted classifier or preprocessing state supplied; only score/threshold/label/metric consistency independently verified.'})
    contract = {'authority':'User: 全部以交付包为准; Part2 unchanged',
                'supersedes':'Earlier temporary exclusion of D/E as demo; full package now controls population, y, split, scores and threshold',
                'part2_model':'LR_06','part2_threshold':float(pred.threshold.iloc[0]),'probability_note':'Uncalibrated model output; not a calibrated real-world chance',
                'same_core_definition':'Global daily Top200; track_id; D1 first observed date; D1-D7 no Top50; y=any Top50 in D8-D28',
                'part3_only_change':'Observed breakthrough T..T+6 inclusive; main label/prediction window unchanged',
                'extra_chart_source':'Same pinned v173 raw chart from prior Stage1 handoff; overlapping daily records verified and extension dates complete',
                'profile_fit':'B+C actual breakthroughs (y=1) only; 337 IDs; frozen K=3 and standardization; no D/E score used for fitting or selection',
                'evaluation':'Retain all 1650 handed-off prediction rows; all 103 actual breakthroughs (TP+FN) get observed profiles; 1547 actual non-breakthroughs (FP+TN) retain undefined retrospective metrics',
                'reporting':'Period-specific recall TP/(TP+FN); false positives separately; small groups and identity/calendar effects qualified',
                'classifier_changed':False,'new_model_or_threshold_selected':False,'part2_source_files_changed':False}
    dump('alignment_contract.json',contract)
    dump('summary.json',{'prediction_rows':len(joined),'profile_fit_n':337,'evaluation_breakthroughs':len(recalled),'all_breakthroughs_with_profiles':len(pos),
                         'missing_fixed7_n':len(unavailable),'extended_beyond_D28_eval_n':int(recalled.needs_post_D28_records.sum()),
                         'profile_count':3,'model_id':'LR_06','threshold':float(pred.threshold.iloc[0]),
                         'metric_rows':metric_rows,'profile_recall_rows':recall_rows,
                         'D_to_E_recall_change':float((we*re).sum()-(wd*rd).sum()),
                         'within_profile_change_component':float(decomp.within_profile_component.sum()),'composition_change_component':float(decomp.composition_component.sum())})
    print('All Part 2 source files unchanged. All 1650 records aligned.')
    print(pd.DataFrame(metric_rows)[['split','n','positives','tp','fp','fn','tn','precision','recall','f1']].round(4).to_string(index=False))
    print('\nRecall by frozen profile:\n'+by_type[['split','cluster','n','TP','FN','recall','score_median']].round(4).to_string(index=False))
    print('\nFixed7 extension for evaluation positives:',int(recalled.needs_post_D28_records.sum()),'; missing:',len(unavailable))


if __name__ == '__main__':
    main()
