"""Independent, read-only review of supplied Part 2 and current Part 3 outputs."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import os
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', message="The 'float_precision' argument is deprecated")
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
P2=ROOT/'data/part2_original'
A=ROOT/'results/linkage'
F=ROOT/'results/paths'
BC=ROOT/'results/clustering'
SRC=ROOT/'data/source/Spotify_expanded_v173.zip'
OUT=ROOT/'audit/validation'
OUT.mkdir(parents=True,exist_ok=True)
checks={}
def check(name, value, required=True):
    checks[name]=bool(value)
    if required:
        assert value, name
def read(path, **kw):
    return pd.read_csv(path,float_precision='round_trip',**kw)
def write(name, obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

pred=read(P2/'predictions_DE.csv')
idx=read(P2/'sample_index.csv',parse_dates=['first_date','prediction_date','label_end'])
labels=read(P2/'labels_21d.csv')
linked=read(A/'all_1650_predictions_with_part3.csv')
profiles=read(A/'all_440_breakthrough_profiles.csv')
model=json.loads((BC/'frozen_model.json').read_text())
with ZipFile(SRC) as z:
    raw=read(z.open('global_daily.csv'),parse_dates=['date'])
check('pinned_raw_source',sha256(SRC.read_bytes()).hexdigest()=='9f4da1e63c5d572a63742412a74dd95290b65ecd4601c1f88fe7e659aff43834')
check('raw_date_rank_unique',not raw.duplicated(['date','rank']).any())
check('raw_date_ID_unique',not raw.duplicated(['date','track_id']).any())
calendar=raw.groupby('date')['rank'].agg(lambda a:set(a)==set(range(1,201)))
check('index_ID_unique',idx.track_id.is_unique)
check('label_ID_unique',labels.track_id.is_unique)
check('all_8446_eligible',len(idx)==len(labels)==8446)
observed=raw.groupby('track_id').date.min()
check('D1_is_raw_first_observation',idx.set_index('track_id').first_date.eq(observed.reindex(idx.track_id)).all())
check('prediction_and_label_dates',((idx.prediction_date-idx.first_date).dt.days.eq(6)&(idx.label_end-idx.first_date).dt.days.eq(27)).all())
chart=raw.merge(idx[['track_id','first_date']],on='track_id',validate='many_to_one')
chart['day']=(chart.date-chart.first_date).dt.days+1
check('first_week_never_Top50',not (chart.day.between(1,7)&chart['rank'].le(50)).any())
eligible_dates=idx.loc[idx.index.repeat(28),['track_id','first_date']].reset_index(drop=True)
eligible_dates['date']=eligible_dates.first_date+pd.to_timedelta(np.tile(np.arange(28),len(idx)),unit='D')
check('all_eligible_28day_calendars_complete',eligible_dates.date.map(calendar).eq(True).all())
raw_hits=chart[chart.day.between(8,28)&chart['rank'].le(50)]
raw_T=raw_hits.groupby('track_id').day.min()
check('all_8446_main_labels_match_raw',labels.set_index('track_id').y.eq(labels.track_id.isin(raw_T.index).set_axis(labels.track_id)).all())
formal=idx[idx.split.isin(['B','C','D','E'])]
check('formal_8297_and_440_breakthroughs',len(formal)==8297 and formal.track_id.isin(raw_T.index).sum()==440)
check('profile_IDs_exact_formal_breakthroughs',set(profiles.track_id)==set(formal.loc[formal.track_id.isin(raw_T.index),'track_id']))
check('T_from_raw',profiles.set_index('track_id')['T'].eq(raw_T.reindex(profiles.track_id)).all())

# Rebuild all fixed-seven-day sequences directly from full raw ranks.
grid=profiles.loc[profiles.index.repeat(7),['track_id']].reset_index(drop=True)
grid['offset']=np.tile(np.arange(7),len(profiles))
starts=idx.set_index('track_id').first_date
grid['date']=grid.track_id.map(starts)+pd.to_timedelta(grid.track_id.map(raw_T)-1+grid.offset,unit='D')
check('all_fixed7_calendars_complete',grid.date.map(calendar).eq(True).all())
grid=grid.merge(raw[['track_id','date','rank']],on=['track_id','date'],how='left',validate='one_to_one')
recomputed=[]
for track,g in grid.groupby('track_id',sort=False):
    flags=g.sort_values('offset')['rank'].le(50).to_numpy()
    longest=run=0
    for flag in flags:
        run=run+1 if flag else 0
        longest=max(longest,run)
    recomputed.append({'track_id':track,'T':int(raw_T[track]),'L':longest,'P':int(g['rank'].min()),'U':int(g['rank'].isna().sum())})
recomputed=pd.DataFrame(recomputed).set_index('track_id')
pp=profiles.set_index('track_id').reindex(recomputed.index)
for col in ['T','L','P','U']:
    check('all_440_raw_'+col,recomputed[col].eq(pp[col]).all())
X=np.column_stack([(recomputed['T']-8)/20,recomputed.L/7,(50-recomputed.P)/49,recomputed.U/7])
check('four_normalized_variables',np.allclose(X,pp[model['feature_order']],rtol=0,atol=1e-14))
Z=(X-np.array(model['mean']))/np.array(model['scale'])
dist=((Z[:,None,:]-np.array(model['centers_standardized'])[None,:,:])**2).sum(axis=2)
assignment=np.array([model['canonical_ID_mapping'][str(k)] for k in dist.argmin(axis=1)])
check('all_440_frozen_nearest_centers',np.array_equal(assignment,pp.cluster.to_numpy()))
dev=pp.split.isin(['B','C']).to_numpy()
check('development_337',dev.sum()==337)
check('scaler_fitted_to_development_only',np.allclose(X[dev].mean(axis=0),model['mean']) and np.allclose(X[dev].std(axis=0),model['scale']))
check('profile_training_dates_before_evaluation',pd.to_datetime(pp.loc[dev,'fixed7_end']).max()<idx.loc[idx.split.eq('D'),'prediction_date'].min())

check('1650_authoritative_predictions',len(pred)==1650 and pred.track_id.is_unique)
check('all_prediction_fields_preserved',pred.sort_values('track_id').reset_index(drop=True).equals(linked[pred.columns].sort_values('track_id').reset_index(drop=True)))
q=pred.merge(labels,on='track_id',validate='one_to_one')
check('all_prediction_Y_matches_labels',q.y_true.eq(q.y).all())
check('all_threshold_decisions',pred.y_pred.eq(pred.p_y1.ge(pred.threshold).astype(int)).all())
check('103_profiles_include_TP_and_FN',linked.y_true.sum()==103 and linked.loc[linked.y_true.eq(1),'cluster'].notna().all())
check('1547_negative_profiles_remain_undefined',linked.loc[linked.y_true.eq(0),['T','L','P','U','cluster']].isna().all().all())
counts=[]
for split,g in pred.groupby('split'):
    tp=int(((g.y_true==1)&(g.y_pred==1)).sum());fn=int(((g.y_true==1)&(g.y_pred==0)).sum())
    fp=int(((g.y_true==0)&(g.y_pred==1)).sum());tn=int(((g.y_true==0)&(g.y_pred==0)).sum())
    counts.append({'split':split,'n':len(g),'TP':tp,'FP':fp,'FN':fn,'TN':tn,'precision':tp/(tp+fp),'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn)})
pd.DataFrame(counts).to_csv(OUT/'independent_confusion_counts.csv',index=False)
published=read(A/'part2_metrics_verified_unchanged.csv').set_index('split')
for row in counts:
    check('confusion_'+row['split'],all(row[key]==published.loc[row['split'],key.lower()] for key in ['TP','FP','FN','TN']))
    check('rates_'+row['split'],all(np.isclose(row[k],published.loc[row['split'],k]) for k in ['precision','recall','f1']))

# New question: are type differences uniform at equal breakthrough timing?
h=linked[linked.y_true.eq(1)].copy()
h['breakthrough_week']=pd.cut(h['T'],[7,14,21,28],labels=['D8-D14','D15-D21','D22-D28'])
cross=h.groupby(['split','cluster','breakthrough_week'],observed=True).agg(n=('track_id','size'),TP=('y_pred','sum')).reset_index()
cross['FN']=cross.n-cross.TP
cross['recall']=cross.TP/cross.n
cross.to_csv(OUT/'profile_recall_conditioned_on_timing.csv',index=False)
old=read(F/'recall_by_profile_and_breakthrough_week.csv')
keys=['split','cluster','breakthrough_week']
cmp=cross.merge(old,on=keys,validate='one_to_one',suffixes=('_new','_old'))
check('timing_cross_table_matches',len(cmp)==len(old)==len(cross) and all(np.allclose(cmp[c+'_new'],cmp[c+'_old']) for c in ['n','TP','FN','recall']))
type_rows=[]
for (split,cluster),g in h[h.cluster.isin([2,3])].groupby(['split','cluster']):
    type_rows.append({'split':split,'cluster':int(cluster),'n':len(g),'early_breakthrough_n':int(g['T'].le(14).sum()),'early_breakthrough_share':float(g['T'].le(14).mean()),'recall':float(g.y_pred.mean())})
pd.DataFrame(type_rows).to_csv(OUT/'profile_timing_composition.csv',index=False)
fn=h[h.y_pred.eq(0)]
new_findings={'FN_total':len(fn),'FN_cluster3':int(fn.cluster.eq(3).sum()),'FN_full7_Top50':int(fn.L.eq(7).sum()),
              'FN_D22_D28':int(fn['T'].ge(22).sum()),'actual_D22_D28':int(h['T'].ge(22).sum()),
              'late_share_of_FN':float(fn['T'].ge(22).mean()),'late_share_of_actual_breakthroughs':float(h['T'].ge(22).mean()),
              'interpretation':'Retrospective subgroup diagnostics, not prospective path prediction or causal attribution.'}
write('additional_comparison_findings.json',new_findings)

# Recompute the early-signal table from raw ranks, rather than its feature file.
early_raw=chart[chart.day.between(1,7)].copy()
early_raw['day_rank']=early_raw.day*early_raw['rank']
early_raw['day_squared']=early_raw.day**2
e=early_raw.groupby('track_id').agg(n=('rank','size'),sum_day=('day','sum'),sum_rank=('rank','sum'),sum_day_rank=('day_rank','sum'),sum_day_squared=('day_squared','sum'))
e['rank_speed']=-(e.n*e.sum_day_rank-e.sum_day*e.sum_rank)/(e.n*e.sum_day_squared-e.sum_day**2)
e['on_D7']=e.index.isin(early_raw.loc[early_raw.day.eq(7),'track_id'])
e=e.join(labels.set_index('track_id').y).loc[idx.loc[idx.split.isin(['B','C']),'track_id']]
e['day7_visibility']=np.where(e.on_D7,'on_Top200','off_Top200')
e['week_continuity']=np.where(e.n.eq(7),'all_7_days_onchart','fewer_than_7_days')
e['momentum_sign']=np.select([e.n.lt(2),e.rank_speed.gt(0)],['insufficient_observations','improving'],default='flat_or_declining')
signals=[]
for feature in ['day7_visibility','week_continuity','momentum_sign']:
    for group,g in e.groupby(feature):
        signals.append({'feature':feature,'group':group,'n':len(g),'future_breakthroughs':int(g.y.sum()),'breakthrough_rate':float(g.y.mean())})
signals=pd.DataFrame(signals)
old=read(F/'development_early_signal_rates.csv')
cmp=signals.merge(old,on=['feature','group'],validate='one_to_one',suffixes=('_raw','_reported'))
check('early_signals_recomputed_from_raw',len(cmp)==7 and all(np.allclose(cmp[c+'_raw'],cmp[c+'_reported']) for c in ['n','future_breakthroughs','breakthrough_rate']),required=False)
signals.to_csv(OUT/'early_signals_independent_raw.csv',index=False)
cmp.to_csv(OUT/'early_signal_comparison.csv',index=False)
feature_values=read(ROOT/'data/stage1/features_25.csv').set_index('track_id')
slopes=e[['rank_speed','y']].join(feature_values[['rank_speed']].rename(columns={'rank_speed':'provided_rank_speed'}))
disagreements=slopes[slopes.rank_speed.gt(0).ne(slopes.provided_rank_speed.gt(0))]
check('only_one_zero_slope_boundary_disagreement',len(disagreements)==1 and disagreements.index[0]=='38TgLPNHsPzgqri5G4SPun' and disagreements.iloc[0].rank_speed==0 and abs(disagreements.iloc[0].provided_rank_speed)<1e-12 and disagreements.iloc[0].y==0)
counterexample=early_raw[early_raw.track_id.isin(disagreements.index)][['track_id','date','day','rank']].sort_values(['track_id','day'])
counterexample.to_csv(OUT/'zero_slope_counterexample.csv',index=False)
write('zero_slope_repair.json',{'severity':'P2','status':'Fixed in packaged Part3 descriptions; original Part2 features and predictions unchanged',
    'location':'Part3 section 7, momentum-sign descriptive table',
    'observed':'One zero-OLS-slope ID is classified as improving because supplied slope is +5.075305255429287e-16.',
    'supported_correction':'For the Part3 descriptive trend-sign condition, treat abs(slope)<=1e-12 as zero; retain original Part2 features, scores, labels and threshold.',
    'improving_before':{'n':1537,'positive':285,'rate':285/1537},'improving_exact_zero_after':{'n':1536,'positive':285,'rate':285/1536},
    'flat_or_declining_before':{'n':2601,'positive':45,'rate':45/2601},'flat_or_declining_exact_zero_after':{'n':2602,'positive':45,'rate':45/2602},
    'material_impact':'No change to breakthrough labels, clusters, model predictions, or substantive early-signal conclusions.'})

# Reuse independently checked D29-D56 table only after checking cohort/counts.
later=read(F/'exploratory_D29_D56_followup.csv')
check('delayed_followup_IDs',set(later.track_id)==set(pred.loc[pred.y_true.eq(0),'track_id']))
archive=ROOT/'data/Spotify_Stage3_交接包.zip'
with ZipFile(archive) as z:
    originals={name:sha256(z.read(name)).hexdigest() for name in z.namelist() if not name.endswith('/')}
current={path.relative_to(P2).as_posix():sha256(path.read_bytes()).hexdigest() for path in P2.rglob('*') if path.is_file()}
check('all_19_Part2_files_match_original_ZIP',len(originals)==19 and originals==current)
refit_reference = os.environ.get('STAT4073_REFIT_REFERENCE')
if refit_reference:
    archived = json.loads(Path(refit_reference).read_text(encoding='utf-8'))
    current_model = json.loads((BC/'frozen_model.json').read_text(encoding='utf-8'))
    numeric = {'mean', 'scale', 'centers_standardized', 'centers_raw'}
    check('refitted_model_contract', {k:v for k,v in archived.items() if k not in numeric} ==
          {k:v for k,v in current_model.items() if k not in numeric})
    for key in sorted(numeric):
        np.testing.assert_allclose(archived[key], current_model[key], atol=1e-11, rtol=0)
    check('refitted_centers_match_numerically', True)
else:
    check('cluster_model_matches_prior_review',sha256((BC/'frozen_model.json').read_bytes()).hexdigest()=='f101ed9e58283583c4ee0ea4f98a59c723cab1ffe2c4569ba8669ae0609d2a60')
status='PASS' if all(checks.values()) else 'FAIL'
assert all(checks.values()), 'Packaged validation failed'
write('review_checks.json',{'status':status,'checks':checks,'checks_n':len(checks),'source_sha256':sha256(SRC.read_bytes()).hexdigest(),
     'original_part2_file_hashes':current,'out_of_scope':['Replaying Part2 training and score generation: fitted estimator and coefficients not supplied.','Refreshing/revalidating upstream Spotify or Kaggle history.'],
     'reused_evidence':'results/paths/final_validation.json','new_findings':new_findings})
print(json.dumps({'checks_n':len(checks),'status':status,'additional_findings':new_findings,'all_Part2_files_unchanged':19},ensure_ascii=False))
