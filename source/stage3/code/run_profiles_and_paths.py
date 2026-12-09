"""Complete Part 3 narrative evidence without changing the Part 2 handoff.

Uses the already frozen B/C K=3 profiles and verified prediction linkage.
Adds actual daily-state trajectories, early descriptive profiles, timing-specific
recall, and a prespecified exploratory D29-D56 follow-up of original y=0 IDs.
"""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json
import math
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'results/paths'
OUT.mkdir(parents=True,exist_ok=True)
ROOT = HERE.parent
ALIGNED = ROOT / 'results/linkage'
BC = ROOT / 'results/clustering'
PART2 = ROOT / 'data/part2_original'
STAGE = ROOT / 'data/stage1'
KEY = 'track_id'


def clean(obj):
    if isinstance(obj,dict): return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple,np.ndarray)): return [clean(v) for v in obj]
    if isinstance(obj,(np.integer,np.floating,np.bool_)): return clean(obj.item())
    if isinstance(obj,float) and not math.isfinite(obj): return None
    if isinstance(obj,(pd.Timestamp,Path)): return str(obj)
    return obj


def dump(name,payload):
    (OUT/name).write_text(json.dumps(clean(payload),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def save(name,frame):
    frame.to_csv(OUT/name,index=False,encoding='utf-8-sig',date_format='%Y-%m-%d')


def wilson(tp,n):
    if not n: return np.nan,np.nan
    z=1.959963984540054
    p=tp/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,center-half),min(1.,center+half)


def describe(frame,keys,columns):
    rows=[]
    for value,g in frame.groupby(keys,observed=True):
        value=value if isinstance(value,tuple) else (value,)
        row=dict(zip(keys,value))|{'n':len(g)}
        for c in columns:
            row[c+'_valid_n']=g[c].notna().sum()
            for q,tag in [(.25,'q25'),(.5,'median'),(.75,'q75')]:
                row[c+'_'+tag]=g[c].quantile(q)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    source_hashes={str(p.relative_to(PART2)):sha256(p.read_bytes()).hexdigest() for p in PART2.rglob('*') if p.is_file()}
    model_hash=sha256((BC/'frozen_model.json').read_bytes()).hexdigest()
    contract=json.loads((ALIGNED/'alignment_contract.json').read_text())
    pos=pd.read_csv(ALIGNED/'all_440_breakthrough_profiles.csv',parse_dates=['first_date','prediction_date','label_end','break_date','fixed7_end'])
    pred=pd.read_csv(ALIGNED/'all_1650_predictions_with_part3.csv',parse_dates=['first_date','prediction_date','label_end'])
    timeline=pd.read_csv(ALIGNED/'fixed7_daily_records.csv',parse_dates=['date'])
    idx=pd.read_csv(PART2/'sample_index.csv')
    labels=pd.read_csv(PART2/'labels_21d.csv')
    features=pd.read_csv(STAGE/'features_25.csv')
    dev=pos[pos.split.isin(['B','C'])].copy()
    assert len(pos)==440 and len(dev)==337 and len(pred)==1650
    # Preserve cohort/period membership. Descriptive pooled totals do not refit centers.
    pos['period']=np.where(pos.split.isin(['B','C']),'development_BC',pos.split)
    counts=pos.groupby(['period','cluster']).size().rename('n').reset_index()
    counts['share']=counts.n/counts.groupby('period').n.transform('sum')
    save('profile_counts_by_period.csv',counts)
    profcols=['T','L','P','U','post_continuous_share','post_offchart_share','top50_days_7','top50_entries_7']
    save('development_profile_summary.csv',describe(dev,['cluster'],profcols))
    save('all_440_profile_summary.csv',describe(pos,['cluster'],profcols))
    characteristic=[]
    for period,g in [('development_BC',dev),('all_440',pos)]:
        for cluster,h in g.groupby('cluster'):
            characteristic.append({'population':period,'cluster':cluster,'n':len(h),'full7_top50_n':h.L.eq(7).sum(),
                                   'full7_top50_share':h.L.eq(7).mean(),'top50_reentry_n':h.top50_entries_7.gt(1).sum(),
                                   'top50_reentry_share':h.top50_entries_7.gt(1).mean(),'any_offchart_n':h.U.gt(0).sum(),
                                   'possible_alternative_ID_n':h.possible_alternative_ID.sum(),'Dec20_26_n':h.break_Dec20_26.sum(),
                                   'either_special_flag_n':(h.possible_alternative_ID|h.break_Dec20_26).sum()})
    save('profile_characteristics.csv',pd.DataFrame(characteristic))
    # Fully populated daily-state table: denominator is all songs in each group.
    line=timeline.merge(pos[[KEY,'cluster','period']],on=[KEY],validate='many_to_one',suffixes=('','_profile'))
    state_rows=[]
    for (period,cluster,offset),g in line.groupby(['period','cluster','offset_from_break']):
        for state in [0,1,2,3]:
            state_rows.append({'period':period,'cluster':cluster,'offset_from_break':offset,'state':state,
                               'n':int(g.state.eq(state).sum()),'denominator':len(g),'share':g.state.eq(state).mean()})
    states=pd.DataFrame(state_rows)
    save('daily_state_profile.csv',states)
    assert states.groupby(['period','cluster','offset_from_break']).share.sum().sub(1).abs().lt(1e-12).all()
    overall_states=states.groupby(['cluster','offset_from_break','state'],as_index=False).agg(n=('n','sum'),denominator=('denominator','sum'))
    overall_states['share']=overall_states.n/overall_states.denominator
    save('daily_state_profile_all440.csv',overall_states)
    assert overall_states.groupby(['cluster','offset_from_break']).share.sum().sub(1).abs().lt(1e-12).all()
    # Read the full first-week cohort to avoid comparing only correctly predicted hits.
    development=idx[idx.split.isin(['B','C'])].merge(labels,on=KEY,validate='one_to_one').merge(features,on=KEY,validate='one_to_one')
    development=development.merge(dev[[KEY,'cluster']],on=KEY,how='left',validate='one_to_one')
    development['profile']=development.cluster.map(lambda v:f'cluster_{int(v)}' if pd.notna(v) else 'no_breakthrough')
    earlycols=['first_rank','best_rank','day7_rank','q_day7','rank_speed','rank_recent_speed','onchart_days']
    early=describe(development,['profile'],earlycols)
    early=early.merge(development.groupby('profile').day7_offchart.mean().rename('day7_offchart_share'),on='profile',validate='one_to_one')
    save('first_week_data_portraits.csv',early)
    # Natural zero and seven-day cutoffs; descriptive, not learned rules.
    development['day7_visibility']=np.where(development.day7_offchart.eq(1),'off_Top200','on_Top200')
    development['week_continuity']=np.where(development.onchart_days.eq(7),'all_7_days_onchart','fewer_than_7_days')
    development['momentum_sign']=np.select([development.rank_speed.isna(),development.rank_speed.gt(1e-12)],['insufficient_observations','improving'],default='flat_or_declining')
    # Treat numerical OLS noise around zero as flat in Part3 descriptions only.
    # The original feature table and all Part2 predictions remain unchanged.
    signals=[]
    for feature in ['day7_visibility','week_continuity','momentum_sign']:
        for value,g in development.groupby(feature):
            hits=int(g.y.sum()); n=len(g)
            signals.append({'feature':feature,'group':value,'n':n,'future_breakthroughs':hits,'breakthrough_rate':hits/n})
    save('development_early_signal_rates.csv',pd.DataFrame(signals))
    # Inspect full sequences of development examples selected by distance, not fame.
    week=pd.read_csv(PART2/'first_week_daily.csv.gz',parse_dates=['date'])
    future=pd.read_csv(PART2/'future_daily.csv.gz',parse_dates=['date'])
    raw28=pd.concat([week,future],ignore_index=True)
    selected=[]
    for cluster,g in dev.groupby('cluster'):
        for role,selection in [('nearest',g.nsmallest(1,'distance_to_center')),('boundary',g.nsmallest(1,'distance_margin'))]:
            for _,r in selection.iterrows():
                seq=raw28[raw28[KEY].eq(r[KEY])].sort_values('day')
                early_ranks=seq[seq.day.le(7)]['rank']
                post=line[line[KEY].eq(r[KEY])].sort_values('offset_from_break')['rank']
                fmt=lambda values:'|'.join('off' if pd.isna(v) else str(int(v)) for v in values)
                selected.append({KEY:r[KEY],'cluster':cluster,'role':role,'track_name':r.track_name,'artist':r.artist,
                                 'first_date':r.first_date,'T':r['T'],'L':r.L,'P':r.P,'U':r.U,
                                 'D1_D7_ranks':fmt(early_ranks),'D8_D28_ranks':fmt(seq[seq.day.ge(8)]['rank']),
                                 'T_T6_ranks':fmt(post),'possible_alternative_ID':r.possible_alternative_ID})
    save('typical_and_boundary_paths.csv',pd.DataFrame(selected))
    # Timing bins correspond to the three forecast weeks; they are not extra clusters.
    hits=pred[pred.y_true.eq(1)].copy()
    hits['breakthrough_week']=pd.cut(hits['T'],[7,14,21,28],labels=['D8-D14','D15-D21','D22-D28'])
    recall=[]
    for (split,weekbin),g in hits.groupby(['split','breakthrough_week'],observed=True):
        n=len(g);tp=int(g.y_pred.sum());lo,hi=wilson(tp,n)
        recall.append({'split':split,'breakthrough_week':weekbin,'n':n,'TP':tp,'FN':n-tp,'recall':tp/n,
                       'CI95_low':lo,'CI95_high':hi,'score_median':g.p_y1.median()})
    save('recall_by_breakthrough_week.csv',pd.DataFrame(recall))
    assert sum(r['TP'] for r in recall)==57 and sum(r['FN'] for r in recall)==46
    # Describe timing within each profile as well: profile-level recall must not
    # be interpreted as an independent effect of post-break persistence.
    cross=[]
    for (split,cluster,weekbin),g in hits.groupby(['split','cluster','breakthrough_week'],observed=True):
        n=len(g);tp=int(g.y_pred.sum());lo,hi=wilson(tp,n)
        cross.append({'split':split,'cluster':int(cluster),'breakthrough_week':weekbin,'n':n,'TP':tp,'FN':n-tp,
                      'recall':tp/n,'CI95_low':lo,'CI95_high':hi})
    save('recall_by_profile_and_breakthrough_week.csv',pd.DataFrame(cross))
    # Exploratory follow-up fixed at D29-D56 before computation. This never
    # changes the official D8-D28 label or the prediction correctness category.
    source=STAGE.parent/'source/Spotify_expanded_v173.zip'
    assert sha256(source.read_bytes()).hexdigest()=='9f4da1e63c5d572a63742412a74dd95290b65ecd4601c1f88fe7e659aff43834'
    with ZipFile(source) as z:
        raw=pd.read_csv(z.open('global_daily.csv'),parse_dates=['date'])
    complete=set(raw.groupby('date')['rank'].agg(lambda a:set(a)==set(range(1,201))).loc[lambda a:a].index)
    max_date=raw.date.max()
    rank_index=raw.set_index([KEY,'date'])['rank']
    delayed=[]
    for r in pred[pred.y_true.eq(0)].itertuples(index=False):
        dates=pd.date_range(r.first_date+pd.Timedelta(days=28),periods=28)
        reason='right_censored_at_source_end' if dates[-1]>max_date else 'incomplete_chart_calendar' if not all(d in complete for d in dates) else ''
        available=not reason
        if available:
            ranks=rank_index.reindex(pd.MultiIndex.from_product([[r.track_id],dates])).to_numpy(dtype=float)
            where=np.flatnonzero(np.isfinite(ranks)&(ranks<=50))
            later=int(len(where)>0)
            first_day=int(where[0]+29) if len(where) else np.nan
        else:
            later,first_day=np.nan,np.nan
        delayed.append({KEY:r.track_id,'split':r.split,'official_outcome':r.outcome,'official_y_true':0,
                        'followup_complete':available,'unavailable_reason':reason,'delayed_top50_D29_D56':later,
                        'first_delayed_day':first_day,'followup_end':dates[-1]})
    followup=pd.DataFrame(delayed)
    assert len(followup)==1547 and followup.groupby('official_outcome').size().to_dict()=={'FP':53,'TN':1494}
    save('exploratory_D29_D56_followup.csv',followup)
    followup_summary=[]
    for (split,outcome),g in followup.groupby(['split','official_outcome']):
        available=g[g.followup_complete]
        n=len(available);hits=int(available.delayed_top50_D29_D56.sum());lo,hi=wilson(hits,n)
        followup_summary.append({'split':split,'official_outcome':outcome,'official_n':len(g),'complete_followup_n':n,
                                 'incomplete_n':len(g)-n,'delayed_top50_n':hits,'delayed_rate_complete_only':hits/n if n else np.nan,
                                 'CI95_low':lo,'CI95_high':hi})
    save('exploratory_delayed_breakthrough_summary.csv',pd.DataFrame(followup_summary))
    # Headline facts are outputs of these source-backed computations.
    summary={'authority':'Unchanged Part 2 handoff; aligned contract reused',
             'clustering_refitted':False,'classifier_refitted':False,'threshold_changed':False,
             'profile_population':440,'development_profile_n':337,'evaluation_true_breakthrough_n':103,
             'official_prediction_rows':1650,'extra_followup':'Exploratory D29-D56 among original y=0, complete calendar only',
             'first_week_comparison_scope':'B+C development population; descriptive association, not independent feature validation',
             'special_group_scope':'Identity and calendar flags qualify interpretation; no canonical ID merge or main-cohort deletion',
             'files_unchanged':None,'frozen_profile_model_sha256':model_hash}
    after={str(p.relative_to(PART2)):sha256(p.read_bytes()).hexdigest() for p in PART2.rglob('*') if p.is_file()}
    assert source_hashes==after
    assert sha256((BC/'frozen_model.json').read_bytes()).hexdigest()==model_hash
    summary['files_unchanged']=len(after)
    dump('analysis_summary.json',summary)
    print('All Part 2 files and frozen K=3 centers unchanged.')
    print('\nEarly signal rates:\n'+pd.DataFrame(signals).round(4).to_string(index=False))
    print('\nRecall by forecast week:\n'+pd.DataFrame(recall).round(4).to_string(index=False))
    print('\nExploratory delayed breakthroughs (official labels unchanged):\n'+pd.DataFrame(followup_summary).round(4).to_string(index=False))
    print('\nProfile characteristics:\n'+pd.DataFrame(characteristic).round(4).to_string(index=False))


if __name__=='__main__':
    main()
