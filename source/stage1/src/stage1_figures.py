"""Stage 1 figures derived solely from the published Stage 1 data contract."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import STAGE, dump, read_json

INK, TEAL, BLUE, AMBER, GRAY = '#14303b', '#0d786e', '#356895', '#bb653b', '#566b76'
LINE, LIGHT = '#d9e5e4', '#e9f4f0'


def configure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.titlecolor':INK,
                         'axes.labelcolor':INK,'axes.edgecolor':LINE,'axes.spines.right':False,
                         'axes.spines.top':False,'xtick.color':GRAY,'ytick.color':GRAY,'figure.facecolor':'white',
                         'savefig.facecolor':'white','axes.axisbelow':True})


def save(fig, path):
    fig.savefig(path, dpi=165, facecolor='white')
    plt.close(fig)


def matched_week():
    core = pd.read_csv(STAGE / 'features_25.csv')
    sample = pd.read_csv(STAGE / 'sample_index.csv')
    catalog = pd.read_csv(STAGE / 'track_catalog.csv')
    week = pd.read_csv(STAGE / 'first_week_daily.csv.gz')
    cohort = sample[sample.split.eq('B')].merge(core, on='track_id', validate='one_to_one')
    for rank in sorted(cohort.day7_rank.dropna().unique(), key=lambda d: (abs(d - 70), d)):
        matched = cohort[cohort.day7_rank.eq(rank)].sort_values(['prediction_date','track_id'])
        rise = matched[matched.first_rank.gt(rank) & matched.rank_speed.gt(0)]
        fall = matched[matched.first_rank.lt(rank) & matched.rank_speed.lt(0)]
        if len(rise) and len(fall):
            examples = pd.concat([rise.iloc[:1],fall.iloc[:1]]).merge(catalog,on='track_id')
            break
    fig, ax = plt.subplots(figsize=(9.6,3.5), layout='constrained')
    details = []
    for row, color, movement in zip(examples.itertuples(), [TEAL,AMBER], ['Improving','Falling']):
        r = week[week.track_id.eq(row.track_id)].sort_values('day')
        series = [None if pd.isna(v) else int(v) for v in r['rank']]
        ax.plot(r.day,r['rank'],'o-',color=color,label=f'{movement}: {row.track_name}',lw=2.3)
        off = r.loc[r['rank'].isna(),'day']
        ax.scatter(off, [211]*len(off),marker='x',color=color,s=25)
        details.append({'track_id':row.track_id,'track_name':row.track_name,'artist':row.artist,
                        'movement':movement,'first_rank':int(row.first_rank),'day7_rank':int(row.day7_rank),
                        'week_ranks':series})
    ax.axhline(50, color=GRAY,ls=':',lw=1.2)
    ax.axvline(7, color=GRAY,ls='--',lw=1)
    ax.annotate(f'Both rank {int(rank)} on day 7',xy=(7,rank),xytext=(4.56,36),
                arrowprops={'arrowstyle':'->','color':GRAY},color=GRAY)
    ax.set(xlabel='Calendar day since first observed appearance',ylabel='Global chart rank',
           xticks=range(1,8),xlim=(.85,7.28),ylim=(220,25),yticks=[50,100,150,200,211],
           yticklabels=['50','100','150','200','Off-chart'])
    ax.grid(axis='y', alpha=.27)
    ax.legend(loc='lower right',fontsize=9)
    save(fig,STAGE/'01_matched_day7.png')
    dump(STAGE/'matched_example.json', {'selector':'B: closest d7 rank to 70 (tie lower rank); earliest opposite endpoint moves and fitted slopes.',
                                       'tracks':details})


def cohort_plot(quality):
    counts = quality['eligibility_counts']
    drops = [-counts[name] for name in ['washout','incomplete_followup','incomplete_chart','already_top50']]
    valid = quality['analysis_songs']
    trace = [quality['track_ids']]
    for drop in drops:
        trace.append(trace[-1] + drop)
    fig, ax = plt.subplots(figsize=(10,3.5),layout='constrained')
    labels = ['Raw track IDs','90-day\nwash-in','Follow-up\nunfinished','Incomplete\nchart','First-week\nTop50','Eligible IDs']
    ax.bar([0,5],[trace[0],valid],color=[BLUE,TEAL],width=.61)
    for i,drop in enumerate(drops,1):
        ax.bar(i,-drop,bottom=trace[i],color=AMBER,width=.59)
        ax.text(i,trace[i-1]+280,f'{drop:,}',ha='center',fontsize=11,color=AMBER)
    for i in range(5):
        y=trace[min(i,4)]
        ax.plot([i+.31,i+.69],[y,y],color=GRAY,ls=':',lw=.85)
    ax.text(0,trace[0]+290,f'{trace[0]:,}',ha='center',fontsize=12,weight='bold')
    ax.text(5,valid+290,f'{valid:,}',ha='center',fontsize=12,weight='bold')
    ax.set(xticks=np.arange(6),xticklabels=labels,ylabel='Distinct Spotify track IDs',ylim=(0,14000))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
    ax.grid(axis='y',alpha=.22)
    save(fig,STAGE/'02_cohort_waterfall.png')


def coverage_plot():
    weekly = pd.read_csv(STAGE/'first_week_daily.csv.gz')
    later = pd.read_csv(STAGE/'future_daily.csv.gz')
    ranks = pd.concat([weekly,later])
    state = pd.crosstab(ranks.day,ranks.state,normalize='index').reindex(columns=range(4),fill_value=0)
    fig, ax = plt.subplots(figsize=(9.6,3.3),layout='constrained')
    ax.stackplot(state.index, state.T, labels=['Off-chart','Ranks 101–200','Ranks 51–100','Top50'],
                 colors=['#dddfe3','#b1c7d8','#6288ad','#0e796d'])
    ax.axvline(7.5,color=GRAY,ls='--',lw=1)
    ax.set(xlabel='Calendar day since first observed appearance',ylabel='Share of 8,446 eligible IDs',
           xticks=[1,7,14,21,28],xlim=(1,28),ylim=(0,1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(loc='lower right',ncol=2,fontsize=8)
    save(fig,STAGE/'03_observed_status.png')


def build():
    configure()
    matched_week()
    cohort_plot(read_json(STAGE/'data_quality.json'))
    coverage_plot()


if __name__ == '__main__':
    build()

