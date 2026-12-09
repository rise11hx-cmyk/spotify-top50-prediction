"""Export source-backed PNG/SVG figures and their plotted data, offline."""
from pathlib import Path
import json
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
P=ROOT/'results/paths'
A=ROOT/'results/linkage'
C=ROOT/'results/clustering'
font=ROOT/'assets/fonts/ProjectCJK-Regular.ttf'
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
 'font.size':12,'axes.titlesize':16,'axes.labelsize':12,'legend.fontsize':10.5,
 'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
 'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'path','pdf.fonttype':42})
COLORS={1:'#A96916',2:'#4775AB',3:'#167B69'}
NAMES={1:'特殊高脱榜型',2:'门槛附近波动型',3:'一周持续型'}
PERIOD={'D':'2024年','E':'2025-2026年'}
index=[]
def read(path): return pd.read_csv(path)
def save(fig,key,title,scope,data,sources,caveat):
    # 导出的单张图片也保留范围与限制，避免放进PPT后丢失解释边界。
    width_chars=max(42,int(fig.get_figwidth()*72*.93/9.2))
    footer='范围：'+scope+'。'+caveat
    fig.text(.035,-.035,'\n'.join(textwrap.wrap(footer,width=width_chars)),ha='left',va='top',fontsize=9.2,color='#536A75')
    fig.savefig(OUT/'png'/f'{key}.png',dpi=190,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/'svg'/f'{key}.svg',bbox_inches='tight',facecolor='white')
    data.to_csv(OUT/'data'/f'{key}.csv',index=False,encoding='utf-8-sig')
    index.append({'figure_id':key,'title':title,'scope':scope,'data_file':f'figures/data/{key}.csv',
                  'source_files':sources,'caveat':caveat,'png':f'figures/png/{key}.png','svg':f'figures/svg/{key}.svg'})
    plt.close(fig)

def main():
    for path in ['png','svg','data']: (OUT/path).mkdir(parents=True,exist_ok=True)
    # Logic diagram, with distinct prospective and retrospective stages.
    fig,ax=plt.subplots(figsize=(11.5,5.8));ax.set(xlim=(0,12),ylim=(0,6));ax.axis('off')
    nodes=[(.2,4.0,3.3,1.25,'共同研究口径\nD1首见；D1-D7从未Top50'),
           (4.2,4.0,3.3,1.25,'Part2：D7后预测\nD8-D28是否至少一次Top50'),
           (8.2,4.0,3.3,1.25,'冻结1650条预测\nTP57 / FN46 / FP53 / TN1494'),
           (.2,1.1,3.3,1.65,'Part3：真实突破画像\n337开发拟合；103评估分配\nT至T+6，固定7天'),
           (4.2,1.1,3.3,1.65,'四维量化与三组画像\n时点 / 连续 / 深度 / 脱榜\n核对逐日过程、首周特征'),
           (8.2,1.1,3.3,1.65,'画像与冻结预测对接\n分类型、分突破周次看召回\n误报随访不改主标签')]
    for x,y,w,h,text in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',facecolor='#EEF4F7',edgecolor='#CBD8DF'))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=12)
    for start,end in [((3.6,4.6),(4.05,4.6)),((7.6,4.6),(8.05,4.6)),((1.85,3.9),(1.85,2.85)),((3.6,1.9),(4.05,1.9)),((7.6,1.9),(8.05,1.9)),((9.85,3.9),(9.85,2.85))]:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=16,color='#607887',linewidth=1.5))
    ax.text(6,.3,'事后画像与随访不进入D7预测；Part2模型、分值、阈值与标签保持不变。',ha='center',fontsize=12,color='#465B67')
    save(fig,'fig00_logic','预测、回溯画像与误差诊断的衔接','统一口径',pd.DataFrame([{'node':i+1,'content':n[-1]} for i,n in enumerate(nodes)]),
         'results/linkage/alignment_contract.json','画像只在真实突破后定义，未突破ID不填零归类。')

    k=read(C/'K_comparison.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8))
    axes[0].plot(k.K,k.silhouette,'o-',color=COLORS[2],lw=2)
    axes[0].scatter([3],k.loc[k.K.eq(3),'silhouette'],s=110,color=COLORS[3],zorder=3)
    axes[0].set(title='候选K的轮廓系数',xlabel='聚类数K',ylabel='平均轮廓系数',xticks=[2,3,4,5],ylim=(.30,.40))
    axes[1].errorbar(k.K,k.ARI_median,yerr=[k.ARI_median-k.ARI_q25,k.ARI_q75-k.ARI_median],fmt='o-',capsize=5,color=COLORS[3])
    axes[1].axhline(.7,color='#A96916',ls='--',label='筛选线0.70')
    axes[1].set(title='80%子样本的分组一致性',xlabel='聚类数K',ylabel='ARI中位数及四分位区间',xticks=[2,3,4,5],ylim=(.60,1.025));axes[1].legend()
    for ax in axes: ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    save(fig,'fig01_K_selection','开发期选择K=3','B+C，337个真实突破ID',k,'results/clustering/K_comparison.csv',
         '误差线为50次子抽样ARI的四分位范围，不是95%置信区间；这是同一开发数据的稳定性。')

    prof=read(A/'all_440_breakthrough_profiles.csv')
    cols=['break_time_normalized','post_continuous_share','break_depth','post_offchart_share']
    med=prof.groupby('cluster')[cols].median(); rawmed=prof.groupby('cluster')[['T','L','P','U']].median()
    fig,ax=plt.subplots(figsize=(10.5,4.5))
    ax.imshow(med.to_numpy(),cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set(xticks=range(4),xticklabels=['突破时点\n较高=较晚','最长连续比例\n较高=较持续','突破深度\n较高=排名更靠前','原ID脱榜比例\n较高=缺席更多'],
           yticks=range(3),yticklabels=[NAMES[c]+f'（n={prof.cluster.eq(c).sum()}）' for c in med.index],title='三组画像的四维中位数')
    for i,c in enumerate(med.index):
        annotations=[f'D{rawmed.loc[c,"T"]:.0f}',f'{med.loc[c,cols[1]]:.1%}',f'第{rawmed.loc[c,"P"]:.0f}名',f'{med.loc[c,cols[3]]:.1%}']
        for j,label in enumerate(annotations):ax.text(j,i,label,ha='center',va='center',fontsize=15,color='white' if med.iloc[i,j]>.6 else '#122C42')
    fig.tight_layout()
    save(fig,'fig02_four_dimensions','三组画像的四维特征','正式突破ID共440；中心仅由337开发ID拟合',prof[['track_id','cluster',*cols,'T','L','P','U']],
         'results/linkage/all_440_breakthrough_profiles.csv','各列为独立中位数，不可拼接成一首歌；色深对应自然0-1值，不是综合得分。')

    fig,axes=plt.subplots(1,2,figsize=(11.8,5.0));rng=np.random.default_rng(42)
    plotting=prof[['track_id','cluster','T','L','P','U','post_continuous_share','post_offchart_share']].copy()
    plotting['display_T']=plotting['T']+rng.uniform(-.12,.12,len(plotting))
    plotting['display_continuity']=np.clip(plotting.post_continuous_share+rng.uniform(-.012,.012,len(plotting)),0,1)
    plotting['display_P']=plotting.P+rng.uniform(-.12,.12,len(plotting))
    plotting['display_offchart']=np.clip(plotting.post_offchart_share+rng.uniform(-.012,.012,len(plotting)),0,1)
    for c in [1,2,3]:
        g=plotting[plotting.cluster.eq(c)]
        axes[0].scatter(g.display_T,g.display_continuity,s=27,alpha=.6,c=COLORS[c],marker=['o','s','^'][c-1],label=NAMES[c])
        axes[1].scatter(g.display_P,g.display_offchart,s=27,alpha=.6,c=COLORS[c],marker=['o','s','^'][c-1])
    axes[0].set(title='突破时点与连续性',xlabel='首次突破相对日T',ylabel='最长连续Top50比例',xlim=(7,29),ylim=(-.05,1.06))
    axes[1].set(title='最佳排名与原ID脱榜',xlabel='固定7天最佳排名P（向左更靠前）',ylabel='原ID脱榜比例',xlim=(0,51),ylim=(-.05,1.06))
    for ax in axes:ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
    axes[0].legend(loc='lower left');fig.tight_layout()
    save(fig,'fig03_projections','四维指标的两组二维投影','440个实际突破ID',plotting,'results/linkage/all_440_breakthrough_profiles.csv',
         '仅展示二维投影，不是四象限分类；点位轻微抖动仅减少重叠，计算采用原值。')

    d=read(P/'daily_state_profile_all440.csv');top=d[d.state.eq(3)]
    fig,ax=plt.subplots(figsize=(10.5,4.8))
    for c in [1,2,3]:
        g=top[top.cluster.eq(c)].sort_values('offset_from_break')
        ax.plot(g.offset_from_break,g.share,marker=['o','s','^'][c-1],lw=2,label=f'{NAMES[c]}（n={g.denominator.iloc[0]}）',color=COLORS[c])
    ax.set(title='按突破当天对齐后的Top50保持情况',xlabel='突破后的相对日（0=突破当天）',ylabel='当日位于Top50的ID比例',xticks=range(7),ylim=(-.04,1.07))
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2);ax.legend(loc='center right');fig.tight_layout()
    save(fig,'fig04_daily_paths','三组画像的逐日Top50表现','440个ID；各组分母固定',top,'results/paths/daily_state_profile_all440.csv',
         '来自定义画像的同一批记录，是过程描述与核对，不是独立外部验证。')

    examples=read(P/'typical_and_boundary_paths.csv');near=examples[examples.role.eq('nearest')]
    fig,axes=plt.subplots(1,3,figsize=(12,4.7),sharey=True);seq=[]
    for ax,(_,row) in zip(axes,near.sort_values('cluster').iterrows()):
        ranks=np.array([np.nan if v=='off' else float(v) for v in row.T_T6_ranks.split('|')]);c=int(row.cluster)
        ax.plot(range(7),ranks,'o-',lw=2,color=COLORS[c]);ax.axhline(50,color='#80909A',ls='--',lw=1)
        for day,rank in enumerate(ranks):
            seq.append({'track_id':row.track_id,'cluster':c,'track_name':row.track_name,'offset':day,'rank':rank})
            if np.isnan(rank):ax.text(day,.035,'榜外',transform=ax.get_xaxis_transform(),ha='center',fontsize=9,color='#6E6E6E')
        title=row.track_name if len(row.track_name)<26 else row.track_name[:23]+'...'
        ax.set(title=f'{NAMES[c]}\n{title}',xlabel='突破后相对日',xticks=range(7),ylim=(205,1));ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('日榜排名（越靠上越好）');fig.tight_layout()
    save(fig,'fig05_prototypes','开发期中心附近的实际个例','开发期距各组中心最近的3个ID',pd.DataFrame(seq),'results/paths/typical_and_boundary_paths.csv',
         '榜外实际名次未知，未填为201；缺席处不连线。“榜外”文字位置不代表排名。个例不代表全部组内歌曲。')

    sig=read(P/'development_early_signal_rates.csv')
    order=['on_Top200','off_Top200','all_7_days_onchart','fewer_than_7_days','improving','flat_or_declining','insufficient_observations']
    sig=sig.set_index('group').loc[order].reset_index()
    names=['D7仍在Top200','D7已不在Top200','首周7天均在榜','首周在榜不足7天','排名趋势改善','趋势持平或下降','趋势无法计算']
    fig,ax=plt.subplots(figsize=(10.8,5.3));y=np.arange(7)
    ax.barh(y,sig.breakthrough_rate,color=['#4775AB']*2+['#167B69']*2+['#A96916']*3,height=.64)
    for i,row in sig.iterrows():ax.text(row.breakthrough_rate+.004,i,f'{row.breakthrough_rate:.2%}  ({row.future_breakthroughs}/{row.n})',va='center',fontsize=11)
    ax.set(yticks=y,yticklabels=names,xlim=(0,.29),xlabel='未来D8-D28突破比例',title='首周可见性与改善趋势对应更高突破比例');ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='x',alpha=.18);fig.tight_layout()
    save(fig,'fig06_early_signals','首周信号的样本内关联','开发期6647个ID；337突破、6310未突破',sig,'results/paths/development_early_signal_rates.csv',
         '不同维度可以重叠，不能相加；开发期描述关联，不是独立预测验证。零趋势按1e-12容差处理。')

    r=read(A/'recall_by_profile_and_period.csv').rename(columns={'recall_Wilson95_low':'CI95_low','recall_Wilson95_high':'CI95_high'})
    fig,ax=plt.subplots(figsize=(10.8,5.2))
    for j,split in enumerate(['D','E']):
        g=r[r.split.eq(split)].sort_values('cluster');x=np.arange(3)+(j-.5)*.26
        ax.errorbar(x,g.recall,yerr=np.maximum(0,np.array([g.recall-g.CI95_low,g.CI95_high-g.recall])),fmt=['o','s'][j],capsize=5,ms=8,color=['#4775AB','#167B69'][j],label=PERIOD[split])
        for xx,row in zip(x,g.itertuples()):ax.text(xx,min(1.08,row.CI95_high+.055),f'{row.TP}/{row.n}',ha='center',fontsize=11)
    ax.set(xticks=range(3),xticklabels=[NAMES[c] for c in [1,2,3]],ylabel='召回率 TP/(TP+FN)',title='同样是突破，模型找回比例存在差异',ylim=(-.04,1.17))
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left');fig.tight_layout()
    save(fig,'fig07_recall_by_profile','分画像召回率及Wilson95%区间','103个评估期实际突破ID；TP与FN全部纳入',r,'results/linkage/recall_by_profile_and_period.csv',
         '特殊组仅2个和1个ID；类型差异混合突破时点和首周特征，不能解释为独立识别持续性。')

    r=read(P/'recall_by_breakthrough_week.csv');order=['D8-D14','D15-D21','D22-D28']
    fig,ax=plt.subplots(figsize=(10.8,5.1))
    for j,split in enumerate(['D','E']):
        g=r[r.split.eq(split)].set_index('breakthrough_week').loc[order];x=np.arange(3)+(j-.5)*.32
        ax.bar(x,g.recall,width=.29,color=['#4775AB','#167B69'][j],alpha=.88,label=PERIOD[split])
        ax.errorbar(x,g.recall,yerr=np.maximum(0,np.array([g.recall-g.CI95_low,g.CI95_high-g.recall])),fmt='none',ecolor='#45545E',capsize=4)
        for xx,row in zip(x,g.itertuples()):ax.text(xx,row.recall+.025,f'{row.TP}/{row.n}',ha='center',fontsize=11)
    ax.set(xticks=range(3),xticklabels=order,ylabel='召回率',title='较晚突破者更容易被漏报',ylim=(0,1.13))
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.18);ax.legend(loc='upper right');fig.tight_layout()
    save(fig,'fig08_recall_by_timing','按真实突破周次比较召回率','103个评估期实际突破ID',r,'results/paths/recall_by_breakthrough_week.csv',
         '误差线为Wilson95%区间；真实突破时点在预测时未知，该图为事后诊断。')

    linked=read(A/'all_1650_predictions_with_part3.csv');g=linked[linked.split.eq('E')&linked.cluster.eq(3)].copy()
    fig,axes=plt.subplots(1,2,figsize=(11,4.9))
    for ax,col,title in [(axes[0],'day7_rank','D7排名：找回者位置通常更靠前'),(axes[1],'rank_speed','首周改善速度：两组仍有重叠')]:
        vals=[g.loc[g.outcome.eq(o),col].dropna().to_numpy() for o in ['TP','FN']]
        boxes=ax.boxplot(vals,tick_labels=[f'TP（有效n={len(vals[0])}）',f'FN（有效n={len(vals[1])}）'],patch_artist=True,showfliers=False)
        for patch,color in zip(boxes['boxes'],['#B8D8CF','#DCC49C']):patch.set_facecolor(color)
        for j,v in enumerate(vals,1):ax.scatter(j+np.linspace(-.09,.09,len(v)),v,s=25,alpha=.65,color=['#167B69','#A96916'][j-1])
        ax.set_title(title,fontsize=14);ax.grid(axis='y',alpha=.16)
    axes[0].set_ylabel('榜单排名');axes[0].invert_yaxis();axes[1].set_ylabel('名/天，正值表示改善');fig.tight_layout()
    save(fig,'fig09_TP_FN_early','持续型内部的首周TP/FN差异','2025-2026年持续型：TP17、FN15；按变量保留有效样本',g[['track_id','outcome','day7_rank','rank_speed']],
         'results/linkage/all_1650_predictions_with_part3.csv','这些特征是既有模型输入；差异可解释当前决策，不是独立重要性、因果或新增预测增益。')

    d=read(P/'exploratory_delayed_breakthrough_summary.csv')
    fig,ax=plt.subplots(figsize=(10.8,4.9))
    for j,split in enumerate(['D','E']):
        g=d[d.split.eq(split)].set_index('official_outcome').loc[['FP','TN']];x=np.arange(2)+(j-.5)*.32
        ax.bar(x,g.delayed_rate_complete_only,width=.29,color=['#4775AB','#167B69'][j],label=PERIOD[split])
        ax.errorbar(x,g.delayed_rate_complete_only,yerr=np.maximum(0,np.array([g.delayed_rate_complete_only-g.CI95_low,g.CI95_high-g.delayed_rate_complete_only])),fmt='none',ecolor='#45545E',capsize=4)
        for xx,row in zip(x,g.itertuples()):ax.text(xx,row.delayed_rate_complete_only+.008,f'{row.delayed_top50_n}/{row.complete_followup_n}',ha='center',fontsize=11)
    ax.set(xticks=range(2),xticklabels=['原误报FP','原正确不报警TN'],ylabel='完整随访者的后来突破比例',title='少数原误报在D29-D56才突破',ylim=(0,.35));ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y',alpha=.18);ax.legend();fig.tight_layout()
    save(fig,'fig10_delayed_followup','探索性D29-D56额外随访','原y=0评估ID；仅完整随访者进入比例分母',d,'results/paths/exploratory_delayed_breakthrough_summary.csv',
         'Wilson95%区间；53个FP中48个完整、5个未知，完整者5个后来突破。主标签和FP身份不变。')

    corr=pd.read_csv(C/'correlation_spearman.csv',index_col=0);short=['突破时点','连续比例','突破深度','脱榜比例']
    fig,ax=plt.subplots(figsize=(7.6,5.2));im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set(xticks=range(4),xticklabels=short,yticks=range(4),yticklabels=short,title='四指标的开发期Spearman相关')
    for i in range(4):
        for j in range(4):ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.65 else '#162A3D',fontsize=14)
    fig.colorbar(im,ax=ax,fraction=.045,pad=.04);fig.tight_layout()
    save(fig,'fig11_metric_correlation','四项指标的相关性','337个开发期实际突破ID',corr.reset_index(),'results/clustering/correlation_spearman.csv',
         '相关性用于检查信息重叠；未达到复核线不代表独立，更不证明四指标最优。')
    pd.DataFrame(index).to_csv(OUT/'figure_index.csv',index=False,encoding='utf-8-sig')
    print(f'Exported {len(index)} figures: PNG, SVG, plotted data and captions.')

if __name__=='__main__':main()
