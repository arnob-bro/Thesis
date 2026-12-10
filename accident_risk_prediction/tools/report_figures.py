"""Figures for docs/evaluation_report.md (written to docs/figures/).

    python tools/report_figures.py

Reads runs/{full,graph_only,no_scene}/fold*_seed*/ and runs/baselines_tuned/.
Run tools.tune_thresholds and run_baselines --tune first.
"""
import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999999',
  'axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'axes.axisbelow':True,'savefig.dpi':300})
BLUE,ORANGE,AQUA,GRAY,TXT='#257de0','#f47230','#00b894','#9c9c9c','#191919'
OUT='docs/figures/'
# 1. recall vs false alarms
def sweep(exp):
    rec,fa=[],[]
    for f in sorted(glob.glob(f'runs/{exp}/fold*_seed*/anticipation_test.json')):
        s=json.load(open(f))['sweep']; rec.append([p['event_recall'] for p in s]); fa.append([p['false_alarms_per_min'] for p in s])
    th=[p['threshold'] for p in s]; return np.array(th),np.mean(rec,0),np.mean(fa,0)
fig,ax=plt.subplots(figsize=(5.2,3.4))
th,r,fa=sweep('full')
ax.plot(fa,r,color=BLUE,lw=2,marker='o',ms=3.5,label='Full model (threshold sweep 0.05–0.95)')
for t,lab,off in [(0.05,'0.05',(-44,-2)),(0.5,'0.5',(8,-8)),(0.95,'0.95',(8,6))]:
    i=int(np.argmin(abs(th-t))); ax.annotate(f't = {lab}',(fa[i],r[i]),textcoords='offset points',xytext=off,fontsize=7.5,color='#666666')
M=[json.load(open(x)) for x in glob.glob('runs/full/fold*_seed*/metrics_test_tuned.json')]
ax.scatter(np.mean([m['false_alarms_per_min'] for m in M]),np.mean([m['event_recall'] for m in M]),s=70,color=BLUE,edgecolor='white',lw=1.5,zorder=5,marker='D',label='Full model, tuned operating point')
A=pd.concat([pd.read_csv('runs/baselines_tuned/anticipation.csv')]+[pd.read_csv(f'runs/baselines_tuned/seed{s}/anticipation.csv') for s in (1,2)])
for b,mk,lab in [('tau_fixed','s','Looming rule, fixed thresholds'),('tau_tuned','^','Looming rule, tuned thresholds')]:
    g=A[A.baseline==b]; ax.scatter(g.false_alarms_per_min.mean(),g.event_recall.mean(),s=60,color=ORANGE,marker=mk,edgecolor='white',lw=1.5,zorder=5,label=lab)
ax.text(17,0.86,'looming rule',ha='center',fontsize=7.5,color='#666666')
fig.text(0.01,0.01,'False alarms = alarm onsets. Below t ≈ 0.15 the alarm stays on for long stretches, so fewer onsets are counted.',fontsize=6.3,color='#666666')
ax.set_xlabel('False alarms per minute of safe riding'); ax.set_ylabel('Event recall (share of events warned)')
ax.set_xlim(0,19); ax.set_ylim(0,1.02)
ax.set_title('Event recall vs false alarms (test, mean of 15 runs)',fontsize=9.5,color=TXT,loc='left')
ax.legend(frameon=False,fontsize=7.5,loc='lower right')
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(OUT+'fig_recall_vs_false_alarms.png'); plt.close()
# 2. macro-F1 and AUC bars
rows=[]
for e,lab in [('full','Full model'),('graph_only','Graph only'),('no_scene','No scene (ViT)')]:
    M=[json.load(open(x)) for x in glob.glob(f'runs/{e}/fold*_seed*/metrics_test_tuned.json')]
    rows.append((lab,'model',np.mean([m['f1'] for m in M]),np.std([m['f1'] for m in M]),np.mean([m['roc_auc'] for m in M]),np.std([m['roc_auc'] for m in M])))
B=pd.concat([pd.read_csv('runs/baselines_tuned/results.csv')]+[pd.read_csv(f'runs/baselines_tuned/seed{s}/results.csv') for s in (1,2)])
names={'handcrafted':'Handcrafted (GBM)','vit_gru':'ViT + GRU','tau_tuned':'Looming, tuned','tau_fixed':'Looming, fixed','vit_logreg':'ViT + log. reg.'}
for b in names: g=B[B.baseline==b]; rows.append((names[b],'baseline',g.f1.mean(),g.f1.std(ddof=0),g.roc_auc.mean(),g.roc_auc.std(ddof=0)))
fig,axs=plt.subplots(1,2,figsize=(6.6,3.2),sharey=True)
y=np.arange(len(rows))[::-1]
for ax,(i,title,lo) in zip(axs,[(2,'Macro-F1',0.3),(4,'ROC-AUC (macro, one-vs-rest)',0.5)]):
    for yy,row in zip(y,rows):
        c=BLUE if row[1]=='model' else GRAY
        ax.barh(yy,row[i]-lo,left=lo,height=0.62,color=c,xerr=row[i+1],error_kw=dict(ecolor='#444444',lw=0.8,capsize=2))
        ax.text(row[i]+row[i+1]+0.004,yy,f'{row[i]:.3f}',va='center',fontsize=7.5,color=TXT)
    ax.set_title(title,fontsize=9,color=TXT,loc='left'); ax.grid(axis='y',visible=False)
axs[0].set_xlim(0.3,0.52); axs[1].set_xlim(0.5,0.72)
axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows])
fig.text(0.01,0.01,'Mean ± std over 5 folds × 3 seeds, thresholds chosen on validation. Blue = proposed model and ablations,\ngray = baselines. Axes do not start at 0.',fontsize=6.5,color='#666666')
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(OUT+'fig_f1_auc_comparison.png'); plt.close()
# 3. confusion matrices (row normalised) before / after tuning
def cm(name):
    return np.sum([json.load(open(x))['confusion_matrix'] for x in glob.glob(f'runs/full/fold*_seed*/{name}')],0)
fig,axs=plt.subplots(1,2,figsize=(6.4,2.9))
cls=['safe','caution','danger']
from matplotlib.colors import LinearSegmentedColormap
cmap=LinearSegmentedColormap.from_list('b',['#f4f8fd',BLUE,'#0d3f7a'])
for ax,(f,t) in zip(axs,[('metrics_test.json','Default rule (P ≥ 0.5)'),('metrics_test_tuned.json','Thresholds tuned on validation')]):
    c=cm(f); n=c/c.sum(1,keepdims=True)
    ax.imshow(n,cmap=cmap,vmin=0,vmax=1); ax.grid(False)
    for i in range(3):
        for j in range(3): ax.text(j,i,f'{n[i,j]:.2f}\n({c[i,j]})',ha='center',va='center',fontsize=7.5,color='white' if n[i,j]>0.5 else TXT)
    ax.set_xticks(range(3)); ax.set_xticklabels(cls); ax.set_yticks(range(3)); ax.set_yticklabels(cls)
    ax.set_xlabel('Predicted'); ax.set_title(t,fontsize=9,color=TXT,loc='left')
    for s in ax.spines.values(): s.set_visible(False)
axs[0].set_ylabel('True')
fig.text(0.01,0.01,'Full model, test windows pooled over 5 folds × 3 seeds. Cells: share of the true class (count).',fontsize=6.5,color='#666666')
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(OUT+'fig_confusion_full.png'); plt.close()
#print(dict(zip(th.round(2),zip(r.round(3),fa.round(2)))))
