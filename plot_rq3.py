"""Plot completed RQ3 summaries; never fit models here.
python plot_rq3.py --results results_rq3 --output figures_rq3
"""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS=['unadjusted','estimated','oracle']
NAMES=['Unadjusted','Estimated rescaling','Oracle rescaling']
COLORS=['#333333','#0072B2','#D55E00']
MARKERS=['o','s','^']
PROFILES=['weak_heavy','balanced','strong_heavy']
TITLES=['More weak signals','Balanced signals','More strong signals']
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--results',type=Path,default=Path('results_rq3'));p.add_argument('--output',type=Path,default=Path('figures_rq3'))
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 summary=read(a.results/'rq3_summary.csv');paired=read(a.results/'rq3_paired_changes.csv')
 if len({(r['k'],r['q']) for r in summary})!=1:raise ValueError('Plot one k and q at a time.')
 rhos=sorted({float(r['rho']) for r in summary});counts=sorted({int(r['s']) for r in summary})
 for scenario in sorted({r['scenario'] for r in summary}):
  for metric,change in [('FDR',False),('Power',False),('Power',True)]:
   source=paired if change else summary
   lookup={(float(r['rho']),int(r['s']),r['profile'],r['method']):r for r in source if r['scenario']==scenario}
   fig,axes=plt.subplots(len(rhos),3,figsize=(15,8.5),sharex=True,sharey=True,squeeze=False)
   for i,rho in enumerate(rhos):
    for j,(profile,title) in enumerate(zip(PROFILES,TITLES)):
     ax=axes[i,j]
     for index,(method,name,color,marker) in enumerate(zip(METHODS,NAMES,COLORS,MARKERS)):
      if change and method=='unadjusted':continue
      rr=[lookup[(rho,s,profile,method)] for s in counts]
      field='delta_'+metric+'_pp' if change else metric
      error='delta_'+metric+'_MCSE_pp' if change else metric+'_MCSE'
      values=[float(r[field]) for r in rr];se=[1.96*float(r[error]) for r in rr]
      # Small offsets keep method-specific uncertainty bars distinguishable.
      ax.errorbar(np.arange(len(counts))+(index-1)*.12,values,yerr=se,fmt=marker,color=color,capsize=3,label=name)
     if change:ax.axhline(0,color='gray',ls='--',lw=1)
     elif metric=='FDR':ax.axhline(float(summary[0]['q']),color='gray',ls='--',lw=1)
     ax.set_title(f'{title} | rho = {rho:g}')
     ax.set_xticks(range(len(counts)),[str(s) for s in counts]);ax.grid(axis='y',alpha=.2)
     if j==0:ax.set_ylabel('Power change (percentage points)' if change else metric)
     if i==len(rhos)-1:ax.set_xlabel('Number of true signals (s)')
   if not change:
    if metric=='Power':axes[0,0].set_ylim(0,1.05)
    else:axes[0,0].set_ylim(0,max(.12,max(float(r['FDR'])+1.96*float(r['FDR_MCSE']) for r in summary)*1.1))
   handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
   bvals=sorted({int(r['B']) for r in summary if r['scenario']==scenario})
   fig.suptitle(('Power change relative to unadjusted' if change else metric)+f' | {scenario.replace("hetero_h_","h = ")} | B = {bvals}\nBars: +/- 1.96 MCSE'+(' of paired differences' if change else ''),fontsize=15)
   fig.tight_layout(rect=(0,.07,1,.90))
   name=f'rq3_{metric.lower()}_'+('change_' if change else '')+scenario
   for ext in ['png','pdf']:fig.savefig(a.output/f'{name}.{ext}',dpi=200)
   plt.close(fig)
 print(f'Figures saved to {a.output.resolve()}')
if __name__=='__main__':main()
