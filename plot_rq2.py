"""RQ2 stacked bars: compare the two stages within each configuration.
Run: python plot_rq2.py --results results_rq2 --output figures_rq2
"""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--results',type=Path,default=Path('results_rq2'))
 p.add_argument('--output',type=Path,default=Path('figures_rq2'))
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 with (a.results/'rq2_summary.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 if len({(r['k'],r['q']) for r in rows})!=1:raise ValueError('Use one k and q per plot.')
 scenarios=['gaussian','t_df_3','t_df_5','t_df_10','hetero_h_0.5','hetero_h_1']
 labels=['Gaussian','t (3)','t (5)','t (10)','Hetero\nh=0.5','Hetero\nh=1']
 profiles=['weak_heavy','balanced','strong_heavy'];titles=['More weak signals','Balanced signals','More strong signals']
 for rho in sorted({float(r['rho']) for r in rows}):
  fig,axes=plt.subplots(3,3,figsize=(15,11),sharex=True,sharey=True)
  for i,s in enumerate(sorted({int(r['s']) for r in rows})):
   for j,(profile,title) in enumerate(zip(profiles,titles)):
    ax=axes[i,j]
    lookup={r['scenario']:r for r in rows if float(r['rho'])==rho and int(r['s'])==s and r['profile']==profile}
    screen=np.array([100*float(lookup[sc]['screen_loss']) for sc in scenarios])
    ko=np.array([100*float(lookup[sc]['knockoff_loss']) for sc in scenarios])
    power=np.array([100*float(lookup[sc]['Power']) for sc in scenarios])
    np.testing.assert_allclose(screen+ko+power,100,atol=1e-9)
    ax.bar(range(6),screen,width=.68,color='#56B4E9',edgecolor='white',linewidth=.5)
    ax.bar(range(6),ko,bottom=screen,width=.68,color='#D55E00',edgecolor='white',linewidth=.5)
    ax.set_title(f's = {s} | {title}',fontsize=12)
    ax.set_xticks(range(6),labels,rotation=25,ha='right')
    ax.set_ylim(0,100);ax.set_yticks(range(0,101,20));ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    if j==0:ax.set_ylabel('True signals missed (%)')
  fig.legend(handles=[Patch(facecolor='#56B4E9',label='Missed during screening'),Patch(facecolor='#D55E00',label='Passed screening, missed by knockoff+')],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.01))
  fig.suptitle(f'Where are true signals lost? | rho = {rho:g}\nBoth segments use all true signals as the denominator; total height = 100% - power',fontsize=16)
  fig.tight_layout(rect=(0,.07,1,.92))
  for ext in ['png','pdf']:fig.savefig(a.output/f'rq2_stage_losses_rho_{rho:g}.{ext}',dpi=200)
  plt.close(fig)
 # All six error settings, compared with the matching Gaussian result.
 diagnostic_path=a.results/'rq2_screening_diagnostics.csv'
 if not diagnostic_path.exists():raise FileNotFoundError('Run updated analyze_rq2.py first.')
 with diagnostic_path.open(newline='') as f:diag=list(csv.DictReader(f))
 counts=sorted({int(r['s']) for r in rows})
 lookup_diag={(float(r['rho']),int(r['s']),r['profile'],r['scenario']):r for r in diag}
 expected={(float(r['rho']),int(r['s']),r['profile'],sc) for r in rows for sc in scenarios}
 if not expected<=set(lookup_diag):raise ValueError('Diagnostics do not cover all six errors. Rerun updated analyze_rq2.py.')
 for metric,error,title,ylabel,name in [
  ('screen_loss_change_pp','screen_loss_change_MCSE_pp','Change in screening loss','Change in screening loss (percentage points)','rq2_screening_loss_change'),
  ('knockoff_loss_change_pp','knockoff_loss_change_MCSE_pp','Change in knockoff-stage loss','Change in knockoff-stage loss (percentage points)','rq2_knockoff_loss_change'),
  ('screen_membership_change_pct','screen_membership_change_MCSE_pct','Change in screened-set membership','Retained variables differing from Gaussian (%)','rq2_screening_membership_change')]:
  rhos=sorted({float(r['rho']) for r in diag})
  fig,axes=plt.subplots(len(rhos),3,figsize=(16,9.5),squeeze=False,sharex=True,sharey=True)
  for i,rho in enumerate(rhos):
   for j,(profile,profile_title) in enumerate(zip(profiles,titles)):
    ax=axes[i,j]
    for index,(s,color,marker) in enumerate(zip(counts,['#0072B2','#D55E00','#009E73'],['o','s','^'])):
     rr=[lookup_diag[(rho,s,profile,sc)] for sc in scenarios]
     ax.errorbar(np.arange(len(scenarios))+(index-1)*.19,[float(r[metric]) for r in rr],yerr=[1.96*float(r[error]) for r in rr],fmt=marker,color=color,capsize=3,ms=6,label=f's = {s}')
    ax.set_title(f'{profile_title} | rho = {rho:g}',fontsize=12)
    ax.set_xticks(range(6),labels,rotation=20,ha='right')
    ax.axhline(0,color='gray',ls='--',lw=1);ax.grid(axis='y',alpha=.2)
    if j==0:ax.set_ylabel(ylabel)
    if i==len(rhos)-1:ax.set_xlabel('Error setting')
  if metric!='screen_membership_change_pct':
   bound=max(abs(float(r[m]))+1.96*float(r[e]) for r in diag for m,e in [('screen_loss_change_pp','screen_loss_change_MCSE_pp'),('knockoff_loss_change_pp','knockoff_loss_change_MCSE_pp')])
   axes[0,0].set_ylim(-bound*1.1,bound*1.1)
  if metric=='screen_membership_change_pct':axes[0,0].set_ylim(0,min(100,max(float(r[metric])+1.96*float(r[error]) for r in diag)*1.1))
  handles,legend=axes[0,0].get_legend_handles_labels()
  fig.legend(handles,legend,loc='lower center',ncol=3,frameon=False)
  fig.suptitle(title+' across all six error settings\nCompared with matching Gaussian baseline; bars: +/- 1.96 MCSE',fontsize=16)
  fig.tight_layout(rect=(0,.07,1,.91))
  for ext in ['png','pdf']:fig.savefig(a.output/f'{name}.{ext}',dpi=200)
  plt.close(fig)
 print(f'Stacked stage-loss and screening diagnostic figures saved to {a.output.resolve()}')
if __name__=='__main__':main()
