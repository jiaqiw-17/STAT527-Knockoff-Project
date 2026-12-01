"""Create three report figures from completed RQ1 results.
Run: python plot_rq1_report.py --results results_rq1 --output figures_rq1_report
No models are refitted. Requires numpy and matplotlib.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCENARIOS=['gaussian','t_df_3','t_df_5','t_df_10','hetero_h_0.5','hetero_h_1']
LABELS=['Gaussian','t (3)','t (5)','t (10)','Hetero\nh=0.5','Hetero\nh=1']
PROFILES=['weak_heavy','balanced','strong_heavy']
TITLES=['More weak signals','Balanced signals','More strong signals']
COLORS=['#0072B2','#D55E00','#009E73']
MARKERS=['o','s','^']

def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))

def save(fig,out,name):
 for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=220)
 plt.close(fig)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--results',type=Path,default=Path('results_rq1'))
 p.add_argument('--output',type=Path,default=Path('figures_rq1_report'))
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 rows=read(a.results/'rq1_summary.csv')
 if len({(r['k'],r['q']) for r in rows})!=1:raise ValueError('Use one k and q per report.')
 rhos=sorted({float(r['rho']) for r in rows});counts=sorted({int(r['s']) for r in rows})
 q=float(rows[0]['q'])
 lookup={(float(r['rho']),r['profile'],int(r['s']),r['scenario']):r for r in rows}
 # Paired differences preserve dependence between error scenarios in a replicate.
 differences={}
 for path in sorted(a.results.glob('rho_*/replicate_*.csv')):
  rr=read(path)
  bases={(r['s'],r['profile']):r for r in rr if r['scenario']=='gaussian'}
  for r in rr:
   if r['scenario']=='gaussian':continue
   base=bases[(r['s'],r['profile'])]
   key=(float(r['rho']),r['profile'],int(r['s']),r['scenario'])
   differences.setdefault(key,[]).append(100*(float(r['tpr'])-float(base['tpr'])))
 if not differences:raise ValueError('Replicate CSVs are required for paired MCSE.')
 delta={}
 for key,values in differences.items():
  x=np.asarray(values);expected=int(lookup[key]['B'])
  if len(x)!=expected:raise ValueError(f'Incomplete replicate files: {key}')
  delta[key]=(x.mean(),x.std(ddof=1)/np.sqrt(len(x)))
 with (a.output/'paired_power_changes.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['rho','profile','s','scenario','change_percentage_points','MCSE_percentage_points'])
  for key,(mean,se) in sorted(delta.items()):w.writerow([*key,mean,se])
 # Figure 1: absolute empirical FDR, with slightly offset points.
 # Figure 2: paired power differences in percentage points.
 for kind in ['fdr','power_change']:
  change=kind=='power_change';labels=LABELS[1:] if change else LABELS
  scenarios=SCENARIOS[1:] if change else SCENARIOS
  fig,axes=plt.subplots(len(rhos),3,figsize=(16,9.5),squeeze=False,sharex=True,sharey=True)
  for i,rho in enumerate(rhos):
   for j,(profile,title) in enumerate(zip(PROFILES,TITLES)):
    ax=axes[i,j]
    for index,(s,color,marker) in enumerate(zip(counts,COLORS,MARKERS)):
     if change:
      values=[delta[(rho,profile,s,sc)] for sc in scenarios]
     else:
      values=[(float(lookup[(rho,profile,s,sc)]['FDR']),float(lookup[(rho,profile,s,sc)]['FDR_MCSE'])) for sc in scenarios]
     y=np.array([v[0] for v in values]);se=np.array([v[1] for v in values])
     ax.errorbar(np.arange(len(scenarios))+(index-1)*.19,y,yerr=1.96*se,fmt=marker,color=color,ms=6,capsize=3,label=f's = {s}')
    ax.axhline(0 if change else q,color='#555555',ls='--',lw=1.3,label='No change' if change else f'Target q = {q:g}')
    ax.set_title(f'{title} | rho = {rho:g}',fontsize=12)
    ax.set_xticks(range(len(labels)),labels,rotation=20,ha='right')
    ax.grid(axis='y',alpha=.2)
    if j==0:ax.set_ylabel('Power change (percentage points)' if change else 'Empirical FDR')
    if i==len(rhos)-1:ax.set_xlabel('Error setting')
  if not change:axes[0,0].set_ylim(0,max(.115,max(float(r['FDR'])+1.96*float(r['FDR_MCSE']) for r in rows)*1.05))
  handles,legend=axes[0,0].get_legend_handles_labels()
  fig.legend(handles,legend,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.01))
  fig.suptitle(('Power change relative to Gaussian' if change else 'Empirical FDR across error settings')+'\nBars: +/- 1.96 Monte Carlo standard errors'+(' of paired differences' if change else ''),fontsize=16)
  fig.tight_layout(rect=(0,.09,1,.91))
  save(fig,a.output,'figure_2_power_change' if change else 'figure_1_fdr')
 # Figure 3: common color scale, annotated absolute power values.
 fig,axes=plt.subplots(len(rhos),3,figsize=(15,10),squeeze=False,sharey=True)
 for i,rho in enumerate(rhos):
  for j,(profile,title) in enumerate(zip(PROFILES,TITLES)):
   ax=axes[i,j]
   data=np.array([[float(lookup[(rho,profile,s,sc)]['Power']) for s in counts] for sc in SCENARIOS])
   im=ax.imshow(data,vmin=0,vmax=1,cmap='Blues',aspect='auto')
   for ii in range(6):
    for jj in range(len(counts)):ax.text(jj,ii,f'{data[ii,jj]:.3f}',ha='center',va='center',fontsize=12,color='white' if data[ii,jj]>.57 else 'black')
   ax.set_title(f'{title} | rho = {rho:g}',fontsize=12)
   ax.set_xticks(range(len(counts)),[f's = {s}' for s in counts])
   ax.set_yticks(range(6),['Gaussian','t (df=3)','t (df=5)','t (df=10)','Hetero h=0.5','Hetero h=1'])
   ax.set_xticks(np.arange(-.5,len(counts),1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True)
   ax.grid(which='minor',color='white',lw=2);ax.tick_params(which='minor',bottom=False,left=False)
 fig.subplots_adjust(left=.13,right=.90,top=.87,bottom=.06,wspace=.12,hspace=.28)
 cax=fig.add_axes([.92,.06,.017,.81]);fig.colorbar(im,cax=cax,label='Power')
 fig.suptitle('Absolute power across all configurations\nCell values: mean true-positive proportion over 1,000 replicates',fontsize=16,y=.97)
 save(fig,a.output,'figure_3_power_heatmap')
 print(f'Created three figures (PNG/PDF) and paired differences in {a.output.resolve()}')
if __name__=='__main__':main()
