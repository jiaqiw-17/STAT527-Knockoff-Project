"""RQ2: describe where true signals are lost using saved RQ1 selections.
Run: python analyze_rq2.py --results results_rq1 --output results_rq2
Requires numpy; no LASSO/knockoff models are refitted.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

KEYS=['rho','s','profile','scenario','k','q']
SCENARIOS=['gaussian','t_df_3','t_df_5','t_df_10','hetero_h_0.5','hetero_h_1']
LABELS=['Gaussian','t (3)','t (5)','t (10)','Hetero\nh=0.5','Hetero\nh=1']
PROFILES=['weak_heavy','balanced','strong_heavy']
TITLES=['More weak signals','Balanced signals','More strong signals']

def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(values):
 x=np.asarray(values,dtype=float)
 return float(x.mean()),float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else float('nan')
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--results',type=Path,default=Path('results_rq1'))
 p.add_argument('--output',type=Path,default=Path('results_rq2'))
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 rows=[];seen=set()
 for path in sorted(a.results.glob('rho_*/replicate_*.csv')):
  for r in read(path):
   key=tuple(r[c] for c in KEYS)+ (r['replicate'],)
   if key in seen:raise ValueError(f'Duplicate observation: {key}')
   seen.add(key)
   s=int(r['s']);screened=int(r['screened_true']);tp=int(r['true_positives'])
   if not 0<=tp<=screened<=s:raise ValueError(f'Invalid signal counts: {key}')
   # Confirm nesting from the original predictor indices as well.
   if not set(json.loads(r['selected_columns']))<=set(json.loads(r['screened_columns'])):raise ValueError('Selection not nested in screen.')
   sl=(s-screened)/s;kl=(screened-tp)/s;tpr=tp/s
   np.testing.assert_allclose([sl,kl,tpr],[float(r['screen_loss']),float(r['knockoff_loss']),float(r['tpr'])],atol=1e-12)
   np.testing.assert_allclose(sl+kl+tpr,1,atol=1e-12)
   rows.append({**{c:r[c] for c in KEYS},'replicate':int(r['replicate']),
    'screened_columns':r['screened_columns'],
    'screened_true':screened,'true_positives':tp,'screen_missed':s-screened,'knockoff_missed':screened-tp,
    'screen_loss':sl,'knockoff_loss':kl,'total_loss':sl+kl,'Power':tpr,
    # Undefined if no true signals survive screening: never replace by zero.
    'retained_signal_recovery':tp/screened if screened else ''})
 if not rows:raise FileNotFoundError('No completed RQ1 replicate CSVs found.')
 if len({(r['k'],r['q']) for r in rows})!=1:raise ValueError('Use one k and q per analysis.')
 expected={tuple(r[c] for c in KEYS):int(r['B']) for r in read(a.results/'rq1_summary.csv')}
 groups=defaultdict(list)
 for r in rows:groups[tuple(r[c] for c in KEYS)].append(r)
 if set(groups)!=set(expected):raise ValueError('Replicate configurations do not match RQ1 summary.')
 summaries=[]
 for key,rr in sorted(groups.items()):
  if len(rr)!=expected[key]:raise ValueError(f'Incomplete configuration: {key}')
  result=dict(zip(KEYS,key));result['B']=len(rr)
  for metric in ['screen_loss','knockoff_loss','total_loss','Power','screen_missed','knockoff_missed']:
   result[metric],result[metric+'_MCSE']=stats([r[metric] for r in rr])
  valid=[r['retained_signal_recovery'] for r in rr if r['retained_signal_recovery']!='']
  result['retained_signal_recovery_B']=len(valid)
  result['retained_signal_recovery'],result['retained_signal_recovery_MCSE']=stats(valid) if valid else ('','')
  summaries.append(result)
 # Changes are computed WITHIN replicate; stage losses share the denominator s.
 bases={(r['rho'],r['s'],r['profile'],r['replicate']):r for r in rows if r['scenario']=='gaussian'}
 paired=defaultdict(list)
 for r in rows:
  if r['scenario']=='gaussian':continue
  b=bases[(r['rho'],r['s'],r['profile'],r['replicate'])]
  diff={m:100*(r[m]-b[m]) for m in ['screen_loss','knockoff_loss','total_loss','Power']}
  np.testing.assert_allclose(diff['screen_loss']+diff['knockoff_loss'],-diff['Power'],atol=1e-10)
  paired[tuple(r[c] for c in KEYS)].append(diff)
 changes=[]
 for key,rr in sorted(paired.items()):
  out=dict(zip(KEYS,key));out['B']=len(rr)
  for metric in ['screen_loss','knockoff_loss','total_loss','Power']:
   out['delta_'+metric+'_pp'],out['delta_'+metric+'_MCSE_pp']=stats([r[metric] for r in rr])
  changes.append(out)
 # Screening diagnostics: match the SAME replicate, rho, s, and profile.
 # Mean differences can be near zero even when variable memberships change.
 diagnostics=defaultdict(list)
 diagnostic_replicates=[]
 for r in rows:
  b=bases[(r['rho'],r['s'],r['profile'],r['replicate'])]
  current=set(json.loads(r['screened_columns']))
  baseline=set(json.loads(b['screened_columns']))
  k=int(r['k'])
  if len(current)!=k or len(baseline)!=k:raise ValueError('Screening sets must each have k distinct indices.')
  mismatch=1-len(current & baseline)/k
  diff=100*(r['screen_loss']-b['screen_loss'])
  key=tuple(r[c] for c in KEYS)
  ko_diff=100*(r['knockoff_loss']-b['knockoff_loss'])
  diagnostics[key].append((diff,100*mismatch,ko_diff))
  diagnostic_replicates.append({**dict(zip(KEYS,key)),'replicate':r['replicate'],
   'screen_loss_change_pp':diff,'screen_membership_change_pct':100*mismatch,
   'knockoff_loss_change_pp':ko_diff})
 diagnostic_summary=[]
 for key,values in sorted(diagnostics.items()):
  z=np.asarray(values);out=dict(zip(KEYS,key));out['B']=len(z)
  out['screen_loss_change_pp'],out['screen_loss_change_MCSE_pp']=stats(z[:,0])
  out['screen_membership_change_pct'],out['screen_membership_change_MCSE_pct']=stats(z[:,1])
  out['knockoff_loss_change_pp'],out['knockoff_loss_change_MCSE_pp']=stats(z[:,2])
  # Opposite changes can cancel in the signed mean; report these diagnostics too.
  out['fraction_more_true_signals_missed']=float(np.mean(z[:,0]>1e-10))
  out['fraction_fewer_true_signals_missed']=float(np.mean(z[:,0]<-1e-10))
  out['fraction_same_true_signal_count']=float(np.mean(np.abs(z[:,0])<=1e-10))
  out['fraction_identical_screened_sets']=float(np.mean(np.abs(z[:,1])<=1e-10))
  diagnostic_summary.append(out)
 write(a.output/'rq2_screening_diagnostics.csv',diagnostic_summary)
 write(a.output/'rq2_screening_diagnostics_replicates.csv',diagnostic_replicates)
 write(a.output/'rq2_replicates.csv',rows)
 write(a.output/'rq2_summary.csv',summaries)
 write(a.output/'rq2_paired_changes.csv',changes)
 print(f'Validated {len(rows):,} observations across {len(summaries)} configurations.')
 print('Identity verified: Power + screening loss + knockoff-stage loss = 1.')
 print(f'Five CSV result files saved to {a.output.resolve()}')

if __name__=='__main__':main()
