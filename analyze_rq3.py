"""RQ3: unadjusted, estimated, and oracle rescaling under Gaussian heteroskedasticity.
Requires analyze_rq1.py alongside this file; reuses its signed LASSO statistic.
python analyze_rq3.py --data simulation_data_main --rq1 results_rq1 --output results_rq3 --limit 1000
Start with --limit 2 --output results_rq3_check to verify your environment.
"""
import argparse,csv,json,warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
import scipy,sklearn
from scipy.linalg import eigh,qr
from scipy.optimize import minimize
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from analyze_rq1 import entry_scores,knockoff_plus

METHODS=['unadjusted','estimated','oracle']
def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))
def save(path,rows):
 temp=path.with_suffix('.tmp')
 with temp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 temp.replace(path)
def stats(x):
 x=np.asarray(x,float);return x.mean(),x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else float('nan')

def estimate_sd(X1,y1,X2,seed,folds):
 """OOF residuals use ONLY screening observations; variance fitting uses X[:,0].
 Each outer training set fits its own scaler and tunes LASSO by internal 3-fold CV.
 Neither held-out responses nor true variances are available to this function.
 """
 residual=np.empty(len(y1))
 outer=KFold(folds,shuffle=True,random_state=seed)
 for train,test in outer.split(X1):
  scaler=StandardScaler().fit(X1[train])
  xt=scaler.transform(X1[train]);xv=scaler.transform(X1[test])
  # Response normalization makes the alpha grid independent of response scale.
  center=y1[train].mean();scale=y1[train].std()
  if scale<=1e-12:raise ValueError('Constant screening training response.')
  cv=KFold(3,shuffle=True,random_state=seed)
  model=LassoCV(alphas=np.logspace(0,-3,30),cv=cv,max_iter=20000,tol=1e-5,n_jobs=1)
  with warnings.catch_warnings():
   warnings.simplefilter('error',ConvergenceWarning)
   model.fit(xt,(y1[train]-center)/scale)
  residual[test]=y1[test]-(center+scale*model.predict(xv))
 # Gaussian variance pseudo-likelihood: mean(log(v)+r^2/v).
 z=np.column_stack([np.ones(len(y1)),X1[:,0]])
 def objective(alpha):
  eta=z@alpha;ratio=residual**2*np.exp(-eta)
  return np.mean(eta+ratio), z.T@(1-ratio)/len(y1)
 start=np.array([np.log(max(np.mean(residual**2),1e-10)),0.])
 bounds=[(-15,15),(-5,5)]
 result=minimize(objective,np.clip(start,[-14,-4],[14,4]),jac=True,method='L-BFGS-B',bounds=bounds,options={'ftol':1e-12,'gtol':1e-7,'maxiter':2000})
 if not result.success:raise RuntimeError('Variance optimization failed: '+result.message)
 if abs(result.x[0])>14.99 or abs(result.x[1])>4.99:raise RuntimeError('Variance fit reached numerical parameter bounds; inspect this replicate.')
 sd=np.exp((result.x[0]+result.x[1]*X2[:,0])/2)
 return sd,result.x

def scaled_selection(X,y,sd,q):
 """Whiten FIRST; project out the transformed intercept 1/sd, then normalize.
 Rebuild fixed-X knockoffs in the orthogonal complement of this nuisance column.
 Projection creates covariance equal to that projection under oracle weights;
 all augmented columns lie in its range, giving the usual score Gram covariance.
 """
 n,k=X.shape
 if n<2*k+1:raise ValueError('Need n >= 2*k+1 with one nuisance intercept.')
 nuisance=1/np.asarray(sd);nuisance=nuisance/np.linalg.norm(nuisance)
 x=X/sd[:,None];y=y/sd
 x=x-nuisance[:,None]*(nuisance@x)[None,:];y=y-nuisance*(nuisance@y)
 norms=np.linalg.norm(x,axis=0)
 if np.min(norms)<1e-12:raise ValueError('Degenerate projected predictor.')
 x=x/norms
 gram=x.T@x;values,vectors=eigh(gram)
 if values[0]<=1e-10:raise ValueError('Rank deficient weighted design.')
 inv=(vectors/values)@vectors.T
 spacing=.99*min(1.,2*values[0])
 val,vec=eigh(2*spacing*np.eye(k)-spacing**2*inv)
 if val[0]<-1e-8:raise ValueError('Invalid knockoff root.')
 root=(vec*np.sqrt(np.maximum(val,0)))@vec.T
 basis,_=qr(np.column_stack([nuisance,x]),mode='full')
 u=basis[:,k+1:2*k+1]
 knock=x@(np.eye(k)-spacing*inv)+u@root
 np.testing.assert_allclose(knock.T@knock,gram,atol=1e-7,rtol=1e-7)
 np.testing.assert_allclose(x.T@knock,gram-spacing*np.eye(k),atol=1e-7,rtol=1e-7)
 np.testing.assert_allclose(nuisance@knock,0,atol=1e-9)
 augmented=np.column_stack([x,knock])
 # entry_scores from RQ1 subtracts the ordinary mean. Avoid that subtraction
 # here: the already projected response need not have zero ordinary mean.
 from sklearn.linear_model import lars_path
 with warnings.catch_warnings():
  warnings.simplefilter('error',ConvergenceWarning)
  alphas,_,coef=lars_path(augmented,y,method='lasso',max_iter=5000,alpha_min=0,return_path=True)
 if alphas[-1]>1e-6*max(1.,alphas[0]):raise RuntimeError('Weighted LASSO path truncated.')
 scores=np.zeros(2*k)
 for j in range(2*k):
  knots=np.flatnonzero(np.abs(coef[j])>1e-10)
  if len(knots):scores[j]=alphas[max(0,knots[0]-1)]
 delta=scores[:k]-scores[k:];w=np.maximum(scores[:k],scores[k:])*np.sign(delta)
 w[np.isclose(scores[:k],scores[k:],atol=1e-12,rtol=1e-10)]=0
 selected,threshold=knockoff_plus(w,q)
 return selected,threshold

def analyze(path,reference,k,q,folds):
 out=[];refs={(int(r['s']),r['profile'],r['scenario']):r for r in read(reference)}
 with np.load(path) as d:
  X=d['X'];i1=d['screen_idx'];i2=d['heldout_idx'];rep=int(d['replicate']);rho=float(d['rho'])
  for cfg,profile in enumerate(d['profile_names']):
   truth=set(np.flatnonzero(d['support'][cfg]).tolist());s=len(truth)
   for scenario_index,scenario_value in enumerate(d['scenario_names']):
    scenario=str(scenario_value)
    if not scenario.startswith('hetero'):continue
    r=refs[(s,str(profile),scenario)]
    if int(r['k'])!=k or float(r['q'])!=q:raise ValueError('RQ1 k/q do not match RQ3.')
    screened=np.array(json.loads(r['screened_columns']),int)
    if len(screened)!=k:raise ValueError('Incorrect screen size.')
    y=d['y'][cfg,scenario_index];true_sd=d['true_sd'][scenario_index,i2]
    estimate,alpha=estimate_sd(X[i1],y[i1],X[i2],527+rep,folds)
    screen_tp=len(set(screened)&truth);screen_loss=(s-screen_tp)/s
    for method in METHODS:
     if method=='unadjusted':
      selected=np.array(json.loads(r['selected_columns']),int);threshold=float(r['threshold'])
     else:
      sd=estimate if method=='estimated' else true_sd
      positions,threshold=scaled_selection(X[i2][:,screened],y[i2],sd,q)
      selected=screened[positions]
     tp=len(set(selected)&truth);fp=len(selected)-tp
     row=dict(rho=rho,replicate=rep,s=s,profile=str(profile),scenario=scenario,k=k,q=q,method=method,
      n_selected=len(selected),true_positives=tp,false_positives=fp,screened_true=screen_tp,
      fdp=fp/max(1,len(selected)),tpr=tp/s,screen_loss=screen_loss,knockoff_loss=(screen_tp-tp)/s,
      threshold=threshold,alpha0=float(alpha[0]),alpha1=float(alpha[1]),
      log_sd_RMSE=float(np.sqrt(np.mean((np.log(estimate)-np.log(true_sd))**2))),
      residual_variance_ratio_CV=float(np.std((true_sd/estimate)**2)/np.mean((true_sd/estimate)**2)),
      selected_columns=json.dumps(selected.tolist()))
     np.testing.assert_allclose(row['screen_loss']+row['knockoff_loss']+row['tpr'],1,atol=1e-12)
     out.append(row)
 return out

def summarize(paths,output):
 groups=defaultdict(list);pairs=defaultdict(list)
 keys=['rho','s','profile','scenario','k','q','method']
 for path in paths:
  rr=read(path);base={(r['s'],r['profile'],r['scenario']):r for r in rr if r['method']=='unadjusted'}
  for r in rr:
   key=tuple(r[c] for c in keys);groups[key].append(r)
   b=base[(r['s'],r['profile'],r['scenario'])]
   diff={m:float(r[m])-float(b[m]) for m in ['fdp','tpr','knockoff_loss']}
   np.testing.assert_allclose(diff['tpr'],-diff['knockoff_loss'],atol=1e-12)
   pairs[key].append(diff)
 summary=[];changes=[]
 for key,rr in sorted(groups.items()):
  row=dict(zip(keys,key));row['B']=len(rr)
  for metric,label in [('fdp','FDR'),('tpr','Power'),('screen_loss','screen_loss'),('knockoff_loss','knockoff_loss'),('log_sd_RMSE','log_sd_RMSE'),('residual_variance_ratio_CV','residual_variance_ratio_CV')]:
   row[label],row[label+'_MCSE']=stats([float(r[metric]) for r in rr])
  summary.append(row)
  c=dict(zip(keys,key));c['B']=len(rr)
  for metric,label in [('fdp','FDR'),('tpr','Power'),('knockoff_loss','knockoff_loss')]:
   c['delta_'+label+'_pp'],c['delta_'+label+'_MCSE_pp']=stats([100*r[metric] for r in pairs[key]])
  changes.append(c)
 save(output/'rq3_summary.csv',summary);save(output/'rq3_paired_changes.csv',changes)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',type=Path,default=Path('simulation_data_main'));p.add_argument('--rq1',type=Path,default=Path('results_rq1'))
 p.add_argument('--output',type=Path,default=Path('results_rq3'));p.add_argument('--limit',type=int,default=1000)
 p.add_argument('--k',type=int,default=70);p.add_argument('--q',type=float,default=.1);p.add_argument('--folds',type=int,default=5)
 a=p.parse_args()
 if a.limit<1 or a.folds<2 or a.k<1 or not 0<a.q<1:p.error('Invalid limit/folds/k/q.')
 a.output.mkdir(parents=True,exist_ok=True)
 settings=dict(data=str(a.data.resolve()),rq1=str(a.rq1.resolve()),k=a.k,q=a.q,folds=a.folds,
  mean_fit='outer OOF LASSO; training-only StandardScaler and internal 3-fold LassoCV; 30 alphas 1 to .001; normalized response',
  variance_fit='log-linear X[:,0]; alpha0 bounds [-15,15], alpha1 [-5,5]; fail if boundary reached',
  preprocessing='whiten, project out transformed intercept 1/sd, normalize projected columns; rebuild knockoffs',numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)
 metadata=a.output/'analysis_settings.json'
 if metadata.exists() and json.loads(metadata.read_text())!=settings:raise ValueError('Output settings differ; use a new output directory.')
 metadata.write_text(json.dumps(settings,indent=2))
 folders=sorted(a.data.glob('rho_*'))
 if not folders:raise FileNotFoundError('No data rho folders.')
 completed=[]
 with threadpool_limits(limits=1):
  for folder in folders:
   files=sorted(folder.glob('replicate_*.npz'))[:a.limit]
   if len(files)!=a.limit:raise ValueError('Insufficient replicates.')
   dest=a.output/folder.name;dest.mkdir(exist_ok=True)
   for i,path in enumerate(files,1):
    target=dest/(path.stem+'.csv')
    if not target.exists():save(target,analyze(path,a.rq1/folder.name/(path.stem+'.csv'),a.k,a.q,a.folds))
    completed.append(target)
    print(f'{folder.name}: {i}/{len(files)} complete',flush=True)
 summarize(completed,a.output)
 print(f'Summary saved to {a.output.resolve()}')
if __name__=='__main__':main()
