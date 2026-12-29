"""Run from the repository root. Read-only checks of reported results. Does not fit models, tune or run final evaluation."""
import pandas as pd,numpy as np,json,re,hashlib
from pathlib import Path
p=Path('results')
e=pd.read_csv('floodnet_events.csv'); e.index+=1
e.index.name='event_no'
a=pd.read_csv('data/processed/events_audit.csv',index_col=0)
m=pd.read_csv('data/processed/events_model.csv',index_col=0)
assert a.sensor_id.equals(e.sensor_id) and m.index.equals(a.index[a.eligible])
assert m.loc[m.split=='test','target'].isna().all()
assert a.groupby('storm_group').split.nunique().max()==1
assert hashlib.sha256(Path('floodnet_events.csv').read_bytes()).hexdigest() in Path('reproduce.py').read_text()
d=e.duration_mins
start=pd.to_datetime(e.flood_start_time)
end=pd.to_datetime(e.flood_end_time)
print('Raw sensor count, first and last start',a.sensor_id.nunique(), start.min(),start.max())
print('Eligible split summary')
print(m.groupby('split').agg({'sensor_id':'nunique','storm_group':'nunique','tidal_sensor':['sum','size'],'sensor_seen_in_train':'sum'}))
print('Eligible by group, n and persistent count')
print(m.assign(y=d.gt(65)).groupby(['split','tidal_sensor']).y.agg(['size','sum','mean']))
print('Pre-2026 active',a.assign(y=d.gt(65)).loc[(a.split!='test') & (d>5)].groupby('eligible').y.agg(['size','sum','mean']))
print('Raw, active and eligible',pd.crosstab(a.split,d.gt(5)),a.groupby('split').eligible.mean())
print('Flags',a.filter(like='flag').sum().to_dict())
print('Restarts, eligible restarts',a.groupby('split').flag_continuation.sum().to_dict(),m.groupby('split').flag_continuation.sum().to_dict())
z=e.join(a[['split','eligible','tidal_sensor']])
tr=z[z.split=='train']
b=tr.loc[~tr.eligible].sensor_id.value_counts().index[0]
print('Top exclusion sensor',b,tr[tr.sensor_id==b].sensor_name.iloc[0],pd.crosstab(tr.sensor_id==b,tr.eligible))
print('Training 4, validation 5 readings',m[m.split=='train'].n_readings.eq(4).mean(),m[m.split=='val'].n_readings.eq(5).mean())
s=pd.read_csv('data/external/sensors.csv');s=s[s.tidally_influenced=='Yes']
print('Tidal metadata, unused',len(s),sum(~s.sensor_id.isin(a.sensor_id)))
x=pd.read_csv(p/'cv_folds.csv')
for col in ['cv_fold','tuning_fold']:
 assert x.groupby('storm_group')[col].nunique().max()==1
 for k in range(1,5):assert end.loc[x.loc[x[col]<k,'event_no']].max()<start.loc[x.loc[x[col]==k,'event_no']].min()
 print(col,x.groupby(col).size().to_dict())
rain=pd.read_csv('data/external/rain_airports_hourly.csv',index_col=0,parse_dates=[0]).max(axis=1)
peaks={}; eligible=[]
for i,r in e.iterrows():
 t=np.array(json.loads(r.flood_profile_time_secs)); v=np.array(json.loads(r.flood_profile_depth_inches),float)
 use=(t>0)&(t<=300)&np.isfinite(v)
 if d[i]>5 and use.sum()>=3 and t[use][-1]>=235 and np.all(v[use]>0) and np.all(np.diff(t[use])>0):eligible.append(i)
 if start[i]<pd.Timestamp('2025-09-01'):
  h=(start[i]+pd.Timedelta(seconds=float(t[v.argmax()]))).floor('h')
  peaks[i]=rain.loc[h-pd.Timedelta(hours=3):h].max()==0
assert set(eligible)==set(m.index)
print('Rain screen proxy',a.loc[list(peaks)].assign(dry=pd.Series(peaks)).groupby('tidal_sensor').dry.agg(['size','sum']))
print('Dry events actually eligible',a.loc[pd.Series(peaks).loc[lambda v:v].index].eligible.sum())
J=json.load(open(p/'final_2026.json')); V=pd.read_csv(p/'tidal_analysis.csv').set_index(['model','stratum'])
print('Secondary',J['secondary'])
rows=[]
for name in ['ref_tidal_flag','ref_sensor_history','pilot_early','random_forest_water','random_forest_water_flag']:
 for year,split,file in [(2025,'val','predictions_2025_tidal.csv'),(2026,'test','final_2026_predictions.csv')]:
  f=pd.read_csv(p/file,index_col=0)
  assert f.index.is_unique and set(f.index)==set(m[m.split==split].index)
  assert f[name].between(0,1).all()
  for g,ix in [('all',f.index),('tidal',f.index[m.loc[f.index].tidal_sensor==1]),('non-tidal',f.index[m.loc[f.index].tidal_sensor==0])]:
   y=d.loc[ix].gt(65);pr=f.loc[ix,name]; pos=y.sum()
   auc=(pr.rank()[y].sum()-pos*(pos+1)/2)/(pos*(len(ix)-pos))
   brier=((y.astype(float)-pr)**2).mean()
   if year==2025:
    v=V.loc[(name,g)];lo,hi=v.roc_auc_twoway_lo,v.roc_auc_twoway_hi
   else:
    u=J['models'][name];v=u[g];lo,hi=u['intervals'][g+'_roc_auc_twoway']
   assert abs(auc-v['roc_auc'])<0.0001 and abs(brier-v['brier'])<0.00001,(name,year,g,auc,v['roc_auc'])
   rows.append([name,year,g,len(ix),auc,v['roc_auc'],lo,hi,brier,v['brier']])
tab=pd.DataFrame(rows,columns='model year group n auc_from_csv auc_saved lower_saved upper_saved brier_from_csv brier_saved'.split())
tab.to_csv('review/verified.csv',index=False,float_format='%.9f')
print('AUC and Brier differences vs archive',abs(tab.auc_saved-tab.auc_from_csv).max(),abs(tab.brier_saved-tab.brier_from_csv).max())
print(tab.loc[tab.model.isin(['random_forest_water_flag','ref_tidal_flag'])].round(4).to_string(index=False))
for k in ['seen','unseen']:
 u=J['models']['random_forest_water_flag']
 print(k,u[k]['n'],u[k]['roc_auc'],u['intervals'][k+'_roc_auc_twoway'])
table=Path('paper/sections/results.tex').read_text().split('\\begin{tabular}')[1].split('\\end{tabular}')[0]
lines=[line for line in table.splitlines() if re.search(r'& 202[56] &',line)]
assert len(lines)==10
for j,line in enumerate(lines):
 for k,cell in enumerate(line.split('&')[2:]):
  r=tab.iloc[3*j+k]
  values=[r.auc_saved]+([r.lower_saved,r.upper_saved] if r.model!='ref_tidal_flag' or k==0 else [])
  expected=[f'{i:.3f}' for i in values]
  orig=re.findall(r'\d\.\d{3}',cell)
  assert orig==expected,('TABLE MISMATCH',r.model,r.year,r.group,orig,expected)
print('30 AUC cells compared. Checking reconstructed interval bounds next.')
# Recreate interval calculations only from the two exported prediction files.
# Weighted positive/negative pairs give one half credit for tied scores.
def bootstrap_weights(h):
 rng=np.random.default_rng(20261226)
 s=np.unique(h.storm_group,return_inverse=True)[1]
 b=np.unique(h.sensor_id,return_inverse=True)[1]
 def mult(group):
  n=int(group.max()+1)
  return np.bincount(rng.integers(n,size=n),minlength=n)[group]
 return np.array([mult(s)*mult(b) for _ in range(2000)],dtype=float)
def weighted_auc(w,y,pr):
 levels,inv=np.unique(pr,return_inverse=True)
 mat=np.zeros((2000,len(levels),2))
 for k,v in enumerate(inv):mat[:,v,y[k]]+=w[:,k]
 pos,neg=mat[:,:,1],mat[:,:,0]
 den=pos.sum(axis=1)*neg.sum(axis=1)
 with np.errstate(invalid='ignore'):
  return (pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(axis=1)/den
def rounded(v):return np.nanpercentile(v,[2.5,97.5])
errs=[]
for year,file in [(2025,'predictions_2025_tidal.csv'),(2026,'final_2026_predictions.csv')]:
 f=pd.read_csv(p/file,index_col=0)
 h=m.loc[f.index]; W=bootstrap_weights(h)
 for g,subset in [('all',np.ones(len(h),bool)),('tidal',h.tidal_sensor==1),('non-tidal',h.tidal_sensor==0)]:
  y=(d.loc[h.index[subset]]>65).astype(int).to_numpy()
  w=W[:,subset]
  aucs={};bs={}
  for r in tab[(tab.year==year)&(tab.group==g)].itertuples():
   scores=f.loc[subset,r.model].to_numpy()
   aucs[r.model]=weighted_auc(w,y,scores)
   bs[r.model]=(w*((scores-y)**2)).sum(axis=1)/w.sum(axis=1)
   vals=rounded(aucs[r.model])
   err=max(abs(vals-[r.lower_saved,r.upper_saved]))
   errs.append(err)
   if err>.00005:print('Interval rounding check',r.model,year,g,vals,r.lower_saved,r.upper_saved)
  for metric,arr in [('roc_auc',aucs),('brier',bs)]:
   if (g+'_'+metric in J['secondary'] and year==2026) or (year==2025 and g=='all' and metric=='roc_auc'):
    expected=J['secondary'][g+'_'+metric]['twoway'] if year==2026 else V.loc[('random_forest_water_flag','all'),['roc_auc_minus_flag_twoway_lo','roc_auc_minus_flag_twoway_hi']].to_numpy()
    actual=rounded(arr['random_forest_water_flag']-arr['ref_tidal_flag'])
    print(year,g,metric,'paired bounds',actual)
    assert np.allclose(actual,expected,atol=.00001)
print('Max absolute difference between 60 archived interval endpoints and reconstruction from CSV',max(errs))
assert max(errs)<.00001
# Check episode and cohort counts without training or generating any new forecasts.
keep=m.index[m.split=='test']
changed=0
for _,q in a.assign(t=start,end=end).sort_values('t').groupby('sensor_id'):
 events=list(q.index)
 for i,k in enumerate(events):
  if k not in keep:continue
  stop=end[k]
  for j in events[i+1:]:
   if (start[j]-stop).total_seconds()>=600:break
   stop=max(stop,end[j])
  changed+=int(((stop-start[k]).total_seconds()>3900)!=(d[k]>65))
print('Merged restart outcome changes',changed)
assert changed==12
w=pd.read_csv(p/'predictions_2025_windows.csv')
w=w[(w.model=='random_forest')&(w.cohort=='matched')&(w.target=='fixed65')]
pairs=pd.read_csv(p/'observation_window_paired.csv')
v=w.pivot(index='event_no',columns='window_min',values='prediction')
assert v.shape==(409,5) and not v.isna().any().any()
y=d.loc[v.index].gt(65)
n=y.sum()
A=(v.rank()[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
for t in (10,15):
 q=pairs[(pairs.model=='random_forest')&(pairs.window_min==t)].iloc[0]
 assert abs(A[t]-A[5]-q.auc_minus_5min)<.0001
print('Matched window AUC',A.round(4).to_dict())
