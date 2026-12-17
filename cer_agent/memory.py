from pathlib import Path
import numpy as np
from .common import sha,read,write_json
from .enhancement import EnhancedEnvironment,NeighborIndex
from . import experience

def make_bank(c,directory,train,model,identity,weight):
 dest=Path(directory)/'memory';dest.mkdir(parents=True,exist_ok=True);path=dest/'bank.npz';marker=dest/'metrics.json';raw_path=dest/'trials.json'
 ident=dict(identity,enhancement=sha(weight))
 if marker.exists():
  r=read(marker)
  if r['identity']!=ident or r['bank_sha256']!=sha(path) or r['trials_sha256']!=sha(raw_path):raise ValueError('Memory provenance differs')
  with np.load(path,allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
  return bank,r,read(raw_path)
 env=EnhancedEnvironment(model,train,train,NeighborIndex(train).lookup(train,c['feature_k']));y=train['label'];baseline=np.array([r['probability'] for r in env.base]);rows=[]
 for i,case in enumerate(train['case_id']):
  opposite=baseline[y!=y[i]]
  def wrong(p):return float(((opposite>p) if y[i]==1 else (opposite<p)).sum()+.5*(opposite==p).sum())
  before=wrong(baseline[i]);trials={}
  for action in experience.ACTIONS:
   trials[action]={}
   for step in c['steps']:
    result=env.result(i,action,step);after=wrong(result['probability']);trials[action][experience.step_key(step)]=dict(result=result,gain=(before-after)/len(opposite),net_pairs=before-after,errors_before=before,errors_after=after,opposite_count=len(opposite),step=step)
  rows.append(dict(case_id=str(case),center=str(train['center'][i]),label=int(y[i]),baseline=env.base[i],trials=trials))
 raw=dict(records=rows,steps=c['steps']);bank=experience.build(raw,train,c);index=experience.Index(train);cal={}
 for m in experience.INDEX_MODALITIES:
  means=[]
  for i,x in enumerate(index.x[m]):
   sim=index.x[m]@x;available=np.flatnonzero(index.ids!=index.ids[i]);chosen=available[np.argsort(-sim[available],kind='stable')[:c['action_k']]]
   means.append(float(np.clip(sim[chosen],-1,1).mean()))
  cal[m]=dict(threshold=float(np.quantile(means,c['similarity_quantile'])),quantile=c['similarity_quantile'],n=len(means),top_k=c['action_k'])
 tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**bank);tmp.replace(path);write_json(raw_path,raw)
 r=dict(identity=ident,bank_sha256=sha(path),trials_sha256=sha(raw_path),calibration=cal);write_json(marker,r);return bank,r,raw


