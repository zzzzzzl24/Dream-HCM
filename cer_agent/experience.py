"""TRAIN-only smooth pair feedback; query routing receives no query outcomes."""
import numpy as np
from .common import ACTIONS,ACTIVE_ACTIONS,ACTION_MODALITY,INDEX_MODALITIES,step_key
def features(a,modality):
    if modality not in INDEX_MODALITIES:raise ValueError('Unknown retrieval modality')
    h=np.asarray(a['h_'+modality],dtype=np.float64)
    if h.ndim!=2 or not np.isfinite(h).all():raise ValueError('Invalid retrieval features')
    norm=np.linalg.norm(h,axis=1,keepdims=True)
    if (norm<1e-12).any():raise ValueError('Zero retrieval feature')
    return h/norm


def logit(p,clip):
    p=np.clip(np.asarray(p,dtype=float),clip,1-clip)
    return np.log(p)-np.log1p(-p)


def soft_gain(label,before,after,opposite,tau):
    """Temperature-scaled softplus loss decrease; fixed TRAIN opposite-class reference."""
    direction=2*int(label)-1
    before_margin=direction*(float(before)-np.asarray(opposite,dtype=float))
    after_margin=direction*(np.asarray(after,dtype=float)[...,None]-np.asarray(opposite,dtype=float))
    return tau*(np.logaddexp(0.,-before_margin/tau).mean()-np.logaddexp(0.,-after_margin/tau).mean(axis=-1))


def build(record,train,cfg):
    rows=record['records'];ids=np.asarray([r['case_id'] for r in rows]);labels=np.asarray([r['label'] for r in rows],dtype=int)
    if ids.tolist()!=np.asarray(train['case_id']).tolist() or labels.tolist()!=np.asarray(train['label']).tolist():raise ValueError('Source feedback/TRAIN cohort mismatch')
    if set(labels)!={0,1}:raise ValueError('Both TRAIN classes required')
    steps=record['steps'];specs=[(a,float(s)) for a in ACTIONS for s in steps]
    base=np.asarray([r['baseline']['probability'] for r in rows]);trial=np.asarray([[r['trials'][a][step_key(s)]['result']['probability'] for a,s in specs] for r in rows])
    hard=np.asarray([[r['trials'][a][step_key(s)]['gain'] for a,s in specs] for r in rows]);smooth=np.empty_like(trial)
    if not np.isfinite(trial).all() or not np.isfinite(base).all() or np.any((trial<0)|(trial>1)):raise ValueError('Invalid probability')
    for i,y in enumerate(labels):smooth[i]=soft_gain(y,base[i],trial[i],base[labels!=y],cfg['smooth_temperature'])
    response=logit(trial,cfg['probability_clip'])-logit(base[:,None],cfg['probability_clip'])
    scale=np.maximum(np.median(np.abs(response),axis=0),cfg['response_scale_floor'])
    return dict(case_id=ids,label=labels,baseline=base,trial_probability=trial,hard_gain=hard,smooth_gain=smooth,
        response=response,response_scale=scale,actions=np.asarray([a for a,s in specs]),steps=np.asarray([s for a,s in specs]))


class Index:
    def __init__(self,train):
        self.ids=np.asarray(train['case_id']).astype(str);self.x={m:features(train,m) for m in INDEX_MODALITIES}
        if len(set(self.ids))!=len(self.ids):raise ValueError('Duplicate TRAIN IDs')

    def calibrate_image(self,k,quantile):
        means=[]
        for i,x in enumerate(self.x['image']):
            similarity=self.x['image']@x;available=np.flatnonzero(self.ids!=self.ids[i])
            selected=available[np.argsort(-similarity[available],kind='stable')[:k]]
            if len(selected):means.append(float(np.clip(similarity[selected],-1,1).mean()))
        return dict(quantile=quantile,threshold=float(np.quantile(means,quantile)) if means else 1.,n=len(means),top_k=k,
            protocol='TRAIN mean top-k cosine, self excluded',mean=float(np.mean(means)) if means else None,
            std=float(np.std(means)) if means else None)

    def match(self,query,i,k):
        result={}
        for m in INDEX_MODALITIES:
            x=features({'h_'+m:query['h_'+m][i:i+1]},m)[0];sim=self.x[m]@x
            available=np.flatnonzero(self.ids!=str(query['case_id'][i]));ids=available[np.argsort(-sim[available],kind='stable')[:k]]
            result[m]=(ids,np.clip(sim[ids],-1,1))
        return result


def response_weights(query_response,neighbor_response,scale,cfg):
    same=np.asarray(neighbor_response)*query_response>0
    distance=(np.asarray(neighbor_response)-query_response)/(cfg['response_bandwidth']*scale)
    return np.exp(-.5*distance**2)*same


def statistics(bank,groups,calibration,query_probabilities,baseline,cfg,mode):
    if mode not in ('hard','smooth','response'):raise ValueError('Unknown routing policy')
    stats={}
    for j,(action,step) in enumerate(zip(bank['actions'],bank['steps'])):
        if action not in ACTIVE_ACTIONS:continue
        m=ACTION_MODALITY[action];ids,sim=groups[m];weights=(sim+1)/2;raw_mean=float(sim.mean()) if len(sim) else -1.
        threshold=calibration[m]['threshold'];strength=float(np.clip((raw_mean-threshold)/(1-threshold),0,1)) if threshold<1 else 0.
        gains=bank['hard_gain' if mode=='hard' else 'smooth_gain'][ids,j]
        epsilon=0. if mode=='hard' else cfg['gain_epsilon'];response=np.ones(len(ids));query_response=None
        if mode=='response':
            query_response=float(logit(query_probabilities[j],cfg['probability_clip'])-logit(baseline,cfg['probability_clip']))
            response=response_weights(query_response,bank['response'][ids,j],bank['response_scale'][j],cfg)
            # Below the threshold the evidence is removed from BOTH support and scoring.
            response=np.where(response>=cfg['minimum_response_weight'],response,0.)
            if abs(query_response)<=cfg['minimum_query_response']:response[:]=0.
            weights=weights*response
        positive=(gains>epsilon)&(response>0);count=int(positive.sum());total=float(weights.sum())
        score=float(weights@gains)/total if total>1e-12 else 0.
        eligible=len(ids)>=cfg['minimum_support'] and count>=cfg['minimum_support'] and score>epsilon and strength>0 and total>1e-12
        mean_hard=float(weights@bank['hard_gain'][ids,j])/total if total>1e-12 else 0.
        key=str(action)+'@'+step_key(step)
        stats[key]=dict(action=str(action),step=float(step),column=j,eligible=bool(eligible),score=score,mean_hard_gain=mean_hard,
            positive_support=count,event_positive_support=int((positive&(bank['label'][ids]==1)).sum()),
            nonevent_positive_support=int((positive&(bank['label'][ids]==0)).sum()),mean_similarity=raw_mean,threshold=threshold,
            response_kept=int((response>0).sum()),query_response=query_response)
    return stats


def select(stats):
    legal=[k for k,s in stats.items() if s['eligible']]
    if not legal:return 'STOP'
    maximum=max(stats[k]['score'] for k in legal)
    # Preserve original hard-Auto tie convention (absolute tolerance 1e-12).
    tied=[k for k in legal if abs(stats[k]['score']-maximum)<=1e-12]
    return min(tied,key=lambda k:(stats[k]['step'],ACTIVE_ACTIONS.index(stats[k]['action'])))
