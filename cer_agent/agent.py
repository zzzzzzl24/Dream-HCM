"""Hard-first candidate boundaries and compact auditable TRAIN evidence."""
import numpy as np
from . import experience, policy
from .common import NAMES


def pool(hard,smooth):
    # Preserve prototype07's stage activation, including its top-soft guard.
    if experience.select(hard)!='STOP':return 'hard',{k:s for k,s in hard.items() if s['eligible']}
    top=experience.select(smooth)
    if top=='STOP' or smooth[top]['mean_hard_gain']<0:return 'none',{}
    return 'smooth',{k:s for k,s in smooth.items() if s['eligible'] and s['mean_hard_gain']>=0}


def payload(case,baseline,results,bank,index,groups,hard,smooth,raw):
    stage,legal=pool(hard,smooth);neighbors={};choices={};neighbor_ids={}
    for m,(ids,sim) in groups.items():
        columns=[j for j,a in enumerate(bank['actions']) if experience.ACTION_MODALITY[str(a)]==m]
        keys=[str(bank['actions'][j])+'@'+experience.step_key(bank['steps'][j]) for j in columns]
        rows=[]
        for i,s in zip(ids,sim):
            cid=str(index.ids[i]);weights=raw[cid]['baseline']['weights']
            rows.append([cid,float(s),int(bank['label'][i]),float(bank['baseline'][i]),weights,
                bank['hard_gain'][i,columns].tolist(),bank['smooth_gain'][i,columns].tolist()])
        neighbors[m]=dict(action_columns=keys,rows=rows)
        neighbor_ids[m]=[str(index.ids[i]) for i in ids]
    for key,stats in legal.items():
        m=experience.ACTION_MODALITY[stats['action']];ids,sim=groups[m];column=stats['column']
        gain=bank['hard_gain' if stage=='hard' else 'smooth_gain'][ids,column];hardgain=bank['hard_gain'][ids,column]
        weights=(sim+1)/2;total=float(weights.sum());positive=np.flatnonzero(gain>(0 if stage=='hard' else 1e-12))
        supports=[str(index.ids[ids[i]]) for i in positive]
        if len(supports)<2:raise ValueError('Eligible candidate lacks two positive TRAIN experiences')
        negative=gain<0;positive_mask=gain>0
        choices[key]=dict(modality=m,action=stats['action'],step=stats['step'],score=stats['score'],mean_hard_gain=stats['mean_hard_gain'],
            positive_support=stats['positive_support'],event_positive_support=stats['event_positive_support'],nonevent_positive_support=stats['nonevent_positive_support'],
            negative_count=int(negative.sum()),zero_count=int((gain==0).sum()),
            positive_mass=float(weights[positive_mask]@gain[positive_mask]/total),negative_mass=float(-weights[negative]@gain[negative]/total),
            worst_hard_gain=float(hardgain.min()),mean_similarity=stats['mean_similarity'],matching_threshold=stats['threshold'],
            support_case_ids=supports,query_after_probability=results[column]['probability'],query_after_weights=results[column]['weights'])
    auto=policy.select_action(hard,smooth)['candidate']
    # Auto choice is saved in audit only; it is deliberately not shown to Qwen.
    return dict(query=dict(case_id=str(case),baseline_probability=baseline['probability'],baseline_weights=baseline['weights']),
        stage=stage,choices=choices,neighbors=neighbors,neighbor_ids=neighbor_ids,auto_candidate=auto,
        neighbor_columns=['case_id','cosine','train_label','baseline_probability','baseline_weights','hard_gains','smooth_gains'])


def public_payload(value):return {k:v for k,v in value.items() if k not in ('auto_candidate','neighbor_ids')}
