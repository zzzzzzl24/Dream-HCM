"""CER action selection, independent ranking and evidence checks."""
from . import experience

def select_action(hard,smooth):
    h = experience.select(hard)
    s = experience.select(smooth)
    if h!='STOP':which,reason='hard','preserve_hard_action'
    elif s=='STOP':which,reason='hard','both_stop'
    elif smooth[s]['mean_hard_gain']<0:which,reason='hard','reject_negative_hard_gain'
    else:which,reason='smooth','smooth_fallback_nonnegative_hard_gain'
    return dict(candidate=h if which=='hard' else s,source_policy=which,reason=reason,hard_candidate=h,smooth_candidate=s)

VERSION='prototype07-auto-rules-v1'
TIE_TOLERANCE=1e-12


def ranking(stats):
    legal=[k for k,v in stats.items() if v['eligible']]
    if not legal:return dict(selected='STOP',maximum=None,tied=[],ordered=[])
    maximum=max(stats[k]['score'] for k in legal)
    tied=[k for k in legal if abs(stats[k]['score']-maximum)<=TIE_TOLERANCE]
    selected=min(tied,key=lambda k:(stats[k]['step'],experience.ACTIVE_ACTIONS.index(stats[k]['action'])))
    ordered=sorted(legal,key=lambda k:(-stats[k]['score'],stats[k]['step'],experience.ACTIVE_ACTIONS.index(stats[k]['action'])))
    return dict(selected=selected,maximum=maximum,tied=tied,ordered=ordered)


def qualification(stats,payload,cfg,mode):
    result={};epsilon=0. if mode=='hard' else cfg['gain_epsilon']
    for key,s in stats.items():
        m=experience.ACTION_MODALITY[s['action']];count=len(payload['neighbor_ids'][m])
        # Statistics are computed in full precision by the original policy.
        checks=dict(enough_neighbors=count>=cfg['minimum_support'],
            enough_positive_support=s['positive_support']>=cfg['minimum_support'],
            positive_average=s['score']>epsilon,
            similarity_pass=s['mean_similarity']>s['threshold'])
        computed=all(checks.values())
        if computed!=s['eligible']:raise ValueError('Audit eligibility differs from original full-precision policy: '+key)
        result[key]=dict(eligible=s['eligible'],checks=checks,rejected_by=[k for k,v in checks.items() if not v],
            score=s['score'],mean_hard_gain=s['mean_hard_gain'],positive_support=s['positive_support'],
            event_positive_support=s['event_positive_support'],nonevent_positive_support=s['nonevent_positive_support'])
    return result


def decide(payload,hard,smooth,cfg):
    hr=ranking(hard);sr=ranking(smooth)
    if hr['selected']!='STOP':key=hr['selected'];stage='hard';cause='preserve_hard_action'
    elif sr['selected']=='STOP':key='STOP';stage='hard';cause='both_stop'
    elif smooth[sr['selected']]['mean_hard_gain']<0:key='STOP';stage='hard';cause='reject_negative_hard_gain'
    else:key=sr['selected'];stage='smooth';cause='smooth_fallback_nonnegative_hard_gain'
    canonical=select_action(hard,smooth)
    if (key,stage,cause)!=(canonical['candidate'],canonical['source_policy'],canonical['reason']):raise ValueError('Rule Agent differs from prototype07 Auto')
    support=[] if key=='STOP' else payload['choices'][key]['support_case_ids']
    if key!='STOP' and len(support)<cfg['minimum_support']:raise ValueError('Chosen action lacks bound positive evidence')
    if key=='STOP':
        reason=('硬收益无合法候选，最高平滑候选平均硬收益为负，按原规则STOP；不改选其他平滑动作。' if cause=='reject_negative_hard_gain'
            else '硬收益和平滑收益均无合法候选，保持原路由。')
    else:
        s=(hard if stage=='hard' else smooth)[key];r=hr if stage=='hard' else sr
        reason='%s阶段：%s的加权平均收益=%.9g，正支持=%d，平均硬收益=%.9g；%s。'%(stage,key,s['score'],s['positive_support'],s['mean_hard_gain'],
            '收益在1e-12内并列，按较小幅度及固定方向顺序选择' if len(r['tied'])>1 else '选择全部合法候选中平均收益最高者')
    decision=dict(candidate=key,source_policy=stage,basis=cause,reason=reason,experience_ids=support,policy_version=VERSION)
    trace=dict(policy_version=VERSION,qualification=dict(hard=qualification(hard,payload,cfg,'hard'),smooth=qualification(smooth,payload,cfg,'smooth')),
        comparison=dict(hard=hr,smooth=sr,tie_tolerance=TIE_TOLERANCE,tie_order='smaller step, then original ACTIVE_ACTIONS order'),
        selection=dict(candidate=key,stage=stage,cause=cause,hard_candidate=hr['selected'],smooth_candidate=sr['selected'],
            smooth_guard=None if sr['selected']=='STOP' else bool(smooth[sr['selected']]['mean_hard_gain']>=0)),
        caveat='TRAIN empirical feedback is not a guarantee of new-patient gain; no query labels or outcome feedback used.')
    return decision,trace
