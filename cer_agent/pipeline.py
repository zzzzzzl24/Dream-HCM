from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import agent, policy as routing_policy, qwen, experience
from .common import NAMES,digest,read,write_json,sha

def predict(cfg,policy,query,env,bank,index,calibration,raw,episodes,context,client=None):
    # Labels/centers cannot enter retrieval, rule decisions or execution.
    query={k:query[k] for k in ('case_id','h_table','h_text','h_image')};rows=[]
    client=qwen.Client(cfg) if client is None else client
    for i,case in enumerate(query['case_id']):
        groups=index.match(query,i,policy['action_k'])
        results={j:env.result(i,str(a),float(s)) for j,(a,s) in enumerate(zip(bank['actions'],bank['steps']))}
        p=np.array([results[j]['probability'] for j in range(len(results))])
        hard=experience.statistics(bank,groups,calibration,p,env.base[i]['probability'],policy,'hard')
        smooth=experience.statistics(bank,groups,calibration,p,env.base[i]['probability'],policy,'smooth')
        payload=agent.payload(case,env.base[i],results,bank,index,groups,hard,smooth,raw)
        payload['rule_facts']=qwen.rule_facts(hard,smooth)
        identity=dict(context=context,payload=digest(payload));path=Path(episodes)/(digest(str(case))+'.json')
        rule_decision,trace=routing_policy.decide(payload,hard,smooth,policy)
        if path.exists():
            record=read(path)
            if record['identity']!=identity or record['payload']!=payload or record['trace']!=trace or record['rule_decision']!=rule_decision:raise ValueError('Saved Qwen rule audit differs')
            decision=qwen.validate(record['raw'],payload,rule_decision,trace)
            if decision!=record['decision'] or sha(record['qwen_receipt']['cache_file'])!=record['qwen_cache_sha256']:raise ValueError('Saved Qwen decision/cache differs')
            receipt=record['qwen_receipt'];wire=record['raw']
        else:
            decision,receipt=client.choose(payload,rule_decision,trace,context)
            wire=receipt['attempts'][-1]['raw']
            if qwen.validate(wire,payload,rule_decision,trace)!=decision:raise ValueError('Unverified Qwen action')
        key=decision['candidate'];stat=None if key=='STOP' else (hard if decision['source_policy']=='hard' else smooth)[key]
        value=env.base[i] if stat is None else results[stat['column']]
        execution=dict(before=env.base[i],after=value,action='STOP' if stat is None else stat['action'],step=0. if stat is None else stat['step'],
            formula='w_new = normalize(w_old * exp(signed step at selected modality)); one action only')
        expected=dict(identity=identity,decision=decision,rule_decision=rule_decision,trace=trace,payload=payload,execution=execution,raw=wire,
            qwen_receipt=receipt,qwen_cache_sha256=sha(receipt['cache_file']))
        if path.exists():
            record=read(path)
            if record!=expected:raise ValueError('Saved rule Agent audit differs')
        else:
            write_json(path,expected)
        row=dict(case_id=str(case),probability=value['probability'],candidate=key,action='STOP' if stat is None else stat['action'],
            policy_version=routing_policy.VERSION,audit_file=str(path),qwen_verified=True,rule_reason=rule_decision['reason'],evidence_codes=json.dumps(decision['evidence_codes']),
            executed_step=0. if stat is None else stat['step'],source_policy=decision['source_policy'],basis=decision['basis'],reason=decision['reason'],
            experience_ids=json.dumps(decision['experience_ids']),auto_candidate=payload['auto_candidate'],
            selected_modality='none' if stat is None else experience.ACTION_MODALITY[stat['action']],
            selected_score=0. if stat is None else stat['score'],selected_hard_gain=0. if stat is None else stat['mean_hard_gain'],
            hard_statistics=json.dumps(hard),smooth_statistics=json.dumps(smooth),legal_candidate_count=len(payload['choices']))
        for m,(ids,sim) in groups.items():
            row[m+'_neighbors']=','.join(index.ids[ids].tolist());row[m+'_similarity']=float(sim.mean()) if len(sim) else -1.
            row[m+'_threshold']=calibration[m]['threshold']
        for j,m in enumerate(NAMES):row['weight_'+m]=value['weights'][j]
        rows.append(row)
        if (i+1)%20==0 or i+1==len(query['case_id']):print('AGENT',i+1,len(query['case_id']),'stage=',payload['stage'],'choice=',key,flush=True)
    return pd.DataFrame(rows)


