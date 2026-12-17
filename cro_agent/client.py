"""OpenAI-compatible local Qwen endpoint; standard library only."""
import json
import urllib.request
import urllib.error

SYSTEM = """你是心肌肥厚预后预测的表格特征分析Agent。只能根据Center A的训练部分字段摘要、单变量AUC和上一轮候选反馈提出方案。30%验证部分只用于程序返回的聚合AUC；其他中心和外部测试集不可见。不要编造性能或患者资料。
每轮只提出一个新方案，参考current_best_plan、current_best_auc和上一轮反馈。若候选AUC没有提高，下一轮继续从未改变的current_best_plan提出不同方案。完成全部设定轮次，搜索过程中不要提出save_plan。
B任务：只提出drop_field和reason；每轮只删除current_best_plan中一个原始字段，不恢复字段，至少保留minimum_raw个字段。优先检查冗余和单变量信号较弱的字段，但单变量AUC不能证明变量无关；不要声称未给出的相关关系，也不要轻率删除有明确临床意义的变量。
若上一轮没有提高AUC，尝试删除其他有依据的字段，不要只改理由。B任务不得删除avoid_drop_fields中的字段；它们在当前最优方案下已试过，接受新最优方案后限制会重置。收到无效或重复方案反馈后，修改实际删除的字段。只输出符合JSON schema的对象。"""


def response_schema(payload):
    """Only B field-removal proposals are active until C is redesigned."""
    if payload.get('mode') != 'B':
        raise ValueError('No C proposal protocol is configured')
    fields = payload.get('training_profile', {}).get('fields', [])
    ids = [field['id'] for field in fields]
    retained = set(payload.get('current_best_plan', {}).get('keep_raw', ids))
    avoid = set(payload.get('avoid_drop_fields', []))
    drop_ids = [key for key in ids if key in retained and key not in avoid]

    def obj(properties):
        return {'type': 'object', 'properties': properties,
                'required': list(properties), 'additionalProperties': False}

    candidate = obj({'drop_field': {'type': 'string', 'enum': drop_ids or ['__no_fields__']},
                     'reason': {'type': 'string'}})
    allow_stop = payload.get('allow_stop', False) or payload.get('budget') == 0
    schema = obj({'action': {'type': 'string',
                             'enum': ['evaluate_plan', 'save_plan'] if allow_stop else ['evaluate_plan']},
                  'candidates': {'type': 'array', 'items': candidate,
                                 'minItems': 0 if allow_stop else 1,
                                 'maxItems': max(1, payload.get('budget', 1))}})
    return schema


def normalize_response(result, payload):
    if payload.get('mode') != 'B':
        raise ValueError('No C proposal protocol is configured')
    if not isinstance(result, dict) or result.get('action') not in ('evaluate_plan', 'save_plan'):
        raise ValueError('Unknown action')
    if result['action'] == 'save_plan':
        if payload.get('budget', 0) > 0 and not payload.get('allow_stop', False):
            raise ValueError('At least one valid new candidate is required before stopping')
        return {'action': 'save_plan'}
    if not isinstance(result.get('candidates'), list):
        raise ValueError('candidates must be a list')
    fields = payload['training_profile']['fields']
    ids = payload.get('all_raw_ids', [field['id'] for field in fields])
    current = payload['current_best_plan']
    out = []
    for candidate in result['candidates']:
        if set(candidate) != {'drop_field', 'reason'}:
            raise ValueError('B accepts drop_field/reason only')
        drop = candidate['drop_field']
        if (not isinstance(drop, str) or drop not in current['keep_raw']
                or drop in payload.get('avoid_drop_fields', [])):
            raise ValueError('B must delete one retained, previously untried field')
        plan = {'keep_raw': [key for key in ids if key in current['keep_raw'] and key != drop],
                'phenotypes': []}
        out.append({'plan': plan, 'reason': candidate['reason']})
    return {'action': 'evaluate_plan', 'candidates': out}


class QwenClient:
    def __init__(self,url,model,timeout=180): self.url=url.rstrip('/');self.model=model;self.timeout=timeout

    def propose(self,payload,seed):
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(payload,ensure_ascii=False,allow_nan=False)}]
        errors=[]; responses=[]
        for attempt in range(3):
            body={'model':self.model,'messages':messages,'temperature':0.7,'top_p':0.8,'top_k':20,
                  'max_tokens':1024,'seed':seed+attempt,'chat_template_kwargs':{'enable_thinking':False},
                  'response_format':{'type':'json_schema','json_schema':{'name':'agent1_'+payload.get('mode','B'),'strict':True,'schema':response_schema(payload)}}}
            req=urllib.request.Request(self.url+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            try:
                with urllib.request.urlopen(req,timeout=self.timeout) as response:
                    data=json.load(response)
            except urllib.error.HTTPError as error:
                detail=error.read(4096).decode('utf-8','replace')
                raise RuntimeError(
                    f'Qwen API HTTP {error.code}; configured model={self.model}; '
                    f'server response={detail}'
                ) from error
            msg=data['choices'][0]['message']['content'];responses.append(msg)
            try:
                result=normalize_response(json.loads(msg),payload)
                return result,{'messages':messages,'responses':responses,'errors':errors,'seed':seed}
            except (ValueError,TypeError,AttributeError) as error:
                errors.append(str(error));messages=messages[:2]+[{'role':'user','content':'上次响应无效，请严格输出规定JSON。错误：'+str(error)}]
        raise ValueError('Qwen returned invalid JSON/actions after 3 attempts: '+str(errors))
