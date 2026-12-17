"""Local Qwen JSON advice, deterministic evidence binding and strict resumability."""
import json
import urllib.request
import urllib.error
import math
from .common import resolve,digest,write_json,read
from .agent import public_payload

LEGACY_SYSTEM="""你是冻结三模态MoE的规则执行Agent。你必须依据输入数据按Auto规则作决策并给中文理由，不能自由否决，不可自行改幅度或权重。
规则：有eligible硬候选，选score最高者；与最高分差≤1e-12的候选先选较小幅度，再按direction_order。硬候选不存在才选最高eligible平滑候选（同样处理并列）；仅该候选mean_hard_gain≥0时执行，否则STOP，不改选第二名。两个阶段均无候选才STOP。正负经验已全部计入score，不能因个别负收益而额外STOP。
rule_facts的score/mean_hard_gain是全精度十进制字符串，请用它们判断大小及符号；neighbors为紧凑历史证据，不要用近似展示重新计算排名或资格。候选已通过原匹配阈值及至少2正支持的资格检查。不能跨模态、方向或幅度借证据。
当前患者标签和中心未知，不推断标签，不编造医学指标。收益是TRAIN历史排序反馈，不保证当前患者改善。gain=code*scale/1000是邻居收益的展示近似，cosine=1-gap。
输出choice,basis,evidence_codes,reason。basis只能是preserve_hard_action、smooth_fallback_nonnegative_hard_gain、both_stop、reject_negative_hard_gain。
evidence_codes：硬动作必须包含hard_priority,maximum_average,positive_support；平滑动作包含maximum_average,positive_support,nonnegative_hard_guard；被选阶段最高分并列时另含tie_break；both_stop只用no_eligible_candidates；拒绝最高平滑候选只用negative_hard_guard。
reason一句简短中文，明确写出所选完整动作名或STOP，依据规则和提供的事实说明。支持病例由程序核验绑定，无需生成ID。/no_think"""
SYSTEM=LEGACY_SYSTEM+"\n注意：allowed_choices只有STOP不代表两个阶段都无候选。若rule_facts.smooth非空，仍须比较最高平滑候选并检查mean_hard_gain；为负时basis必须reject_negative_hard_gain及negative_hard_guard。stage的执行状态不是候选是否存在的判断依据。STOP理由可以说明拒绝执行原因，不必逐字包含STOP。"
PROMPT_VERSION='qwen-auto-rules-verified-v2'
BASES=('preserve_hard_action','smooth_fallback_nonnegative_hard_gain','both_stop','reject_negative_hard_gain')
EVIDENCE=('hard_priority','maximum_average','positive_support','nonnegative_hard_guard','tie_break','no_eligible_candidates','negative_hard_guard')


class ContextLengthError(RuntimeError):
    """Server context rejection is deterministic; do not repeat unchanged input."""


def short(value):
    if isinstance(value,float):
        if not math.isfinite(value):raise ValueError('Nonfinite prompt value')
        return float(format(value,'.4g'))
    if isinstance(value,list):return [short(v) for v in value]
    return value


def encoded_gains(rows,position):
    width=len(rows[0][position]) if rows else 0
    scales=[max(abs(r[position][j]) for r in rows) for j in range(width)]
    encoded=[]
    for row in rows:
        values=[]
        for value,scale in zip(row[position],scales):
            # Preserve exact zeros and the sign of every nonzero feedback.
            number=0 if value==0 else (1 if value>0 else -1)*max(1,int(round(abs(value)/scale*1000)))
            values.append(number)
        encoded.append(values)
    return short(scales),encoded


def compact_payload(payload):
    """Columnar display only: candidate eligibility/citations retain full precision."""
    fields=['score','mean_hard_gain','positive_support','event_positive_support',
        'negative_count','zero_count','positive_mass','negative_mass','worst_hard_gain',
        'query_after_probability']
    compact=dict(query=short_query(payload['query']),stage=payload['stage'],
        candidate_columns=fields,candidates={},neighbors={},
        neighbor_columns=['case_id','cosine_gap_1_minus_cosine','train_label','baseline_probability','baseline_weights','hard_codes','smooth_codes'],
        encoding='gain=code*column_scale/1000 (display approximation); zero/sign preserved; full precision controls eligibility. Cosine=1-gap. Candidate name binds direction/amplitude/modality.')
    for key,s in payload['choices'].items():
        values=dict(s)
        for old,new in (('mean_similarity','mean_cosine_gap'),('matching_threshold','threshold_cosine_gap')):
            values[new]=None if values.get(old) is None else 1-float(values[old])
        # Support IDs are redundant: every neighbor and signed gain is already
        # present. Full-precision support binding remains in validate()/audit.
        compact['candidates'][key]=[short(values.get(f)) for f in fields]
    for modality,group in payload['neighbors'].items():
        rows=group['rows'];hs,h=encoded_gains(rows,5);ss,s=encoded_gains(rows,6)
        compact['neighbors'][modality]=dict(action_columns=group['action_columns'],hard_scales=hs,smooth_scales=ss,
            rows=[[r[0],short(1-float(r[1])),r[2],short(r[3]),short(r[4]),h[i],s[i]] for i,r in enumerate(rows)])
        candidate=next((s for s in payload['choices'].values() if s.get('modality')==modality),None)
        if candidate is not None:
            compact['neighbors'][modality]['matching_gap_mean_threshold']=short([1-candidate['mean_similarity'],1-candidate['matching_threshold']])
    compact['derived']='nonevent_positive_support=positive_support-event_positive_support; post-action weights=normalize(original_weights*exp(signed_step at selected modality)); same-modality matching values appear once.'
    return compact


def short_query(query):return {k:short(v) for k,v in query.items()}


def rule_facts(hard,smooth):
    columns=['eligible','score','mean_hard_gain','positive_support','event_positive_support','nonevent_positive_support']
    def pack(stats):
        return {k:[bool(v['eligible']),repr(float(v['score'])),repr(float(v['mean_hard_gain'])),
            int(v['positive_support']),int(v['event_positive_support']),int(v['nonevent_positive_support'])] for k,v in stats.items() if v['eligible']}
    active_hard=pack(hard)
    return dict(columns=columns,hard=active_hard,smooth={} if active_hard else pack(smooth),tie_tolerance='1e-12',
        stage_note='Only eligible candidates in the active stage are listed; hard priority forbids soft comparison when hard exists. Full qualifications remain in local audit.',
        hard_eligible_count=sum(bool(v['eligible']) for v in hard.values()),
        direction_order=['UP_TABLE','DOWN_TABLE','UP_REPORT','DOWN_REPORT','UP_IMAGE','DOWN_IMAGE'])


def proof_codes(expected,trace):
    basis=expected['basis']
    if basis=='both_stop':return ['no_eligible_candidates']
    if basis=='reject_negative_hard_gain':return ['negative_hard_guard']
    codes=['hard_priority','maximum_average','positive_support'] if basis=='preserve_hard_action' else ['maximum_average','positive_support','nonnegative_hard_guard']
    if len(trace['comparison'][expected['source_policy']]['tied'])>1:codes.append('tie_break')
    return codes


def schema(payload):
    return dict(type='object',additionalProperties=False,required=['choice','basis','evidence_codes','reason'],properties=dict(
        choice=dict(type='string',enum=list(payload['choices'])+['STOP']),basis=dict(type='string',enum=list(BASES)),
        evidence_codes=dict(type='array',items=dict(type='string',enum=list(EVIDENCE)),minItems=1,maxItems=4),
        reason=dict(type='string',minLength=1,maxLength=600)))


def validate(value,payload,expected,trace):
    if not isinstance(value,dict) or set(value)!={'choice','basis','evidence_codes','reason'}:raise ValueError('Invalid decision fields')
    if value['choice']!=expected['candidate']:
        raise ValueError('Auto-rule violation: chose %s, but rule comparison requires %s (%s). Recheck score, hard priority, ties and smooth guard.'%(value['choice'],expected['candidate'],expected['basis']))
    if value['basis']!=expected['basis']:raise ValueError('Wrong rule basis: required '+expected['basis'])
    codes=value['evidence_codes'];required=proof_codes(expected,trace)
    if not isinstance(codes,list) or len(codes)!=len(required) or set(codes)!=set(required):raise ValueError('Wrong structured evidence: required '+','.join(required))
    reason=value['reason']
    if not isinstance(reason,str) or not reason.strip() or len(reason)>600:raise ValueError('Reason must be a nonempty explanation of the verified rule')
    if expected['candidate']!='STOP' and expected['candidate'] not in reason:raise ValueError('Reason must name the chosen full candidate')
    if expected['candidate']!='STOP':
        support=payload['choices'][expected['candidate']]['support_case_ids']
        if support!=expected['experience_ids']:raise ValueError('Bound positive support mismatch')
    return dict(expected,reason=reason,evidence_codes=codes,qwen_verified=True,prompt_version=PROMPT_VERSION)


class Client:
    def __init__(self,cfg,transport=None):
        self.settings=cfg['qwen'];self.cache=resolve(cfg['qwen_cache_dir']);self.transport=transport;self._tokenizer=None;self._legacy_index=None

    def check_budget(self,body):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer=AutoTokenizer.from_pretrained(self.settings['tokenizer_path'],local_files_only=True)
        count=len(self._tokenizer.apply_chat_template(body['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False))
        total=count+body['max_tokens']+1024
        if total>self.settings['context_length'] or count>self.settings.get('max_input_tokens',6000):
            raise ValueError('Local prompt budget exceeded: input=%d completion=%d reserve=1024 context=%d; no request sent'%(count,body['max_tokens'],self.settings['context_length']))
        return count

    def prompt(self,payload):
        compact=compact_payload(payload)
        compact.pop('candidates',None);compact.pop('candidate_columns',None)
        compact['rule_facts']=payload['rule_facts']
        compact['allowed_choices']=list(payload['choices'])+['STOP']
        compact['stage']='hard_selection' if payload['rule_facts']['hard'] else ('smooth_guard_check' if payload['rule_facts']['smooth'] else 'no_eligible_candidates')
        compact['stop_basis_note']='Use both_stop only when BOTH rule_facts tables are empty; an existing top smooth candidate with negative mean_hard_gain requires reject_negative_hard_gain.'
        if payload['rule_facts']['hard']:
            compact['neighbor_columns']=compact['neighbor_columns'][:-1]
            for group in compact['neighbors'].values():
                group.pop('smooth_scales',None)
                group['rows']=[row[:-1] for row in group['rows']]
            compact['off_stage_note']='Smooth feedback is not used in hard stage. Full feedback is kept in local audit.'
        return compact

    def body(self,payload,error=None):
        messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(self.prompt(payload),ensure_ascii=False,separators=(',',':')))]
        if error:messages.append(dict(role='user',content='上次输出未通过校验，请重新按schema选择。错误：'+error[:900]))
        return dict(model=self.settings['model'],temperature=0.0,seed=self.settings['seed'],max_tokens=self.settings['max_tokens'],
            chat_template_kwargs=dict(enable_thinking=False),messages=messages,
            response_format=dict(type='json_schema',json_schema=dict(name='prototype08_routing',strict=True,schema=schema(payload))))

    def request(self,body):
        if self.transport:return self.transport(body)
        count=self.check_budget(body)
        print('QWEN_REQUEST prompt=%s input_tokens=%d max_tokens=%d context=%d'%(PROMPT_VERSION,count,body['max_tokens'],self.settings['context_length']),flush=True)
        req=urllib.request.Request(self.settings['base_url'].rstrip('/')+'/chat/completions',data=json.dumps(body,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=self.settings['timeout']) as r:return json.load(r)
        except urllib.error.HTTPError as exc:
            message=exc.read(3000).decode('utf-8','replace')
            path=self.cache/'request_errors'/(digest(body)+'.json')
            write_json(path,dict(prompt_version=PROMPT_VERSION,local_input_tokens=count,body=body,http_status=exc.code,error=message))
            if exc.code==400 and any(x in message.lower() for x in ('context length','maximum context','reduce the length')):
                raise ContextLengthError('Qwen context rejected; local_input=%d; full request/error saved to %s; server error: %s'%(count,path,message)) from exc
            raise RuntimeError('Qwen HTTP %d: %s; diagnostic=%s'%(exc.code,message,path)) from exc

    def legacy_cache(self,payload,expected,trace):
        # Previously accepted v1 answers are reused only after full new-rule
        # validation with identical evidence, model settings and known prompt.
        if self._legacy_index is None:
            self._legacy_index={}
            for path in self.cache.glob('*.json'):
                cached=read(path);identity=cached.get('identity',{})
                known={'qwen-auto-rules-verified-v1':LEGACY_SYSTEM,PROMPT_VERSION:SYSTEM}
                if identity.get('prompt_version') not in known or identity.get('system')!=known[identity['prompt_version']] or identity.get('settings')!=self.settings:continue
                self._legacy_index.setdefault(digest(identity.get('payload')),[]).append((path,cached))
        for path,cached in self._legacy_index.get(digest(public_payload(payload)),[]):
            if cached['identity']['payload']!=public_payload(payload):continue
            try:decision=validate(cached['raw'],payload,expected,trace)
            except (ValueError,TypeError,KeyError):continue
            return decision,dict(cache_file=str(path),attempts=cached['attempts'],cache_hit=True,
                original_prompt_version=cached['identity']['prompt_version'],revalidated_under=PROMPT_VERSION)
        return None

    def choose(self,payload,expected,trace,context):
        # Every patient, including STOP, requires a real or cached validated Qwen reply.
        identity=dict(context=context,payload=public_payload(payload),settings=self.settings,system=SYSTEM,prompt_version=PROMPT_VERSION)
        path=self.cache/(digest(identity)+'.json')
        if path.exists():
            cached=read(path)
            if cached['identity']!=identity:raise ValueError('Qwen cache identity differs')
            decision=validate(cached['raw'],payload,expected,trace)
            return decision,dict(cache_file=str(path),attempts=cached['attempts'],cache_hit=True)
        legacy=self.legacy_cache(payload,expected,trace)
        if legacy is not None:return legacy
        error=None;attempts=[]
        for attempt in range(self.settings['retries']):
            value=None;content=None
            try:
                response=self.request(self.body(payload,error));content=response['choices'][0]['message']['content']
                value=json.loads(content);decision=validate(value,payload,expected,trace)
                attempts.append(dict(attempt=attempt+1,raw=value,response_content=content,accepted=True))
                write_json(path,dict(identity=identity,raw=value,attempts=attempts))
                return decision,dict(cache_file=str(path),attempts=attempts,cache_hit=False)
            except ContextLengthError:raise
            except Exception as exc:
                violation=type(exc).__name__+': '+str(exc)
                error=json.dumps(dict(violation=violation,required_choice=expected['candidate'],required_basis=expected['basis'],
                    required_evidence_codes=proof_codes(expected,trace),note='Keep already-correct fields; repair only the indicated error. Empty executable choices do not imply both_stop.'),ensure_ascii=False,separators=(',',':'))
                attempts.append(dict(attempt=attempt+1,raw=value,response_content=content,accepted=False,error=error))
        failure=self.cache/'rejected'/(digest(identity)+'.json')
        write_json(failure,dict(identity=identity,attempts=attempts))
        raise RuntimeError('Qwen failed Auto-rule verification; no program-action fallback. Attempts saved to %s: %s'%(failure,error))

    def preflight(self):
        from .policy import decide
        p=dict(query=dict(case_id='synthetic_preflight'),stage='none',choices={},neighbors={},neighbor_ids={m:[] for m in ('table','text','image')},rule_facts=rule_facts({},{}))
        expected,trace=decide(p,{}, {},dict(minimum_support=2,gain_epsilon=1e-12))
        response=self.request(self.body(p));validate(json.loads(response['choices'][0]['message']['content']),p,expected,trace)
