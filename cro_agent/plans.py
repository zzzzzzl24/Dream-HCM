"""Safe, deterministic feature plans. No generated Python is executed."""
import hashlib
import json
import re
import numpy as np
import pandas as pd
from dream_hcm.data.table import TablePreprocessor


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def dictionary(columns):
    # Units are descriptive metadata only; candidate expressions do not use them as a gate.
    units = {'age_years': 'year', 'height_cm': 'cm', 'weight_kg': 'kg', 'bmi': 'kg/m2',
             'bsa': 'm2', 'lv_mass': 'g', 'sbp': 'mmHg', 'dbp': 'mmHg', 'heart_rate': 'bpm',
             'maximal_wall_thickness_mm': 'mm'}
    fields = []
    for i, name in enumerate(columns):
        unit = units.get(name)
        if name in ['lvef', 'rvef', 'laef', 'raef']: unit = 'percent'
        if re.fullmatch(r'(lv|rv|la|ra)_(edv|esv|sv)', name) or name in ['la_volume_min','la_volume_max','ra_volume_min','ra_volume_max']: unit = 'mL'
        fields.append({'id': 'f%03d' % i, 'name': name, 'unit': unit,
                       'unit_status': 'mapped_from_column_name_unverified' if unit else 'unknown'})
    return fields


def identity(fields):
    return {'keep_raw': [f['id'] for f in fields], 'phenotypes': []}


def feature_signature(plan):
    # Descriptions and phenotype names do not create a new numerical feature set.
    expressions=sorted(json.dumps(p['expression'],sort_keys=True) for p in plan['phenotypes'])
    return digest({'raw':sorted(plan['keep_raw']),'expressions':expressions})


def validate(plan, fields, mode=None, minimum=30):
    if not isinstance(plan, dict) or set(plan) != {'keep_raw','phenotypes'}:
        raise ValueError('Plan requires exactly keep_raw and phenotypes')
    lookup = {f['id']: f for f in fields}
    raw = plan['keep_raw']; ps = plan['phenotypes']
    if not isinstance(raw,list) or not all(isinstance(x,str) for x in raw) or len(raw)!=len(set(raw)) or not set(raw)<=set(lookup):
        raise ValueError('Unknown/duplicate raw fields')
    if len(raw)<min(minimum,len(fields)): raise ValueError('Too few raw fields')
    if not isinstance(ps,list): raise ValueError('Phenotypes must be a list')
    if mode not in (None,'B'): raise ValueError('Only B search mode is configured')
    if mode=='B' and ps: raise ValueError('B cannot add phenotypes')
    names=set(); exprs=set()
    for p in ps:
        if not isinstance(p,dict) or set(p)!={'id','expression','rationale'}: raise ValueError('Phenotype requires id, expression, rationale')
        if not isinstance(p['id'],str) or not re.fullmatch('[a-z][a-z0-9_]{0,47}',p['id']) or p['id'] in names: raise ValueError('Invalid phenotype id')
        if not isinstance(p['rationale'],str) or not 1<=len(p['rationale'])<=1000: raise ValueError('Clinical rationale required')
        names.add(p['id']); used=set()
        def walk(node,depth=0):
            if not isinstance(node,dict) or depth>3: raise ValueError('Expression too deep/invalid')
            if set(node)=={'field'}:
                f=lookup.get(node['field'])
                if f is None: raise ValueError('Unknown field ID: '+str(node['field']))
                used.add(node['field']); return
            if set(node)!={'op','args'} or node['op'] not in ('add','subtract','multiply','divide','abs'): raise ValueError('Unsupported expression')
            args=node['args']; op=node['op']
            if not isinstance(args,list) or len(args)!=(1 if op=='abs' else 2): raise ValueError('Invalid arity')
            for a in args:walk(a,depth+1)
            return
        walk(p['expression'])
        expr=p['expression']
        # Catch observed, concrete misdefinitions; this does not replace clinical review.
        if expr.get('op')=='divide' and all(set(a)=={'field'} for a in expr['args']):
            source=[lookup[a['field']]['name'] for a in expr['args']]
            if source==['weight_kg','height_cm'] and re.search(r'BMI|体重指数',p['rationale'],re.I):
                raise ValueError('Clinical definition error: weight/height is not BMI; do not rename simple ratios as established indices')
            if all(re.fullmatch(r'(lv|rv)_(edv|esv|sv)',n) for n in source) and re.search(r'(计算|定义|得到).{0,16}(射血分数|LVEF|RVEF)',p['rationale'],re.I):
                raise ValueError('Clinical definition error: a simple volume ratio is not the stated ejection fraction; describe the actual expression')
        if not 2<=len(used)<=3: raise ValueError('Use 2-3 distinct source variables')
        if set(p['expression'])=={'field'}: raise ValueError('A copied raw field is not a phenotype')
        h=digest(p['expression'])
        if h in exprs: raise ValueError('Duplicate expression')
        exprs.add(h)
    return {'keep_raw':[f['id'] for f in fields if f['id'] in raw], 'phenotypes': sorted(ps,key=lambda p:p['id'])}


class FeatureProcessor:
    def __init__(self, fields, plan, max_missing=0.2):
        self.fields=fields; self.plan=validate(plan,fields,minimum=1); self.max_missing=max_missing; self.prep=None

    def raw(self,frame):
        names={f['id']:f['name'] for f in self.fields}
        values={key:pd.to_numeric(frame[name],errors='coerce').to_numpy(dtype=np.float64) for key,name in names.items()}
        def calc(node):
            if 'field' in node: return values[node['field']]
            args=[calc(x) for x in node['args']]; op=node['op']
            with np.errstate(all='ignore'):
                if op=='abs': result=np.abs(args[0])
                elif op=='add': result=args[0]+args[1]
                elif op=='subtract': result=args[0]-args[1]
                elif op=='multiply': result=args[0]*args[1]
                else: result=np.divide(args[0],args[1],out=np.full_like(args[0],np.nan),where=np.abs(args[1])>1e-12)
            return np.where(np.isfinite(result),result,np.nan)
        out={k:np.where(np.isfinite(values[k]),values[k],np.nan) for k in self.plan['keep_raw']}
        for p in self.plan['phenotypes']: out['p_'+p['id']]=calc(p['expression'])
        return pd.DataFrame(out,index=frame.index)

    def fit(self,frame):
        raw=self.raw(frame)
        for p in self.plan['phenotypes']:
            v=raw['p_'+p['id']]
            if v.isna().mean()>self.max_missing or v.dropna().nunique()<2:
                raise ValueError('Phenotype invalid/missing/constant in fitting data: '+p['id'])
        self.prep=TablePreprocessor(raw.columns).fit(raw)
        return self

    def transform(self,frame):
        if self.prep is None: raise RuntimeError('Fit processor first')
        return self.prep.transform(self.raw(frame))

    def state_dict(self):
        return dict(version='agent1-v1',fields=self.fields,plan=self.plan,max_missing=self.max_missing,preprocessor=self.prep.state_dict())

    @classmethod
    def from_state_dict(cls,state):
        if state['version']!='agent1-v1': raise ValueError('Unsupported processor version')
        obj=cls(state['fields'],state['plan'],state['max_missing']);obj.prep=TablePreprocessor.from_state_dict(state['preprocessor']);return obj
