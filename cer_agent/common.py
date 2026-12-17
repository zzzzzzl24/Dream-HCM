"""Package-local configuration, fingerprints and numerical conventions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
import torch
from dream_hcm.utils import resolve, sha256 as sha
from dream_hcm.metrics import classification_metrics

PACKAGE=Path(__file__).resolve().parent
ROOT=PACKAGE.parent
NAMES=('table','text','image')
FEATURE_MODALITIES=('table','text')
INDEX_MODALITIES=NAMES
ACTIONS=('UP_TABLE','DOWN_TABLE','UP_REPORT','DOWN_REPORT','UP_IMAGE','DOWN_IMAGE')
ACTIVE_ACTIONS=ACTIONS
ACTION_MODALITY={a:NAMES[i//2] for i,a in enumerate(ACTIONS)}

def step_key(step):return format(float(step),'.6g')

def read(path):return json.loads(Path(path).read_text())

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)
def scores(y,p,threshold):
    return dict(brier=float(np.mean((np.asarray(y)-np.asarray(p))**2)),**classification_metrics(y,p,threshold))
def policy_config():return config()['policy']
def config(path='configs/cer.yaml'):
    cfg=yaml.safe_load(resolve(path).read_text())
    q=cfg['qwen']
    if q['retries']<1 or q['timeout']<=0 or q['temperature']!=0 or q['max_tokens']<64:raise ValueError('Invalid Qwen settings')
    if not 1<=q['max_input_tokens']<=q['context_length']-q['max_tokens']-1024:raise ValueError('Invalid context budget')
    return cfg

def save_torch(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.pt');torch.save(value,tmp);tmp.replace(p)

def code_identity():
    paths = [p for name in ('cer_agent','cro_agent','dream_hcm') for p in (ROOT/name).rglob('*.py')]
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}
