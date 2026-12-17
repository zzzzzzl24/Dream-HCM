"""Source-bound frozen features; original cohorts, checkpoint/table_C branches."""
import json
import numpy as np
import torch
from transformers import AutoTokenizer
from dream_hcm.data.cohort import load_case_frame
from dream_hcm.fusion_utils import pair_splits,validate_sources,make_pair_loader
from dream_hcm.train_fusion import build_fusion
from cro_agent.train_table import fold_data
from .common import ROOT,NAMES,resolve,sha,digest
from .core import Core


def branch_sources(cfg,frame,columns,fold):
    paths,states=validate_sources(cfg,frame,columns,fold,('text','image'))
    path=resolve(cfg['table_dir'])/'table_C'/('fold_%d'%fold)/'table_best.pt'
    table=torch.load(path,map_location='cpu',weights_only=True);splits=fold_data(frame,cfg,fold)
    fmt=table.get('format')
    allowed=(fmt=='agent1-c-additive-v2' and table.get('group')=='C') or (fmt=='agent1-table-v1' and table.get('group') in ('B','C'))
    if not allowed or table.get('fold')!=fold or table.get('seed')!=42+fold:raise ValueError('Unexpected Table C format/fold/seed')
    if table.get('train_case_ids')!=splits['train'].case_id.tolist() or table.get('valid_case_ids')!=splits['valid'].case_id.tolist():raise ValueError('Table C cohort changed')
    if table.get('settings',{}).get('model')!=cfg['model']['table']:raise ValueError('Table C model settings changed')
    paths['table']=path;states['table']=table
    return paths,states


def sources(cfg,fold):
    frame,columns=load_case_frame(cfg)
    splits=pair_splits(frame,cfg,NAMES,fold)
    if cfg.get('checkpoints'):
        from . import checkpoints
        return checkpoints.sources(cfg,fold,frame,splits)
    paths,states=branch_sources(cfg,frame,columns,fold)
    weight=resolve(cfg['fusion_dir'])/('fold_%d'%fold)/'fusion_best.pt'
    saved=torch.load(weight,map_location='cpu',weights_only=True)
    expected=dict(fold=fold,group='tableC_image_report',source_sha256={m:sha(paths[m]) for m in NAMES},
        dataset_sha256=frame.attrs['dataset_sha256'],splits={p:a.case_id.tolist() for p,a in splits.items()},
        fusion_settings=cfg['train']['stages']['fusion'],fusion_model=cfg['model']['fusion'],
        weight_decay=cfg['train']['weight_decay'],amp=cfg['train']['amp'])
    if saved.get('format')!='trimodal-emoe-checkpoint-tableC-v1' or saved.get('signature') != expected:raise ValueError('Fusion settings or sources differ')
    for left,right in (('train','valid'),('train','external'),('valid','external')):
        if set(splits[left].case_id)&set(splits[right].case_id) or set(splits[left].center)&set(splits[right].center):raise ValueError('Cohort leakage')
    fixed = set(cfg['data']['internal_centers']) - set(cfg['data']['validation_centers'])
    if (len(splits['external']) != cfg['cohort_checks']['external']
            or int(splits['external'].label.sum()) != cfg['cohort_checks']['events']
            or not fixed.issubset(splits['train'].center)):
        raise ValueError('Unexpected cohorts')
    native=list((ROOT/'dream_hcm').rglob('*.py'))+list((ROOT/'cro_agent').glob('*.py'))+[ROOT/'cer_agent/data.py']
    tokenizer=[p for p in resolve(cfg['model']['text']['pretrained']).iterdir() if p.is_file() and p.suffix in ('.json','.txt','.model','.vocab')]
    source=dict(fold=fold,branches=expected['source_sha256'],fusion=sha(weight),fusion_metrics=sha(weight.parent/'fusion_metrics.json'),dataset=frame.attrs['dataset_sha256'],
        code={str(p.relative_to(ROOT)):sha(p) for p in sorted(native)},tokenizer={p.name:sha(p) for p in sorted(tokenizer)},
        ids={p:a.case_id.tolist() for p,a in splits.items()},labels={p:a.label.astype(int).tolist() for p,a in splits.items()},
        centers={p:a.center.tolist() for p,a in splits.items()},data=cfg['data'],preprocess=cfg['preprocess'],model=cfg['model'],amp=cfg['train']['amp'])
    return splits,paths,states,saved,source


def cache_path(cfg,fold,part):return resolve(cfg['experiment']['cache_dir'])/('fold_%d'%fold)/(part+'.npz')


def read_cache(cfg,fold,part,source):
    with np.load(cache_path(cfg,fold,part),allow_pickle=False) as z:
        if json.loads(str(z['metadata']))!=dict(source=digest(source),part=part):raise ValueError('Feature source changed')
        a={k:z[k].copy() for k in z.files if k!='metadata'}
    for key,ref in (('case_id','ids'),('label','labels'),('center','centers')):
        if a[key].tolist()!=source[ref][part]:raise ValueError('Feature cohort changed')
    if len(set(a['case_id']))!=len(a['case_id']):raise ValueError('Duplicate patients')
    for m in NAMES:
        if a['h_'+m].ndim!=2 or not np.isfinite(a['h_'+m]).all():raise ValueError('Invalid native features')
    return a


def core(cfg,saved,a):
    value=Core([a['h_'+m].shape[1] for m in NAMES],cfg['model']['fusion']['hidden_dim'],cfg['model']['fusion']['temperature'])
    value.load_state_dict(saved['trainable_model'],strict=True)
    return value.eval().requires_grad_(False)


def prepare(cfg,fold,parts,device):
    splits,paths,states,saved,source=sources(cfg,fold)
    needed=[]
    for part in parts:
        if cache_path(cfg,fold,part).exists():read_cache(cfg,fold,part,source);print('REUSE features',fold,part,flush=True)
        else:needed.append(part)
    if not needed:return
    if device.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('Feature extraction requires a free CUDA GPU')
    native,processor=build_fusion(cfg,paths,states,fold,device);native.eval().requires_grad_(False)
    tokenizer=AutoTokenizer.from_pretrained(resolve(cfg['model']['text']['pretrained']),local_files_only=True)
    for part in needed:
        rows={k:[] for k in ('case_id','label','center')};features={m:[] for m in NAMES}
        loader=make_pair_loader(splits[part],cfg,processor,NAMES,False,tokenizer)
        with torch.no_grad():
            for batch in loader:
                moved={k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}
                with torch.autocast(device_type='cuda',enabled=cfg['train']['amp']):
                    outputs=(native.table(moved['table']),native.text(moved['input_ids'],moved['attention_mask']),native.image(moved['image']))
                for m,(_,h) in zip(NAMES,outputs):features[m].append(h.detach().float().cpu().numpy())
                rows['case_id'].extend(map(str,batch['case_id']));rows['label'].extend(batch['label'].long().tolist());rows['center'].extend(map(str,batch['center']))
                print('EXTRACT',fold,part,len(rows['case_id']),len(splits[part]),flush=True)
        values={k:np.asarray(v) for k,v in rows.items()};values.update({'h_'+m:np.concatenate(features[m]) for m in NAMES})
        path=cache_path(cfg,fold,part);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,metadata=np.array(json.dumps(dict(source=digest(source),part=part))),**values);tmp.replace(path)
        read_cache(cfg,fold,part,source)
