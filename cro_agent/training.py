"""Small-MLP training workers; search jobs receive training-region data only."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from dream_hcm.models.table import TableBranch
from dream_hcm.metrics import classification_metrics
from dream_hcm.utils import seed_all
from .plans import FeatureProcessor


def atomic_json(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));os.replace(t,p)


def predict(model,x,device,amp=False):
    model.eval(); out=[]
    with torch.no_grad():
        for start in range(0,len(x),256):
            with torch.autocast(device_type=device.type,enabled=amp and device.type=='cuda'):
                logits,_=model(torch.from_numpy(x[start:start+256]).to(device))
            # Match historical table probability precision, including fp16 ties.
            out.extend(logits.sigmoid().cpu().tolist())
    return np.asarray(out,dtype=float)


def fit_model(train,valid,fields,plan,settings,seed,device_name,epochs=None):
    torch.set_num_threads(2);seed_all(seed);device=torch.device(device_name)
    processor=FeatureProcessor(fields,plan,settings['max_phenotype_missing']).fit(train)
    x=processor.transform(train);y=train.label.to_numpy(dtype=np.float32)
    xv=processor.transform(valid) if valid is not None else None
    model=TableBranch(x.shape[1],**settings['model']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    amp=settings['amp'] and device.type=='cuda'
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=settings['batch_size'],shuffle=True,num_workers=0)
    best=-float('inf');best_state=None;best_epoch=0;stale=0;history=[]
    for epoch in range(1,(epochs or settings['epochs'])+1):
        model.train();total=0.0
        for xb,yb in loader:
            xb=xb.to(device);yb=yb.to(device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                logits,_=model(xb);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,yb)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            total+=loss.item()*len(yb)
        row={'epoch':epoch,'train_loss':total/len(train)}
        if valid is not None:
            scores=predict(model,xv,device,amp);metrics=classification_metrics(valid.label,scores,0.5)
            auc=metrics['auroc']
            if auc is None: raise ValueError('Early-stop set has only one class')
            row['valid']=metrics
            if auc>best:
                best=auc;best_epoch=epoch;stale=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale+=1
        history.append(row)
        if valid is not None and stale>=settings['patience']:break
    if valid is not None:model.load_state_dict(best_state)
    else:best_epoch=epoch
    return model,processor,best_epoch,history


def search_worker(job):
    """Use the outer validation center for candidate and epoch selection."""
    path=Path(job['path']); cached=path/'result.json'
    if cached.exists():return json.loads(cached.read_text())
    try:
        r=job['r'];q=job['q']
        assert set(r.case_id).isdisjoint(q.case_id)
        protocol=job.get('selection_protocol','inner-stop-refit-v1')
        if protocol=='outer-valid-best-auroc-v1':
            m,p,epoch,history=fit_model(r,q,job['fields'],job['plan'],job['settings'],job['seed'],job['device'])
            provenance={'train_ids':r.case_id.tolist(),'q_ids':q.case_id.tolist(),
                        'plan':job['plan'],'selection_protocol':protocol}
        else:
            raise ValueError('Unknown search selection protocol: '+str(protocol))
        train_probability=predict(m,p.transform(r),torch.device(job['device']),job['settings']['amp'])
        probability=predict(m,p.transform(q),torch.device(job['device']),job['settings']['amp'])
        train_metrics=classification_metrics(r.label,train_probability,0.5)
        metrics=classification_metrics(q.label,probability,0.5)
        path.mkdir(parents=True,exist_ok=True)
        train_pred=r[['case_id','center','label']].copy()
        train_pred['probability']=train_probability
        train_pred.to_csv(path/'train_predictions.csv',index=False)
        pred=q[['case_id','center','label']].copy();pred['probability']=probability;pred.to_csv(path/'predictions.csv',index=False)
        result={'status':'ok','seed':job['seed'],'center':job['center'],'epoch':epoch,
                'train_metrics':train_metrics,'metrics':metrics}
        if protocol=='outer-valid-best-auroc-v1':
            if abs(max(row['valid']['auroc'] for row in history)-metrics['auroc'])>1e-12:
                raise RuntimeError('Best epoch AUROC disagrees with saved model')
            atomic_json(path/'table_history.json',history)
            state={'format':'agent1-table-v1','stage':'table',
                   'selection_protocol':protocol,'model':{k:v.detach().cpu().clone()
                   for k,v in m.state_dict().items()},'processor':p.state_dict(),
                   'settings':job['settings'],'seed':job['seed'],'epoch':epoch,
                   'plan_hash':job['plan_hash'],'train_case_ids':r.case_id.tolist(),
                   'valid_case_ids':q.case_id.tolist()}
            temporary=path/'table_best.pt.tmp';torch.save(state,temporary)
            os.replace(temporary,path/'table_best.pt')
        atomic_json(path/'provenance.json',provenance)
    except ValueError as e:
        result={'status':'rejected','seed':job['seed'],'center':job['center'],'error':str(e)}
    atomic_json(cached,result)
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return result


def load_clinical_checkpoint(checkpoint,device='cpu'):
    """Public inference/future fusion hook, including the exact fitted processor."""
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['format']!='agent1-table-v1':raise ValueError('Not an Agent1 checkpoint')
    processor=FeatureProcessor.from_state_dict(state['processor'])
    model=TableBranch(len(processor.prep.columns),**state['settings']['model'])
    model.load_state_dict(state['model']);model.to(device).eval()
    return model,processor,state
