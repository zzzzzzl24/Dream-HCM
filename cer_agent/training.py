"""Train neighbor modules only; every epoch eligible, strict internal AUROC."""
import fcntl
import json
import torch
from torch.nn import functional as F
from . import data
from .common import code_identity,digest,sha,scores,save_torch,write_json
from .enhancement import NeighborIndex,NeighborModel,project,tensors


def training_config(cfg):
    # Only training-affecting settings: action K and output locations never alter learned weights.
    return dict(base={k:v for k,v in cfg.items() if k!='experiment'},
        feature_k=cfg['experiment']['feature_k'],enhancement=cfg['experiment']['enhancement'])


def signature(cfg,fold,source):return dict(code=code_identity(),cfg=digest(training_config(cfg)),fold=fold,seed=42+fold,source=digest(source))


def model_path(output,fold):return output/'models'/('fold_%d'%fold)/'best.pt'


@torch.no_grad()
def probabilities(model,z,train_z,lookup,batch):
    model.eval();values=[]
    for idx in torch.arange(len(z),device=z.device).split(batch):values.append(model(z,train_z,lookup,idx)['logits'].sigmoid().cpu())
    return torch.cat(values).numpy()


def fit(cfg,output,fold,device):
    _,_,_,saved,source=data.sources(cfg,fold)
    train=data.read_cache(cfg,fold,'train',source);valid=data.read_cache(cfg,fold,'valid',source)
    expected=signature(cfg,fold,source);directory=model_path(output,fold).parent;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'train.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=directory/'metrics.json'
        if marker.exists():
            old=json.loads(marker.read_text())
            if old['signature']!=expected or old['best_sha256']!=sha(directory/'best.pt'):raise ValueError('Completed neighbor training changed')
            print('REUSE trained enhancement',fold,flush=True);return
        torch.manual_seed(42+fold)
        if device.type=='cuda':torch.cuda.manual_seed_all(42+fold)
        model=NeighborModel(data.core(cfg,saved,train),cfg).to(device)
        z=project(model.core,train,device);vz=project(model.core,valid,device)
        index=NeighborIndex(train);lookup=tensors(index.lookup(train,cfg['experiment']['feature_k']),device);vlookup=tensors(index.lookup(valid,cfg['experiment']['feature_k']),device)
        e=cfg['experiment']['enhancement'];y=torch.as_tensor(train['label'],dtype=torch.float32,device=device)
        optimizer=torch.optim.AdamW(model.enhancers.parameters(),lr=e['lr'],weight_decay=e['weight_decay'])
        start=1;best=None;stale=0;history=[];last=directory/'last.pt'
        if last.exists():
            state=torch.load(last,map_location='cpu',weights_only=True)
            if state['signature']!=expected:raise ValueError('Neighbor resume signature changed')
            model.enhancers.load_state_dict(state['enhancers']);optimizer.load_state_dict(state['optimizer'])
            start=state['epoch']+1;best=state['best'];stale=state['stale'];history=state['history']
            torch.set_rng_state(state['rng'].cpu())
            if state['cuda_rng'] and device.type=='cuda':torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        else:save_torch(directory/'initial.pt',dict(signature=expected,enhancers=model.enhancers.state_dict()))
        for epoch in range(start,e['epochs']+1):
            if stale>=e['patience']:break
            model.train();order=torch.randperm(len(y),generator=torch.Generator().manual_seed(42+fold+epoch*10000)).to(device)
            losses=[];changes=[]
            for idx in order.split(e['batch_size']):
                optimizer.zero_grad(set_to_none=True);out=model(z,z,lookup,idx)
                task=F.binary_cross_entropy_with_logits(out['logits'],y[idx]);penalty=out['relative'].square().mean()
                loss=task+e['residual_penalty']*penalty
                if not torch.isfinite(loss):raise ValueError('Nonfinite enhancement loss')
                loss.backward();optimizer.step();losses.append(float(task.detach())*len(idx));changes.append(float(penalty.detach())*len(idx))
            p=probabilities(model,vz,z,vlookup,e['batch_size']);measured=scores(valid['label'],p,saved['threshold'])
            auc=measured['auroc'];history.append(dict(epoch=epoch,train_bce=sum(losses)/len(y),train_relative_penalty=sum(changes)/len(y),valid=measured))
            if best is None or auc>best:
                best=auc;stale=0
                save_torch(directory/'best.pt',dict(signature=expected,epoch=epoch,enhancers={k:v.detach().cpu().clone() for k,v in model.enhancers.state_dict().items()},valid=measured))
            else:stale+=1
            save_torch(last,dict(signature=expected,epoch=epoch,enhancers=model.enhancers.state_dict(),optimizer=optimizer.state_dict(),best=best,stale=stale,history=history,
                rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []))
            write_json(directory/'history.json',history)
            print('ENHANCE fold=%d epoch=%d valid=%.5f best=%.5f'%(fold,epoch,auc,best),flush=True)
        selected=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
        write_json(marker,dict(signature=expected,best_epoch=selected['epoch'],valid=selected['valid'],best_sha256=sha(directory/'best.pt'),
            trainable_parameters=sum(p.numel() for p in model.enhancers.parameters()),frozen_core_parameters=sum(p.numel() for p in model.core.parameters())))


def restored(cfg,output,fold,train,saved,source):
    if cfg.get('checkpoints'):
        from . import checkpoints
        path = checkpoints.weight(cfg,fold)
        _,spec = checkpoints.specification(cfg,fold)
        if sha(path) != spec['sha256'][f'CER-agent/fold_{fold}/best.pt']:
            raise ValueError('CER checkpoint changed')
        selected=torch.load(path,map_location='cpu',weights_only=True)
    else:
        selected=torch.load(model_path(output,fold),map_location='cpu',weights_only=True)
        if selected['signature']!=signature(cfg,fold,source):raise ValueError('Trained enhancement source/config/code changed')
    model=NeighborModel(data.core(cfg,saved,train),cfg);model.enhancers.load_state_dict(selected['enhancers'],strict=True)
    return model.eval(),selected
