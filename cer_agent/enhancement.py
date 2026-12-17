"""Patient-specific, bounded neighbor residuals; frozen fusion_C core."""
import numpy as np
import torch
from torch import nn
from .common import NAMES,FEATURE_MODALITIES as INDEX_MODALITIES
from .experience import features
from .core import Environment


class NeighborIndex:
    def __init__(self,train):
        self.ids=np.asarray(train['case_id']).astype(str)
        if len(set(self.ids))!=len(self.ids):raise ValueError('Duplicate TRAIN IDs')
        self.x={m:features(train,m) for m in INDEX_MODALITIES}

    def lookup(self,query,k=5):
        result={}
        for m in INDEX_MODALITIES:
            q=features(query,m);indices=[];similarities=[];masks=[]
            for i,x in enumerate(q):
                score=self.x[m]@x;available=np.flatnonzero(self.ids!=str(query['case_id'][i]))
                chosen=available[np.argsort(-score[available],kind='stable')[:k]];n=len(chosen)
                indices.append(np.pad(chosen,(0,k-n)));similarities.append(np.pad(np.clip(score[chosen],-1,1),(0,k-n)))
                masks.append(np.arange(k)<n)
            result[m]=dict(indices=np.asarray(indices,dtype=np.int64),similarities=np.asarray(similarities,dtype=np.float32),mask=np.asarray(masks,dtype=bool))
        return result


@torch.no_grad()
def project(core,a,device):
    core.eval()
    return torch.stack([p(torch.as_tensor(a['h_'+m],dtype=torch.float32,device=device)) for m,p in zip(NAMES,core.projections)],1).detach()


class NeighborResidual(nn.Module):
    def __init__(self,hidden,heads,cap,bias):
        super().__init__();self.heads=heads;self.width=hidden//heads;self.cap=cap
        self.q=nn.Linear(hidden,hidden,bias=False);self.k=nn.Linear(hidden,hidden,bias=False);self.v=nn.Linear(hidden,hidden,bias=False)
        self.delta=nn.Linear(hidden,hidden,bias=False)
        self.gate=nn.Sequential(nn.Linear(hidden*2+3,32),nn.ReLU(),nn.Linear(32,1))
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.gate[-1].weight);nn.init.constant_(self.gate[-1].bias,bias)

    def forward(self,query,neighbors,similarities,mask):
        b,k,d=neighbors.shape;h=self.heads
        q=self.q(query).reshape(b,h,self.width)
        keys=self.k(neighbors).reshape(b,k,h,self.width).transpose(1,2)
        values=self.v(neighbors).reshape(b,k,h,self.width).transpose(1,2)
        logits=(q[:,:,None,:]*keys).sum(-1)/(self.width**.5)
        weights=logits.masked_fill(~mask[:,None,:],torch.finfo(logits.dtype).min).softmax(-1)*mask[:,None,:]
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        reference=(weights[:,:,:,None]*values).sum(2).reshape(b,d)
        count=mask.sum(-1).clamp_min(1);mean=(similarities*mask).sum(-1)/count
        variance=(((similarities-mean[:,None])**2)*mask).sum(-1)/count
        maximum=similarities.masked_fill(~mask,-1.).max(-1).values
        state=torch.cat((query,reference,torch.stack((mean,variance,maximum),-1)),1)
        beta=self.cap*self.gate(state).sigmoid().squeeze(-1)*mask.any(-1)
        delta=self.delta(reference-query)
        # The residual direction may learn freely, but its norm is bounded relative
        # to the patient's own representation; no replacement by neighbor labels.
        limit=query.norm(dim=-1,keepdim=True).detach()/delta.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        delta=delta*limit.clamp(max=1.)
        update=beta[:,None]*delta
        relative=update.norm(dim=-1)/query.norm(dim=-1).clamp_min(1e-6)
        return query+update,dict(beta=beta,relative=relative,attention=weights.mean(1))


class NeighborModel(nn.Module):
    def __init__(self,core,cfg):
        super().__init__();self.core=core.eval().requires_grad_(False)
        e=cfg['experiment']['enhancement'];hidden=cfg['model']['fusion']['hidden_dim']
        self.enhancers=nn.ModuleList([NeighborResidual(hidden,e['heads'],e['gate_cap'],e['gate_bias']) for _ in INDEX_MODALITIES])

    def train(self,mode=True):
        super().train(mode);self.core.eval();return self

    def forward(self,z,train_z,lookup,indices):
        updated=[];beta=[];relative=[];attention=[]
        for j,m in enumerate(INDEX_MODALITIES):
            group=lookup[m];idx=group['indices'][indices]
            value,aux=self.enhancers[j](z[indices,j],train_z[idx,j],group['similarities'][indices],group['mask'][indices])
            updated.append(value);beta.append(aux['beta']);relative.append(aux['relative']);attention.append(aux['attention'])
        updated.append(z[indices,2]);new_z=torch.stack(updated,1)
        route_logits=self.core.router.net(new_z.flatten(1))/self.core.router.temperature
        weights=route_logits.softmax(-1);logits=self.core.head((new_z*weights[:,:,None]).sum(1)).squeeze(-1)
        return dict(logits=logits,z=new_z,weights=weights,beta=torch.stack(beta,1),relative=torch.stack(relative,1),attention=torch.stack(attention,1))


def tensors(lookup,device):
    return {m:{k:torch.as_tensor(v,device=device) for k,v in group.items()} for m,group in lookup.items()}


class EnhancedEnvironment(Environment):
    def __init__(self,model,train,query,lookup):
        model=model.cpu().eval().requires_grad_(False);self.core=model.core;self.ids=np.asarray(query['case_id']).astype(str)
        train_z=project(self.core,train,torch.device('cpu'));z=project(self.core,query,torch.device('cpu'));look=tensors(lookup,torch.device('cpu'))
        values=[];betas=[];changes=[];attentions=[]
        with torch.no_grad():
            for idx in torch.arange(len(z)).split(128):
                out=model(z,train_z,look,idx);values.append(out['z']);betas.append(out['beta']);changes.append(out['relative']);attentions.append(out['attention'])
            self.z=torch.cat(values);self.beta=torch.cat(betas).numpy();self.relative=torch.cat(changes).numpy();self.attention=torch.cat(attentions).numpy()
            self.logits=self.core.router.net(self.z.flatten(1))/self.core.router.temperature
        self.base=[self.result(i) for i in range(len(self.ids))]
