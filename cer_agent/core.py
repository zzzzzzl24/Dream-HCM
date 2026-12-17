"""CPU float32 replay: frozen Dream-HCM projections, router and prediction head."""
import numpy as np
import torch
from torch import nn
from dream_hcm.models.fusion import Router
from .common import NAMES,ACTIONS


class Core(nn.Module):
    def __init__(self,dimensions,hidden,temperature):
        super().__init__()
        self.projections=nn.ModuleList([nn.Sequential(nn.Linear(d,hidden),nn.LayerNorm(hidden),nn.ReLU()) for d in dimensions])
        self.router=Router(hidden,temperature)
        self.head=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))


class Environment:
    def __init__(self,core,a):
        self.core=core.cpu().eval().requires_grad_(False)
        self.ids=np.asarray(a['case_id']).astype(str)
        with torch.no_grad():
            self.z=torch.stack([p(torch.as_tensor(a['h_'+m],dtype=torch.float32)) for m,p in zip(NAMES,core.projections)],1)
            self.logits=core.router.net(self.z.flatten(1))/core.router.temperature
        self.base=[self.result(i) for i in range(len(self.ids))]

    @torch.no_grad()
    def result(self,i,action='STOP',step=0.):
        if action not in ACTIONS+('STOP',):raise ValueError('Unknown route action')
        if not np.isfinite(step) or (action!='STOP' and step<=0) or (action=='STOP' and step!=0):raise ValueError('Invalid explicit offset')
        delta=torch.zeros(3)
        if action!='STOP':
            j=ACTIONS.index(action);delta[j//2]=(1 if j%2==0 else -1)*step
        w=(self.logits[i]+delta).softmax(-1)
        p=self.core.head((self.z[i]*w[:,None]).sum(0)).squeeze().sigmoid()
        return dict(probability=float(p),weights=w.tolist())
