"""Only sampled training pairs carry contrastive labels. The deployed policy is unchanged."""
import csv
import json
import torch.nn as nn
import torch.nn.functional as F

from afas.lattice import TRAIN, EXTRA, ROOT, DATA
from afas import network as rf
import numpy as np
import torch

TEMP = .1
WEIGHT = .1
GROUPS = 24
N_SOURCE = 4
K = 9


def grouping():
    with ((DATA/'sem_fastgym_v1')/'volumes.csv').open(encoding='utf-8-sig') as f:
        dates = {r['volume_id']:r['acquired_date'] for r in csv.DictReader(f)}
    if list(dates) != TRAIN:
        raise ValueError("volumes.csv must list vol_01 through vol_40 in order")
    pairs = json.loads((ROOT/'configs/training_pairs.json').read_text())
    if [(v, src) for v, src, _, _ in pairs if v in EXTRA] != list(zip(EXTRA, TRAIN)):
        raise ValueError("training_pairs.json has an incorrect augmentation source or order")
    return np.unique([dates[v] for v in TRAIN],return_inverse=True)[1]


def projection():
    return nn.Sequential(nn.Linear(192,192),nn.GELU(),nn.Linear(192,64))


def hidden(model,x,rel):
    y = model.embed(x,rel,torch.cat([rel[:,:1],rel[:,:-1]],1))
    for block in model.blocks:
        y = block(y)
    return model.norm(y)


def read_pairs(data, regions, states, moves):
    # The first acquisition is at s - m, the second is at s. Only m goes into the policy.
    pos = torch.stack((states-moves,states),1)
    rel = torch.stack((torch.zeros_like(moves),moves),1)
    h = data.open[regions,None,:]
    i = pos+h
    size = 2*h+1
    ids = data.base[regions,None] + (i[...,0]*size[...,1]+i[...,1])*size[...,2]+i[...,2]
    floor = data.floor[ids]
    excess = torch.relu(torch.exp(data.tok[ids]-floor[...,None])-1)
    tok = floor[...,None]+torch.log1p(excess)
    return rf.features(tok, floor), rel, ids


class Sampler:
    """Every comparison group shares one move and has nine unique signed states."""
    def __init__(self,data):
        if data.vols != TRAIN + EXTRA:
            raise ValueError("Expected measured training grids followed by their augmentations")
        self.data = data
        dev = data.device
        label = grouping()
        self.dates = torch.tensor(label,device=dev)
        self.member = self.dates[None,:] == torch.arange(len(np.unique(label)),device=dev)[:,None]
        self.moves = rf.MOVES12.to(dev)
        # Precompute non-overlapping signed shells. Even a two-step probe stays inside
        # the narrowest open grid. The last state uses a radius-four component.
        space = np.indices((9,9,9)).reshape(3,-1).T-4
        radius = abs(space).max(1)
        mid = space[radius==3]
        near = mid.copy()
        col = np.abs(near).argmax(1)
        near[np.arange(len(near)),col] -= np.sign(near[np.arange(len(near)),col])
        self.mid = torch.tensor(mid,device=dev)
        self.near = torch.tensor(near,device=dev)
        self.axis = torch.eye(3,dtype=torch.long,device=dev)
        self.wide = torch.tensor(space[(radius==4)&(abs(space[:,0])<=3)],device=dev)
        self.perm = torch.tensor([[0,1,2],[1,0,2],[2,1,0]],device=dev)
        self.identity = torch.eye(N_SOURCE*K,dtype=torch.bool,device=dev)
        # Identical states occupy the same slot in every source grid.
        self.pos = (torch.arange(N_SOURCE*K,device=dev)[:,None]%K ==
                    torch.arange(N_SOURCE*K,device=dev)[None,:]%K) & ~self.identity

    def draw(self,step,groups=GROUPS):
        dev = self.data.device
        gen = torch.Generator(device=dev).manual_seed(3250000+step)
        def rnd(*s):
            return torch.rand(s,generator=gen,device=dev)
        def pick(n):
            return torch.randint(n,(groups,),generator=gen,device=dev)
        # Four distinct source dates, one source from each. Two originals and two rerenders.
        dates = rnd(groups,len(self.member)).topk(N_SOURCE,dim=1).indices
        src = rnd(groups,N_SOURCE,40).masked_fill(~self.member[dates],-1).argmax(2)
        regions = src + (rnd(groups,4).argsort(1)<2).long()*40
        m = self.moves[pick(12)]
        u = self.axis[pick(3)]
        ix = pick(len(self.mid))
        a, b = self.mid[ix], self.near[ix]
        w = self.wide[pick(len(self.wide))].gather(1,self.perm[m.abs().argmax(1)])
        s = torch.stack((torch.zeros_like(u),u,-u,a,-a,b,-b,w,-w),1)
        return (regions[:,:,None].expand(-1,-1,K).reshape(-1),
                s[:,None].expand(-1,4,-1,-1).reshape(-1,3),
                m[:,None].expand(-1,4*K,-1).reshape(-1,3))

    def loss(self,model,project,step):
        region,s,m = self.draw(step)
        x,rel,_ = read_pairs(self.data,region,s,m)
        # Disable only dropout on the auxiliary view so the original rollout RNG is preserved.
        model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rep = hidden(model,x,rel)[:,1]
            z = project(rep)
        model.train()
        z = F.normalize(z.float(),dim=-1).view(-1,N_SOURCE*K,64)
        sim = z @ z.transpose(1,2) / TEMP
        lp = sim.masked_fill(self.identity,-torch.inf).log_softmax(-1)
        return -(lp.masked_fill(~self.pos,0).sum(-1)/(N_SOURCE-1)).mean()


@torch.no_grad()
def stop_component(logits,rel,truth,valid):
    """Binary STOP part of the existing joint CE. It is already in loss_fn once."""
    here,inside = rf.class_of(rel)
    hit = (here==truth[:,None]) & inside
    lp = logits.float().log_softmax(-1).gather(-1,here[...,None])[...,0]
    nll = torch.where(hit,-lp,-torch.log1p(-lp.exp().clamp_max(1-1e-7)))
    return (nll*valid*inside).sum()/valid.sum().clamp_min(1)
