"""Shared training trajectories and development scoring."""
from types import SimpleNamespace
import torch
from afas import network as rf
from afas.lattice import World, sample_world, score
from afas.spectral import THRESHOLD as TAU

BUDGETS = (10, 15)

def action_index(physical):
    axis = physical.abs().argmax(-1)
    step = physical.sum(-1)
    return 4*axis+step+2-(step>0).long()


def logical_votes(q,sign,swap):
    q = torch.where(swap[:,None,None,None],q[:,:,[0,2,1],:],q)
    return torch.where(sign[:,None,:,None]<0,q.flip(-1),q)


def vote_features(q,delta):
    # No vote exists on acquisition 1. This is equivalent to a uniform three-class probability.
    valid = delta.abs().sum(-1,keepdim=True)>0
    return torch.where(valid,(q.flatten(-2)-1/3)*3,0.)


def inputs(data,r,sl,t=None):
    if t is None:
        fft = rf.features(r.tok[sl],r.floor[sl])
        rel = r.rel[sl]
        delta = rel-torch.cat([rel[:,:1],rel[:,:-1]],1)
        ids = r.ids[sl]
    else:
        fft = rf.features_last(r.tok[sl],r.floor[sl],t)
        p = max(t-1,0)
        delta = r.rel[sl,t:t+1]-r.rel[sl,p:p+1]
        ids = r.ids[sl,t:t+1]
    if not data.hybrid:
        return fft
    else:
        sign,swap = r.sign[sl],r.swap[sl]
        physical = delta*sign[:,None]
        physical = torch.where(swap[:,None,None],physical[:,:,[0,2,1]],physical)
        q = data.vote[ids,action_index(physical)]
        aux = vote_features(logical_votes(q,sign,swap),delta)
    return torch.cat([fft,aux],-1)

@torch.no_grad()
def rollout(data, model, planner, steps, gen, n=None, start_slice=None):
    train = start_slice is None
    dev = data.device
    if train:
        world = sample_world(data, n, gen, augment=.5, texture=1.)
        u = torch.rand(n, device=dev, generator=gen)
        mode = (u < .8).long() + (u < .6).long()
        eps = .3*torch.rand(n, device=dev, generator=gen)
        tie = torch.randint(0, 3, (n,), device=dev, generator=gen)
        goal = torch.randint(-5, 6, (n, 3), device=dev, generator=gen)
    else:
        region, start = data.start_region[start_slice], data.start_offset[start_slice]
        n = len(region)
        world = World(region, start, torch.ones_like(start), torch.zeros(n, device=dev, dtype=torch.bool),
                         torch.zeros(n, device=dev, dtype=torch.long), data.open[region], randomised=True)
        tie, eps = 'focus_first', None
    def zeros(*shape, dtype=torch.float32):
        return torch.zeros(n, *shape, device=dev, dtype=dtype)
    r = SimpleNamespace(sign=world.sign, swap=world.swap, tok=zeros(steps, rf.NBIN), floor=zeros(steps), ids=zeros(steps,dtype=torch.long),
                        rel=zeros(steps,3,dtype=torch.long), valid=zeros(steps,dtype=torch.bool),
                        truth=rf.target_class(world.start), region=world.region)
    if not train:
        r.p, r.at, r.exit, r.actions = zeros(steps), zeros(steps,dtype=torch.bool), zeros(dtype=torch.long), zeros(steps,dtype=torch.long)
    pos, alive = world.start.clone(), torch.ones(n, dtype=torch.bool, device=dev)
    cache = None
    for t in range(steps):
        r.tok[:, t], r.floor[:, t], r.ids[:, t] = data.observe(world, pos, gen)
        r.rel[:, t], r.valid[:, t] = pos-world.start, alive
        if train and t == steps-1:
            break
        if model is not None:
            prev = max(0, t-1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, cache = model.step(inputs(data, r, slice(None), t), r.rel[:, t:t+1],
                                           r.rel[:, prev:prev+1], t, cache, steps)
            prob = logits.float().softmax(-1)
        if train:
            fresh = torch.randint(-5, 6, goal.shape, device=dev, generator=gen)
            goal = torch.where(torch.rand(n, 1, device=dev, generator=gen)<.1, fresh, goal)
            c = rf.class_of(goal)[0][:, None]
            if model is None:
                prob = zeros(rf.NCLS).scatter_(1, c, 1.)
            else:
                draw = torch.multinomial(prob, 1, generator=gen)
                chosen = torch.where(mode[:, None] == 1, draw, c)
                prob = torch.where(mode[:, None] == 2, prob, torch.zeros_like(prob).scatter_(1, chosen, 1.))
        else:
            cls, inside = rf.class_of(r.rel[:, t])
            r.p[:, t] = torch.where(alive & inside, prob.gather(1, cls[:, None])[:, 0], 0.)
            r.at[:, t] = alive & (pos == 0).all(1)
        move = planner.choose(prob, r.rel[:, t], tie, eps, gen)
        new = pos + planner.moves[move]
        out = alive & (new.abs() > world.lim).any(1)
        if not train:
            r.actions[:, t] = torch.where(alive, move+1, 0)
            r.exit = torch.where(out, t+2, r.exit)
        alive = alive & ~out
        pos = torch.where(alive[:,None], new, pos)
    return r


@torch.no_grad()
def evaluate(data, model, planner, budgets=BUDGETS, chunk=4096):
    model.eval()
    gen = torch.Generator(device=data.device).manual_seed(2026)
    parts = {k: [] for k in ('p','at','exit','actions')}
    for lo in range(0, len(data.start_region), chunk):
        r = rollout(data, model, planner, max(budgets), gen, start_slice=slice(lo, lo+chunk))
        for k in parts:
            parts[k].append(getattr(r,k))
        del r
    traces = {k: torch.cat(x) for k,x in parts.items()}
    scores = score(traces['p'], traces['at'], traces['exit'], TAU, budgets)
    return scores, traces
