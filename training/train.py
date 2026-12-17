"""One GPU run. Select checkpoints using only training-derived development pairs."""
import argparse
import json
import math
import time

import numpy as np
import torch

from afas import network as rf
from afas import provenance
from afas.lattice import TRAIN, EXTRA, DEV, ROOT, device, TrainingPlanner, dataset
from .contrastive import Sampler, projection, stop_component, TEMP, WEIGHT, GROUPS
from .trajectory import TAU, evaluate, inputs, rollout


def save(obj, path):
    tmp = path.with_suffix('.partial.pt')
    torch.save(obj, tmp)
    tmp.replace(path)


def training_inputs(hybrid, iters):
    names = TRAIN + EXTRA + DEV
    files = [f"data/features/{v}.npz" for v in names]
    if hybrid:
        files += [f"data/oof/{v}.npy" for v in names]
    else:
        files.append("data/sem_fastgym_v1/volumes.csv")
    files += ["training/train.py", "training/trajectory.py", "training/contrastive.py",
              "afas/lattice.py", "afas/network.py", "configs/training_pairs.json"]
    return {"max_updates": iters, "files": provenance.recipe(*files)}


def completed(out, inputs):
    marker = out / "completed.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text(encoding="utf-8"))
    export = out.with_suffix(".npz")
    if not export.is_file() or saved.get("export_sha256") != provenance.digest(export):
        raise ValueError(f"{export.name}: missing or changed completed export")
    if inputs != saved.get("inputs"):
        raise ValueError(f"{out.name}: training inputs changed. Start a fresh fit in a clean extraction.")
    return True


def fit(hybrid, iters=20000):
    dev = device()
    out = ROOT / "outputs" / "trained" / ("hybrid" if hybrid else "fourier")
    out.mkdir(exist_ok=True, parents=True)
    inputs_used = training_inputs(hybrid, iters)
    if completed(out, inputs_used):
        print('Already trained', out)
        return
    torch.manual_seed(0)
    gen = torch.Generator(device=dev).manual_seed(0)
    train = dataset(TRAIN+EXTRA, dev, hybrid, training=True)
    val = dataset(DEV, dev, hybrid, training=True)
    model = rf.Fusion("votes" if hybrid else "fourier").to(dev)
    planner = TrainingPlanner(dev)
    groups = [dict(params=[p for k,p in model.named_parameters() if not k.startswith('branch.')], lr=.0003)]
    if hybrid:
        groups.append(dict(params=model.branch.parameters(), lr=.0003))
        params = list(model.parameters())
    else:
        sampler = Sampler(train)
        project = projection().to(dev)
        groups.append(dict(params=project.parameters(), lr=.0003))
        params = list(model.parameters()) + list(project.parameters())
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1., (i+1)/304)*.5*(1+math.cos(math.pi*min(1.,i/iters))))
    config = dict(seed=0, device=torch.cuda.get_device_name(), pytorch=str(torch.__version__), hybrid=hybrid,
                  train_regions=TRAIN, train_augmented=EXTRA, dev_augmented=DEV, n_real=25346, n_aug=29160,
                  n_dev=7290, learnable=sum(p.numel() for p in model.parameters()), max_updates=iters,
                  threshold=TAU, tie='focus_first', lr=.0003, branch_lr=.0003 if hybrid else None,
                  warmup=304, weight_decay=.01, patience=5, interval=500, length=[16,24,32,50],
                  selection='mean exact at 10 and 15 on dev, ties lower wrong at 15 then dev loss')
    if hybrid:
        config.update(dropout=.15, contrastive=False, forest="Source and beam donor excluded")
    else:
        config.update(temperature=TEMP, weight=WEIGHT, contrastive_groups=GROUPS, views_per_group=36,
                      warmup_contrastive=[304,1304], proj_parameters=sum(p.numel() for p in project.parameters()),
                      loss='conditional correction CE + axis CE + binary STOP CE + ramped SupCon',
                      positives='same signed error and move, 4 distinct acquisition dates, 2 real, 2 augmented',
                      negatives='8 other signed states per source per group, including opposite and one-step offsets')
    config['inputs'] = inputs_used
    print('Training',out.name,'all 40 originals plus training-only augmentations.',flush=True)
    fixed = rollout(val,None,planner,16,torch.Generator(device=dev).manual_seed(918),n=1024)
    start, offset, it, history, best, last = time.perf_counter(), 0, 0, [], None, 0
    visited = torch.zeros(80, device=dev, dtype=torch.long)
    resume = out/'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise RuntimeError('Cannot resume with a different configuration')
        model.load_state_dict(state['model'])
        if not hybrid:
            project.load_state_dict(state['project'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['sched'])
        gen.set_state(state['gen'])
        torch.cuda.set_rng_state(state['rng'])
        history, best, last = state['history'], state['best'], state['last']
        it, offset = history[-1]['update'], history[-1]['seconds']
        visited.copy_(state['visited'])
        del state
    (out/'config.json').write_text(json.dumps(config,indent=2))
    loss_sum = torch.zeros(4,device=dev)
    count = 0
    while it < iters and it-last < 2500:
        steps = config['length'][(it//8)%4]
        per = 12288//steps
        pool = min(8, iters-it, 500-it%500)
        model.eval()
        runs = rollout(train, model if it>=304 else None, planner, steps, gen, n=per*pool)
        visited.scatter_add_(0, runs.region, torch.ones_like(runs.region))
        model.train()
        for j in range(pool):
            sl = slice(j*per,(j+1)*per)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits = model(inputs(train, runs, sl), runs.rel[sl])
            policy_loss, _ = rf.loss_fn(logits,runs.truth[sl],runs.valid[sl])
            stop_loss = stop_component(logits,runs.rel[sl],runs.truth[sl],runs.valid[sl])
            coef = 0.0 if hybrid else WEIGHT * min(1., max(0.,(it+1-304)/1000))
            contrast = sampler.loss(model,project,it) if coef else policy_loss.new_zeros(())
            loss = policy_loss + coef * contrast
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            sched.step()
            loss_sum += torch.stack([loss.detach(),policy_loss.detach()-stop_loss,stop_loss,contrast.detach()])
            count += 1
            it += 1
            del logits,loss,contrast,policy_loss
        del runs
        if it in (8, 104, 304):
            print('update', it, 'mean loss',round(float(loss_sum[0]/count),4), 'elapsed',round(time.perf_counter()-start),flush=True)
        if it%500 and it<iters:
            continue
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            val_logits = model(inputs(val, fixed, slice(None)), fixed.rel)
            dev_loss = float(rf.loss_fn(val_logits, fixed.truth, fixed.valid)[0])
            del val_logits
        scores, _ = evaluate(val,model,planner,(10,15))
        exact10,exact15 = (float(np.mean(scores[b][0]==0)) for b in (10,15))
        wrong = float(np.mean(scores[15][0]==1))
        key = (exact10+exact15,-wrong,-dev_loss)
        row = dict(update=it, loss=round(float(loss_sum[0]/count),5),
                   correction=round(float(loss_sum[1]/count),5),stop=round(float(loss_sum[2]/count),5),
                   contrast=round(float(loss_sum[3]/count),5),coefficient=coef, dev_loss=round(dev_loss,5),
                   exact10=round(exact10*100,3), exact15=round(exact15*100,3), wrong15=round(wrong*100,3),
                   seconds=round(offset+time.perf_counter()-start), lr=opt.param_groups[0]['lr'])
        if not (math.isfinite(dev_loss) and math.isfinite(row['loss']) and int(visited.min())>0):
            raise RuntimeError(f'Invalid training state {row}')
        if best is None or key > best:
            best, last = key, it
            save(dict(model=model.state_dict(),project=None if hybrid else project.state_dict(),config=config,step=it,dev=row),out/'model.pt')
        row['best_update'] = last
        history.append(row)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        save(dict(model=model.state_dict(),project=None if hybrid else project.state_dict(),config=config,opt=opt.state_dict(),sched=sched.state_dict(),
                  gen=gen.get_state(),rng=torch.cuda.get_rng_state(),visited=visited,history=history,best=best,last=last),resume)
        print(json.dumps(row),flush=True)
        loss_sum.zero_()
        count = 0
    result = dict(best_update=last,updates=it,seconds=history[-1]['seconds'],min_runs_per_real=int(visited[:40].min()),
                  runs_by_region=dict(zip(TRAIN+EXTRA,visited.tolist())))
    best = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    np.savez_compressed(out.with_suffix(".npz"), **{k: v.numpy() for k, v in best["model"].items()})
    result.update(inputs=inputs_used, export_sha256=provenance.digest(out.with_suffix('.npz')))
    (out/'completed.json').write_text(json.dumps(result,indent=2))
    print('Training complete. Selected update',last, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["fourier", "hybrid"])
    fit(parser.parse_args().model == "hybrid")
