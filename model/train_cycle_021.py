"""One bounded, reproducible Aurora Experiment 021 candidate training cycle.

Train from the currently promoted language_020.pt; evaluate on NEW stories
and withheld question formulations, against the same starting model.
Only write a candidate checkpoint; CI decides whether promotion is permitted.

This is supervised synthetic-scene language learning, not general text
pretraining or live-camera understanding.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT.parent))
import experiment_018 as e18
import experiment_020 as e20
import experiment_021 as e21
from worker.aurora_engine import AuroraEngine


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-worlds",type=int,default=440)
    p.add_argument("--val-worlds",type=int,default=90)
    p.add_argument("--test-worlds",type=int,default=110)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--steps-per-epoch",type=int,default=75)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--run-id",default=os.getenv("GITHUB_RUN_ID","local-021"))
    p.add_argument("--source",default=str(ROOT/"checkpoints/language_020.pt"))
    p.add_argument("--out",default=str(ROOT/"results_021"))
    return p.parse_args()


def seed_for_run(run_id):
    # Running the same named cycle is reproducible. Distinct GitHub run IDs
    # use independently seeded new synthetic stories.
    return int(hashlib.sha256(("aurora-021-"+str(run_id)).encode()).hexdigest()[:16],16)


def draw_seeds(rng,count):
    # Reconstruct all published 018, 019 and 020 seed sets to prevent
    # overlaps with earlier experiments. Each 021 run uses new RNG seed.
    import train_020 as train20
    from experiment_019 import paired_dataset  # noqa: F401 (seed lineage)
    ids20,_=train20.distinct_seeds(np.random.default_rng(20261216020),1630)
    prev=set(map(int,ids20))
    # distinct_seeds from 020 already excludes 018/019 internally;
    # explicitly include 018/019 for all 021 generated episode splits.
    prev018=np.random.default_rng(20261214018).choice(
        1900000000-1000000,size=590,replace=False).astype(np.int64)+1000000
    prev.update(map(int,prev018))
    from train_020 import distinct_seeds
    # Reconstruct 019's 1280 seeds without also instantiating any model.
    oldrng=np.random.default_rng(20261215019)
    oldset=set()
    while len(oldset)<1280:
        x=int(oldrng.integers(1000000,1900000000))
        if x not in prev and x not in oldset:oldset.add(x)
    prev.update(oldset)
    ids=[]
    while len(ids)<count:
        x=int(rng.integers(1000000,1900000000))
        if x not in prev:
            ids.append(x);prev.add(x)
    return ids


def eval_all(model,mem,labels,prompts):
    return e20.evaluate(model,mem,labels,prompts)


def run():
    opt=parse_args()
    if min(opt.train_worlds,opt.val_worlds,opt.test_worlds,opt.epochs,opt.steps_per_epoch,opt.batch)<1 or opt.batch%2:
        raise ValueError("All settings positive; batch size even")
    torch.set_num_threads(2)
    seed=seed_for_run(opt.run_id)
    np.random.seed(seed%(2**32));torch.manual_seed(seed);random.seed(seed)
    rng=np.random.default_rng(seed)
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    parent=Path(opt.source)
    baseline_digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    ckpt=torch.load(parent,map_location="cpu",weights_only=True)
    if int(ckpt.get("task_count",0))!=20 or ckpt.get("vocabulary")!=e18.VOC:
        raise RuntimeError("Experiment 021 cannot warm start from incompatible checkpoint")
    baseline=e20.VisualLanguage020()
    baseline.load_state_dict(ckpt["model"],strict=True)
    baseline.eval()
    candidate=e20.VisualLanguage020()
    candidate.load_state_dict(ckpt["model"],strict=True)

    count=opt.train_worlds+opt.val_worlds+opt.test_worlds
    seeds=draw_seeds(rng,count)
    train_end=opt.train_worlds
    val_end=train_end+opt.val_worlds
    engine=AuroraEngine()
    print("AURORA021_WARM_START",json.dumps({"source_sha256":baseline_digest,"visual_sha256":engine.sha256,
      "train":opt.train_worlds,"validation":opt.val_worlds,"heldout":opt.test_worlds,"run_id":opt.run_id}),flush=True)
    train_m,train_y,ev,states=e20.training_dataset(engine,seeds[:train_end])
    val_m,val_y,_,_=e20.training_dataset(engine,seeds[train_end:val_end])
    test_m,test_y,_,_=e20.training_dataset(engine,seeds[val_end:])
    train_mem=torch.from_numpy(train_m.astype(np.float32))
    ev=torch.from_numpy(ev)
    states=torch.from_numpy(states)

    p=np.ones(e21.TASKS,dtype=np.float64)
    p[[0,3,4,12,16]]=4.0
    p[[2,8]]=2.0
    p[11]=0.4
    p/=p.sum()
    optim=torch.optim.AdamW(candidate.parameters(),lr=0.00025,weight_decay=0.005)
    baseline_val=e20.evaluate(baseline,val_m,val_y,e18.HELDOUT)
    baseline_val_pair=e20.pairs(baseline,val_m,val_y,e18.HELDOUT)
    best=-999.;best_weights=copy.deepcopy(candidate.state_dict())
    history=[]
    for epoch in range(opt.epochs):
        candidate.train();losses=[]
        for step in range(opt.steps_per_epoch):
            pair_ids=rng.integers(0,opt.train_worlds,size=opt.batch//2)
            tasks=rng.choice(e21.TASKS,size=len(pair_ids),p=p)
            double_tasks=np.concatenate((tasks,tasks))
            prompts=[e21.TRAIN[int(t)][int(rng.integers(len(e21.TRAIN[int(t)])))] for t in double_tasks]
            indices=np.concatenate((pair_ids*2,pair_ids*2+1))
            mem=train_mem[indices]
            answers=train_y[indices,double_tasks]
            targets=torch.from_numpy(answers).long()
            questions=e20.qbatch(prompts)
            target_words=e18.batch_targets(answers)
            logits,word_logits=candidate(mem,questions,target_words)
            answer_loss=F.cross_entropy(logits,targets)
            language_loss=F.cross_entropy(word_logits.reshape(-1,len(e18.VOC)),
                                          target_words[:,1:].reshape(-1),ignore_index=0)
            intent=F.cross_entropy(candidate.classify_intent(questions),
                                   torch.from_numpy(double_tasks).long())
            aux=candidate.auxiliary(mem)
            target_events=ev[indices]
            actor_loss=F.cross_entropy(aux["actor"].reshape(-1,3),target_events[:,:,1].reshape(-1))
            recipient_loss=F.cross_entropy(aux["recipient"].reshape(-1,4),target_events[:,:,3].reshape(-1))
            verb_loss=F.cross_entropy(aux["verb"].reshape(-1,3),target_events[:,:,0].reshape(-1))
            # Pair order supervision: if labels differ, enforce both correct.
            half=len(pair_ids)
            a,b=logits[:half],logits[half:]
            change=targets[:half]!=targets[half:]
            contrast=torch.zeros((),dtype=torch.float32)
            if bool(change.any()):
                ia=targets[:half][change]
                ib=targets[half:][change]
                la=F.log_softmax(a[change],dim=-1)
                lb=F.log_softmax(b[change],dim=-1)
                ar=torch.arange(len(ia))
                contrast=F.relu(.2-(la[ar,ia]-lb[ar,ia])).mean() + F.relu(.2-(lb[ar,ib]-la[ar,ib])).mean()
            loss=answer_loss+0.25*language_loss+0.15*intent+0.12*actor_loss+0.20*recipient_loss+0.10*verb_loss+0.18*contrast
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(),2.5);optim.step()
            losses.append(float(loss.item()))
        val=e20.evaluate(candidate,val_m,val_y,e18.HELDOUT)
        pair=e20.pairs(candidate,val_m,val_y,e18.HELDOUT)
        weak=np.mean([val["by_task"][str(i)]["accuracy"] for i in e21.FOCUS])
        score=0.56*val["nonconstant_accuracy"]+0.24*float(weak)+0.2*pair["both_correct"]
        history.append({"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
           "val_nonconstant":val["nonconstant_accuracy"],"val_weak":round(float(weak),4),
           "val_order":pair["both_correct"],"score":round(float(score),4)})
        print("AURORA021_EPOCH",json.dumps(history[-1]),flush=True)
        if score>best:
            best=score;best_weights=copy.deepcopy(candidate.state_dict());best_epoch=epoch+1

    candidate.load_state_dict(best_weights)
    candidate.eval()
    # The blind test is evaluated for the first time AFTER best epoch selection.
    original=e20.evaluate(baseline,test_m,test_y,e21.BLIND)
    proposed=e20.evaluate(candidate,test_m,test_y,e21.BLIND)
    old_known=e20.evaluate(baseline,test_m,test_y,e18.HELDOUT)
    new_known=e20.evaluate(candidate,test_m,test_y,e18.HELDOUT)
    old_pair=e20.pairs(baseline,test_m,test_y,e21.BLIND)
    new_pair=e20.pairs(candidate,test_m,test_y,e21.BLIND)
    old_text=e20.sentence_consistency(baseline,test_m,test_y,e21.BLIND,n=20)
    new_text=e20.sentence_consistency(candidate,test_m,test_y,e21.BLIND,n=20)
    new_blank=e20.evaluate(candidate,test_m,test_y,e21.BLIND,mode="blank")
    weak_old=float(np.mean([original["by_task"][str(i)]["accuracy"] for i in e21.FOCUS]))
    weak_new=float(np.mean([proposed["by_task"][str(i)]["accuracy"] for i in e21.FOCUS]))
    # Promotion gate: improvement in unfamiliar wording and the focused tasks,
    # plus preservation of old wording and event-order response quality.
    approved=bool(
       proposed["accuracy"]>=original["accuracy"]+0.010
       and weak_new>=weak_old+0.008
       and new_known["accuracy"]>=old_known["accuracy"]-0.018
       and new_pair["both_correct"]>=old_pair["both_correct"]-0.018
       and new_text["sentence_matches_predicted_label"]>=max(0.90,old_text["sentence_matches_predicted_label"]-0.020)
       and proposed["accuracy"]>=new_blank["accuracy"]+0.22
    )
    candidate_path=out/"candidate_021.pt"
    model_label=f"experiment-021-cycle-{str(opt.run_id)[:22]}"
    if approved:
        torch.save({"model":candidate.state_dict(),"task_count":20,"vocabulary":e18.VOC,
          "seed":seed,"experiment_label":model_label,"parent_sha256":baseline_digest,
          "validation_epoch":best_epoch},candidate_path)
    report={
       "experiment":"021","run_id":str(opt.run_id),
       "source_model_sha256":baseline_digest,
       "visual_encoder_sha256":engine.sha256,
       "candidate_sha256":hashlib.sha256(candidate_path.read_bytes()).hexdigest() if approved else None,
       "approved_for_production":approved,
       "training":{"seed":seed,"train_worlds":opt.train_worlds,"val_worlds":opt.val_worlds,
                   "heldout_worlds":opt.test_worlds,"epochs":opt.epochs,"selected_epoch":best_epoch},
       "baseline_021_blind":original,"candidate_021_blind":proposed,
       "baseline_known_phrasing":old_known,"candidate_known_phrasing":new_known,
       "baseline_order_pair":old_pair,"candidate_order_pair":new_pair,
       "baseline_sentence_consistency":old_text,"candidate_sentence_consistency":new_text,
       "candidate_blank_memory":new_blank,
       "weak_focus_task_ids":list(e21.FOCUS),
       "baseline_weak_accuracy":round(weak_old,4),"candidate_weak_accuracy":round(weak_new,4),
       "train_curve":history,"duration_seconds":round(time.time()-start,1),
       "data_note":"New synthetic worlds split before training; held-out text formulations not sampled for training. Repeated scheduled experiments can indirectly select on the fixed blind prompt bank."
    }
    (out/"metrics_021.json").write_text(json.dumps(report,indent=2)+"\n")
    (out/"promote.env").write_text("PROMOTE="+("true" if approved else "false")+"\n")
    print("AURORA021_FINAL",json.dumps({
        "run_id":str(opt.run_id),"approved":approved,
        "baseline_blind":original["accuracy"],"candidate_blind":proposed["accuracy"],
        "baseline_focus":round(weak_old,4),"candidate_focus":round(weak_new,4),
        "baseline_order":old_pair["both_correct"],"candidate_order":new_pair["both_correct"],
        "baseline_sentence":old_text["sentence_matches_predicted_label"],
        "candidate_sentence":new_text["sentence_matches_predicted_label"],
        "elapsed":report["duration_seconds"]}),flush=True)

if __name__=="__main__":
    run()
