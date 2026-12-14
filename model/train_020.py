"""Experiment 020 independent neural-language fine-tuning and blind evaluation.

Train on new seeded visual scenes, supervise event/recipient/state recognition,
learn to retrieve previous events, and condition word generation on predictions.
Checks:
 - benchmark on NEVER-SEEN 020 scenes and untrained 020 prompt wording
 - baseline 019 on exactly the same held-out data
 - empty memory, last-frame-only, reversed-history ablations
 - counterfactual sequences using identical events with reversed order
 - generated-sentence and answer-head agreement
All experiment artifacts stay outside the live Experiment 017 worker.
"""
from __future__ import annotations
import argparse
import hashlib
import json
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
from worker.aurora_engine import AuroraEngine
import experiment_018 as e18
import experiment_019 as e19
import experiment_020 as e20

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-worlds",type=int,default=1250)
    p.add_argument("--val-worlds",type=int,default=160)
    p.add_argument("--test-worlds",type=int,default=220)
    p.add_argument("--epochs",type=int,default=13)
    p.add_argument("--updates-per-epoch",type=int,default=140)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=20261216020)
    p.add_argument("--previous",default=str(ROOT/"checkpoints/language_019.pt"))
    p.add_argument("--out",default=str(ROOT/"results_020"))
    return p.parse_args()

def distinct_seeds(rng,count):
    prev018=set(map(int,np.random.default_rng(20261214018).choice(
        1900000000-1000000,size=590,replace=False).astype(np.int64)+1000000))
    prev_rng=np.random.default_rng(20261215019)
    prev019=[]
    while len(prev019)<1280:
        x=int(prev_rng.integers(1000000,1900000000))
        if x not in prev018 and x not in prev019:prev019.append(x)
    used=prev018 | set(prev019)
    seeds=[]
    while len(seeds)<count:
        x=int(rng.integers(1000000,1900000000))
        if x not in used:
            seeds.append(x);used.add(x)
    assert len(seeds)==len(set(seeds)) and len(set(seeds)&prev018)==0 and len(set(seeds)&set(prev019))==0
    return seeds,{"018":len(prev018),"019":len(prev019),"020":len(seeds)}

def _batch_question(texts):
    return e20.qbatch(texts)

def _auxiliary_loss(model,images,events,states):
    out=model.auxiliary(images)
    flat=lambda x:x.reshape(-1,x.shape[-1])
    ev=events.long()
    loss_verb=F.cross_entropy(flat(out["verb"]),ev[:,:,0].reshape(-1))
    loss_actor=F.cross_entropy(flat(out["actor"]),ev[:,:,1].reshape(-1))
    loss_argument=F.cross_entropy(flat(out["argument"]),ev[:,:,2].reshape(-1))
    loss_recipient=F.cross_entropy(flat(out["recipient"]),ev[:,:,3].reshape(-1))
    loss_events=(loss_verb+loss_actor+loss_argument+loss_recipient)/4
    loss_state=sum(F.cross_entropy(flat(out["state"][:,:,slot,:]),states[:,:,slot].reshape(-1)) for slot in range(5))/5
    return loss_events,loss_state

def main():
    opt=parse_args()
    if min(opt.train_worlds,opt.val_worlds,opt.test_worlds,opt.epochs,opt.updates_per_epoch,opt.batch)<1:
        raise ValueError("All sample and training counts must be positive")
    if opt.batch%2:raise ValueError("Use an even batch size for paired scenes")
    torch.set_num_threads(2)
    np.random.seed(opt.seed%(2**32))
    torch.manual_seed(opt.seed);random.seed(opt.seed)
    rng=np.random.default_rng(opt.seed)
    output=Path(opt.out);output.mkdir(parents=True,exist_ok=True)

    old=torch.load(opt.previous,map_location="cpu",weights_only=True)
    old_model=e19.GroundedLanguage019()
    old_model.load_state_dict(old["model"]);old_model.eval()
    model=e20.VisualLanguage020()
    missing,unexpected=model.load_state_dict(old["model"],strict=False)
    if unexpected or not missing or any(k.startswith("word.") for k in missing):
        raise RuntimeError("019 warm-start migration failed: "+str((missing,unexpected)))
    print("WARM_START_FROM_019",json.dumps({"new_parameters":len(missing),"source_epoch":old["epoch"]}),flush=True)

    count=opt.train_worlds+opt.val_worlds+opt.test_worlds
    seeds,sources=distinct_seeds(rng,count)
    v=opt.train_worlds;test_start=v+opt.val_worlds
    engine=AuroraEngine()
    if old.get("base_visual_sha256")!=engine.sha256:
        raise RuntimeError("Frozen 017 visual checkpoint mismatch; research cannot continue")
    start=time.time()
    print("BUILD_SUPERVISED_VISUAL_DATASET",json.dumps({"train":v,"val":opt.val_worlds,"test":opt.test_worlds,"prior_seed_counts":sources}),flush=True)
    tx,ty,tev,tstates=e20.training_dataset(engine,seeds[:v])
    vx,vy,vev,vstates=e20.training_dataset(engine,seeds[v:test_start])
    xx,xy,xev,xstates=e20.training_dataset(engine,seeds[test_start:])
    print("READY020",json.dumps({"train_visual_codes":list(tx.shape),"test_visual_codes":list(xx.shape),
         "new_question_oov_fraction":e19.token_unknown_fraction(e20.BLIND)}),flush=True)

    X=torch.from_numpy(tx.astype(np.float32))
    Y=ty
    E=torch.from_numpy(tev)
    S=torch.from_numpy(tstates)
    task_weights=np.ones(e20.TASKS,dtype=np.float64)
    task_weights[[3,4,8]]=5.0
    task_weights[[9,12]]=2.5
    task_weights[11]=0.25
    task_weights/=task_weights.sum()
    counts=np.stack([np.bincount(ty[:,t],minlength=len(e18.LABELS)) for t in range(e20.TASKS)])
    freqs=counts/counts.sum(axis=1,keepdims=True).clip(min=1)
    class_weights=np.clip(1/np.sqrt(freqs+0.07),0.6,3.4)
    optim=torch.optim.AdamW(model.parameters(),lr=0.0005,weight_decay=0.003)
    best=-1.0;curve=[]
    checkpoint=output/"language_020.pt"
    for epoch in range(opt.epochs):
        model.train()
        epoch_loss=[];counterfactual_fraction=[]
        for update in range(opt.updates_per_epoch):
            paired=rng.integers(0,opt.train_worlds,size=opt.batch//2)
            tasks=rng.choice(e20.TASKS,size=len(paired),replace=True,p=task_weights)
            texts=[
                e20.TRAIN[int(t)][int(rng.integers(len(e20.TRAIN[int(t)])))]
                for t in np.concatenate((tasks,tasks))
            ]
            questions=_batch_question(texts)
            index=np.concatenate((2*paired,2*paired+1))
            imgs=X[index]
            truth=Y[index,np.concatenate((tasks,tasks))]
            lab=torch.from_numpy(truth).long()
            taskids=torch.tensor(np.concatenate((tasks,tasks)),dtype=torch.long)
            targets=e18.batch_targets(truth)
            classification,speech=model(imgs,questions,targets)
            sample_weights=torch.from_numpy(
                class_weights[np.concatenate((tasks,tasks)),truth].astype(np.float32)
            )
            answer_loss=(F.cross_entropy(classification,lab,reduction="none")*sample_weights).mean()
            word_loss=F.cross_entropy(speech.reshape(-1,len(e18.VOC)),targets[:,1:].reshape(-1),ignore_index=0)
            task_loss=F.cross_entropy(model.classify_intent(questions),taskids)
            qvec=model.encode_question(questions)
            half=len(paired)
            contrast=1-(F.normalize(qvec[:half],dim=-1)*F.normalize(qvec[half:],dim=-1)).sum(-1).mean()
            a=classification[:half];bpred=classification[half:]
            lab1=lab[:half];lab2=lab[half:]
            changed=lab1!=lab2
            counterfactual_fraction.append(float(changed.float().mean()))
            order_loss=torch.zeros((),dtype=torch.float32)
            if bool(changed.any()):
                loga=F.log_softmax(a[changed],dim=-1)
                logb=F.log_softmax(bpred[changed],dim=-1)
                t1=lab1[changed];t2=lab2[changed];n=torch.arange(len(t1))
                better_one=loga[n,t1]-logb[n,t1]
                better_two=logb[n,t2]-loga[n,t2]
                order_loss=0.5*(F.relu(0.30-better_one).mean()+F.relu(0.30-better_two).mean())
            evloss,stateloss=_auxiliary_loss(model,imgs,E[index],S[index])
            loss=(answer_loss+0.32*word_loss+0.24*task_loss+0.11*contrast+
                  0.20*order_loss+0.24*evloss+0.15*stateloss)
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.5);optim.step()
            epoch_loss.append(float(loss.item()))

        # Selection prompts were all published before this run and ARE in the training pool.
        # Hold back e20.BLIND and the test scenes until after checkpoint selection.
        validation=e20.evaluate(model,vx,vy,e18.HELDOUT)
        pair_validation=e20.pairs(model,vx,vy,e18.HELDOUT)
        combined=0.38*validation["nonconstant_accuracy"] + 0.37*validation["weak_tasks_accuracy"] + 0.25*pair_validation["both_correct"]
        rec={"epoch":epoch+1,"train_loss":round(float(np.mean(epoch_loss)),4),
             "valid_nonconstant":validation["nonconstant_accuracy"],
             "valid_weak_3_4_8":validation["weak_tasks_accuracy"],
             "valid_paired_both":pair_validation["both_correct"],
             "selection_score":round(combined,4),
             "order_change_fraction":round(float(np.mean(counterfactual_fraction)),4)}
        curve.append(rec)
        print("TRAIN020",json.dumps(rec),flush=True)
        if combined>best:
            best=combined
            torch.save({"model":model.state_dict(),"epoch":epoch+1,"selection_score":best,
                        "train_pairs":opt.train_worlds,"seed":opt.seed,
                        "visual017sha256":engine.sha256,
                        "warm_start_019_sha256":hashlib.sha256(Path(opt.previous).read_bytes()).hexdigest(),
                        "char_alphabet":e20.CHARS,"vocabulary":e18.VOC,
                        "task_count":e20.TASKS},checkpoint)

    chosen=torch.load(checkpoint,weights_only=True,map_location="cpu")
    model.load_state_dict(chosen["model"]);model.eval()
    result={
      "experiment":"020",
      "description":"Learn event-indexed temporal visual retrieval and character-aware questions, with class-conditioned neural sentence generation.",
      "limits":"Controlled illustrated scene question answering only; not open-domain LLM or live camera understanding.",
      "source_019_checksum":hashlib.sha256(Path(opt.previous).read_bytes()).hexdigest(),
      "model_020_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      "visual_model_017_sha256":engine.sha256,
      "parameters_020":sum(p.numel() for p in model.parameters()),
      "selected_epoch":chosen["epoch"],
      "seed":opt.seed,
      "dataset":{"train_world_pairs":opt.train_worlds,"valid_world_pairs":opt.val_worlds,
                 "test_world_pairs":opt.test_worlds,"no_seed_overlap_with_018_019":True,
                 "blind_prompts_not_in_training":True,"blind_prompts_not_used_to_select_weights":True},
      "blind_prompt_token_oov_fraction":e19.token_unknown_fraction(e20.BLIND),
      "baseline_019_blind_020":e19.evaluation(old_model,xx,xy,e20.BLIND),
      "model_020_blind_020":e20.evaluate(model,xx,xy,e20.BLIND),
      "baseline_019_weak_tasks":{"3":e19.evaluation(old_model,xx,xy,e20.BLIND)["by_task"]["3"],
                                 "4":e19.evaluation(old_model,xx,xy,e20.BLIND)["by_task"]["4"],
                                 "8":e19.evaluation(old_model,xx,xy,e20.BLIND)["by_task"]["8"]},
      "model_020_known_phrasing":e20.evaluate(model,xx,xy,e18.HELDOUT),
      "model_020_blank":e20.evaluate(model,xx,xy,e20.BLIND,mode="blank"),
      "model_020_last_only":e20.evaluate(model,xx,xy,e20.BLIND,mode="last"),
      "model_020_reverse_ablation":e20.evaluate(model,xx,xy,e20.BLIND,mode="reverse"),
      "baseline_019_order_pairs":e19.order_pair_test(old_model,xx,xy,e20.BLIND),
      "model_020_order_pairs":e20.pairs(model,xx,xy,e20.BLIND),
      "baseline_019_sentence_consistency":e20.baseline_sentences(old_model,xx,xy,e20.BLIND),
      "model_020_sentence_consistency":e20.sentence_consistency(model,xx,xy,e20.BLIND),
      "learning_curve":curve,
      "seconds":round(time.time()-start,1),
    }
    (output/"metrics_020.json").write_text(json.dumps(result,indent=2))
    b=result["baseline_019_blind_020"]
    n=result["model_020_blind_020"]
    print("EXPERIMENT020_FINAL",json.dumps({
      "baseline019_accuracy":b["accuracy"],"model020_accuracy":n["accuracy"],
      "baseline019_weak_3_4_8":round(float(np.mean([b["by_task"][str(x)]["accuracy"] for x in (3,4,8)])),4),
      "model020_weak_3_4_8":n["weak_tasks_accuracy"],
      "order_baseline":result["baseline_019_order_pairs"]["accuracy_both_correct_when_truth_changes"],
      "order020":result["model_020_order_pairs"]["both_correct"],
      "sentence_consistency_baseline":result["baseline_019_sentence_consistency"]["sentence_matches_predicted_label"],
      "sentence_consistency_020":result["model_020_sentence_consistency"]["sentence_matches_predicted_label"],
      "blank":result["model_020_blank"]["accuracy"],
      "selected_epoch":chosen["epoch"],"checkpoint":result["model_020_sha256"],
      "test_n":len(xx),"elapsed":result["seconds"]}),flush=True)

if __name__=="__main__":main()
