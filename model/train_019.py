"""Train Aurora Experiment 019 from the frozen Experiment 018 checkpoint.

Uses new, disjoint worlds; validates on new worlds without consulting the blind
test. Trains question paraphrase alignment and order-sensitive counterfactual
pairs. Stores independent checkpoint and detailed evaluation for external review.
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
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from worker.aurora_engine import AuroraEngine
import experiment_018 as e18
import experiment_019 as e19

def args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-worlds",type=int,default=900)
    p.add_argument("--val-worlds",type=int,default=160)
    p.add_argument("--test-worlds",type=int,default=220)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--updates-per-epoch",type=int,default=120)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=20261215019)
    p.add_argument("--previous",default=str(HERE/"baseline_018/language_018.pt"))
    p.add_argument("--output",default=str(HERE/"results_019"))
    return p.parse_args()

def main():
    opt=args()
    torch.set_num_threads(2)
    np.random.seed(opt.seed%(2**32))
    torch.manual_seed(opt.seed);random.seed(opt.seed)
    rng=np.random.default_rng(opt.seed)
    out=Path(opt.output);out.mkdir(parents=True,exist_ok=True)
    old=torch.load(opt.previous,map_location="cpu",weights_only=True)
    if old["vocabulary"]!=e18.VOC or int(old["task_count"])!=20:
        raise RuntimeError("Experiment 018 checkpoint does not match code vocabulary/tasks")
    original=e18.GroundedLanguage018();original.load_state_dict(old["model"]);original.eval()
    model=e19.GroundedLanguage019()
    missing,unexpected=model.load_state_dict(old["model"],strict=False)
    if set(missing)!={"task_head.weight","task_head.bias"} or unexpected:
        raise RuntimeError(f"Unexpected 018=>019 migration: {missing}, {unexpected}")
    print("WARM_START_018",len(missing),flush=True)

    # Explicitly reject any seed reused during the older 018 train/val/test run.
    prev=np.random.default_rng(20261214018).choice(
        1900000000-1000000,size=590,replace=False).astype(np.int64)+1000000
    prior_seeds=set(map(int,prev))
    count=opt.train_worlds+opt.val_worlds+opt.test_worlds
    ids=[]
    while len(ids)<count:
        candidate=int(rng.integers(1000000,1900000000))
        if candidate not in prior_seeds and candidate not in ids:ids.append(candidate)
    split1=opt.train_worlds;split2=split1+opt.val_worlds
    train_seeds=ids[:split1]; val_seeds=ids[split1:split2];test_seeds=ids[split2:]
    assert len(set(ids))==count and len(set(ids)&prior_seeds)==0
    began=time.time()
    engine=AuroraEngine()
    print("BUILD_PAIRED_VISUAL_CODES",json.dumps({"train":split1,"val":len(val_seeds),"test":len(test_seeds)}),flush=True)
    tx,ty=e19.paired_dataset(engine,train_seeds)
    vx,vy=e19.paired_dataset(engine,val_seeds)
    xx,xy=e19.paired_dataset(engine,test_seeds)
    print("CODES_READY",json.dumps({"train_shape":list(tx.shape),"visual_sha":engine.sha256,
                                    "question_train_oov_rate":e19.token_unknown_fraction([q for v in e19.TRAIN for q in v]),
                                    "novel_oov_rate":e19.token_unknown_fraction(e19.NOVEL)}),flush=True)
    xf=torch.from_numpy(tx.astype(np.float32))
    training_labels=torch.from_numpy(ty)
    ntrain=len(train_seeds)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.00065,weight_decay=0.003)
    curve=[];best=-1.0
    ckpt=out/"language_019.pt"
    # Class weights balance uncommon outputs within each question category.
    counts=np.stack([np.bincount(ty[:,t],minlength=len(e18.LABELS)) for t in range(e19.TASKS)])
    freqs=counts / counts.sum(axis=1,keepdims=True).clip(min=1)
    weights=1/np.sqrt(freqs+0.07)
    weights=np.clip(weights,0.65,3.5)
    for epoch in range(opt.epochs):
        model.train()
        batch_loss=[];pair_rates=[]
        for step in range(opt.updates_per_epoch):
            rows=rng.integers(0,ntrain,size=opt.batch//2)
            tasks=rng.integers(0,e19.TASKS,size=len(rows))
            q1=[e19.TRAIN[int(t)][int(rng.integers(len(e19.TRAIN[int(t)])))] for t in tasks]
            q2=[e19.TRAIN[int(t)][int(rng.integers(len(e19.TRAIN[int(t)])))] for t in tasks]
            qs=e18.batch_questions(q1+q2)
            ix1=2*rows;ix2=2*rows+1
            ims=xf[torch.from_numpy(np.concatenate((ix1,ix2)))]
            labs=np.concatenate((ty[ix1,tasks],ty[ix2,tasks]))
            target=torch.from_numpy(labs)
            all_tasks=torch.from_numpy(np.concatenate((tasks,tasks)))
            reference=e18.batch_targets(labs)
            class_logits,word_logits=model(ims,qs,reference)
            per=F.cross_entropy(class_logits,target,reduction="none")
            sampled_weights=torch.from_numpy(weights[np.concatenate((tasks,tasks)),labs].astype(np.float32))
            answer_loss=(per*sampled_weights).mean()
            word_loss=F.cross_entropy(word_logits.reshape(-1,len(e18.VOC)),
                                      reference[:,1:].reshape(-1),ignore_index=0)
            task_loss=F.cross_entropy(model.classify_intent(qs),all_tasks)
            qa=model.encode_question(qs)
            h1=F.normalize(qa[:len(rows)],dim=-1)
            h2=F.normalize(qa[len(rows):],dim=-1)
            paraphrase_loss=(1-(h1*h2).sum(dim=-1)).mean()
            logits_a,logits_b=class_logits[:len(rows)],class_logits[len(rows):]
            true_a,true_b=target[:len(rows)],target[len(rows):]
            flip=true_a!=true_b
            order_loss=torch.zeros((),dtype=torch.float32)
            if bool(flip.any()):
                lp_a=F.log_softmax(logits_a[flip],dim=-1)
                lp_b=F.log_softmax(logits_b[flip],dim=-1)
                ia=true_a[flip]; ib=true_b[flip]
                ar=torch.arange(len(ia))
                positive=lp_a[ar,ia]-lp_b[ar,ia]
                negative=lp_b[ar,ib]-lp_a[ar,ib]
                order_loss=0.5*(F.relu(0.25-positive).mean()+F.relu(0.25-negative).mean())
                pair_rates.append(float(flip.float().mean()))
            loss=(answer_loss+0.24*word_loss+0.32*task_loss+
                  0.15*paraphrase_loss+0.20*order_loss)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
            optimizer.step()
            batch_loss.append(float(loss.item()))

        # Validation uses disjoint worlds, but not the held-out NOVEL question bank.
        val=e19.evaluation(model,vx,vy,e18.HELDOUT,omit_constant=True)
        pair=e19.order_pair_test(model,vx,vy,e18.HELDOUT)
        score=0.80*val["accuracy"]+0.20*pair["accuracy_both_correct_when_truth_changes"]
        info={"epoch":epoch+1,"train_loss":round(float(np.mean(batch_loss)),4),
              "validation_accuracy_19_tasks":val["accuracy"],
              "validation_pair_both":pair["accuracy_both_correct_when_truth_changes"],
              "validation_score":round(score,4),
              "counterfactual_batch_fraction":round(float(np.mean(pair_rates)),4)}
        curve.append(info);print("TRAIN019",json.dumps(info),flush=True)
        if score>best:
            best=score
            torch.save({"model":model.state_dict(),"seed":opt.seed,
                        "base_visual_sha256":engine.sha256,
                        "source_018_checkpoint":str(old.get("visual017sha256","")),
                        "original_018_vocabulary":e18.VOC,"score":best,
                        "train_worlds":ntrain,"epoch":epoch+1},ckpt)

    saved=torch.load(ckpt,map_location="cpu",weights_only=True)
    model.load_state_dict(saved["model"])
    baseline=e19.evaluation(original,xx,xy,e18.HELDOUT)
    result={
        "experiment":"019",
        "claim":"incremental neural visual-memory language learning; not a general language model",
        "model_017_checkpoint_sha256":engine.sha256,
        "model_018_previous_checkpoint_sha256":hashlib.sha256(Path(opt.previous).read_bytes()).hexdigest(),
        "model_019_checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "data":{"train_world_pairs":opt.train_worlds,"validation_world_pairs":opt.val_worlds,
                "blind_test_world_pairs":opt.test_worlds,"train_val_test_seed_overlap":0,
                "overlap_with_018_seeds":0,"blind_prompts_never_trained":True},
        "neural_parameters":sum(p.numel() for p in model.parameters()),
        "question_training_oov_fraction":e19.token_unknown_fraction([t for a in e19.TRAIN for t in a]),
        "blind_novel_question_oov_fraction":e19.token_unknown_fraction(e19.NOVEL),
        "baseline_018_old_heldout":baseline,
        "baseline_018_new_novel":e19.evaluation(original,xx,xy,e19.NOVEL),
        "baseline_018_order_pair":e19.order_pair_test(original,xx,xy,e18.HELDOUT),
        "model_019_training_wording":e19.evaluation(model,xx,xy,[a[0] for a in e19.TRAIN]),
        "model_019_old_heldout":e19.evaluation(model,xx,xy,e18.HELDOUT),
        "model_019_new_blind_novel":e19.evaluation(model,xx,xy,e19.NOVEL),
        "model_019_blank_memory":e19.evaluation(model,xx,xy,e18.HELDOUT,mode="blank"),
        "model_019_last_only":e19.evaluation(model,xx,xy,e18.HELDOUT,mode="last"),
        "model_019_reverse_order_ablation":e19.evaluation(model,xx,xy,e18.HELDOUT,mode="reverse"),
        "model_019_order_pair":e19.order_pair_test(model,xx,xy,e18.HELDOUT),
        "model_019_order_pair_new_novel":e19.order_pair_test(model,xx,xy,e19.NOVEL),
        "generated_sentences":e19.generation_samples(model,xx,xy,e19.NOVEL),
        "learning_curve":curve,
        "runtime_seconds":round(time.time()-began,1),
    }
    (out/"metrics_019.json").write_text(json.dumps(result,indent=2))
    summary={
        "baseline018_old_heldout":baseline["accuracy"],
        "model019_old_heldout":result["model_019_old_heldout"]["accuracy"],
        "baseline018_novel":result["baseline_018_new_novel"]["accuracy"],
        "model019_novel":result["model_019_new_blind_novel"]["accuracy"],
        "model019_blank":result["model_019_blank_memory"]["accuracy"],
        "baseline018_both_order":result["baseline_018_order_pair"]["accuracy_both_correct_when_truth_changes"],
        "model019_both_order":result["model_019_order_pair"]["accuracy_both_correct_when_truth_changes"],
        "selected_epoch":saved["epoch"],
        "runtime_seconds":result["runtime_seconds"],
    }
    print("EXPERIMENT019_FINAL",json.dumps(summary),flush=True)

if __name__=="__main__":main()
