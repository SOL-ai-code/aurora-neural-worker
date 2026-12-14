"""Aurora 023-B native language repair: multi-sentence numeric composition.

The first model missed addition in ~94% of test cases despite high aggregate
reading accuracy. Oversample that task, preserve conversation replay, and
test with a NEW held-out paraphrase; never claim full middle-school ability.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import dialogue_022 as original
import language_023 as school
import train_language_023 as evaluation

HERE=Path(__file__).resolve().parent
NEW_ADD_TRAIN=[
 "what is the combined number of collected samples ?",
 "how many samples were there after both days ?",
 "how many were collected on monday and tuesday in total ?",
 "what is the sum of samples across the two days ?",
 "how many samples were collected during both days together ?",
 "if the volunteers collected samples on each day how many in all ?",
]
NEW_ADD_BLIND=[
 "how many samples did they collect on monday plus tuesday ?",
 "what is the total number of samples after the two days ?",
]
assert all(q not in school.TEACH["addition"]["train"] for q in NEW_ADD_BLIND)
assert all(q not in NEW_ADD_TRAIN for q in NEW_ADD_BLIND)

def samples(seed,n,mode="train",replay=True):
    rng=random.Random(seed);out=[]
    for i in range(n):
        if replay and rng.random()<.24:
            x=original.generate_example(rng,"train" if mode=="train" else "blind")
            x["task"]="replay_"+x["task"]
        else:
            k="addition" if rng.random()<.49 else rng.choice(school.GRADE_TASKS)
            x=school.lesson(rng.randrange(10**12),kind="train" if mode=="train" else "blind",task=k)
            if k=="addition":
                x["question"]=rng.choice(
                    school.TEACH[k]["train"]+NEW_ADD_TRAIN if mode=="train" else NEW_ADD_BLIND)
        out.append(x)
    rng.shuffle(out)
    return out

def parse():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(HERE/"checkpoints/language_023.pt"))
    p.add_argument("--out",default=str(HERE/"results_023b_language"))
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--batch",type=int,default=64)
    return p.parse_args()

def main():
    args=parse()
    torch.set_num_threads(2)
    torch.manual_seed(20261223024)
    np.random.seed(20261223024 % (2**32))
    rng=np.random.default_rng(20261223024)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    previous=Path(args.source)
    weights=torch.load(previous,weights_only=True,map_location="cpu")
    assert weights["experiment"]=="023" and weights["vocabulary"]==school.VOC
    baseline=school.Dialogue023();baseline.load_state_dict(weights["model"]);baseline.eval()
    model=school.Dialogue023();model.load_state_dict(weights["model"])
    train=samples(20261223025,5900,mode="train",replay=True)
    val=samples(20261223026,800,mode="train",replay=True)
    # New blind question language was not used to choose an epoch:
    test=samples(20261223027,1000,mode="blind",replay=False)
    # Keep old 023 blind questions for a regression check only.
    replay=original.examples(20261223028,420,"blind")
    old_math=school.make_examples(20261223029,960,"blind",include_replay=False)
    orig_questions=school.TEACH["addition"]["blind"]
    assert all(q not in NEW_ADD_TRAIN for q in NEW_ADD_BLIND)
    train_x,train_y=school.batch(train)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00029,weight_decay=.005)
    best=999;chosen=None;epoch_best=0;curve=[]
    for epoch in range(args.epochs):
        model.train();losses=[]
        for _ in range(args.steps):
            ix=torch.tensor(rng.integers(0,len(train),size=args.batch),dtype=torch.long)
            x=train_x[ix];y=train_y[ix]
            logits=model(x,y)
            loss=F.cross_entropy(logits.reshape(-1,len(school.VOC)),
                     y[:,1:].reshape(-1),ignore_index=original.PAD)
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.5)
            optimizer.step()
            losses.append(float(loss.item()))
        val_loss=evaluation.val_loss(model,val)
        record={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
                "validation_loss":round(val_loss,4)}
        curve.append(record)
        print("AURORA023B_LANGUAGE_EPOCH",json.dumps(record),flush=True)
        if val_loss<best:
            best=val_loss;chosen=copy.deepcopy(model.state_dict());epoch_best=epoch+1
    model.load_state_dict(chosen)
    new_before=evaluation.generate_eval(baseline,test)
    new_after=evaluation.generate_eval(model,test)
    blank=evaluation.generate_eval(model,test,blank=True)
    old_before=evaluation.generate_eval(baseline,old_math)
    old_after=evaluation.generate_eval(model,old_math)
    replay_before=evaluation.generate_eval(baseline,replay)
    replay_after=evaluation.generate_eval(model,replay)
    critical_new=new_after["by_task"].get("addition",0)
    critical_prev=new_before["by_task"].get("addition",0)
    passed=bool(
      critical_new>=.40
      and critical_new>=critical_prev+.20
      and new_after["value_accuracy"]>=new_before["value_accuracy"]-.04
      and new_after["value_accuracy"]>=blank["value_accuracy"]+.22
      and old_after["exact"]>=old_before["exact"]-.06
      and replay_after["exact"]>=replay_before["exact"]-.06
    )
    checkpoint=out/"language_023b.pt"
    torch.save({"model":model.state_dict(),"experiment":"023b",
       "vocabulary":school.VOC,
       "parent_sha256":hashlib.sha256(previous.read_bytes()).hexdigest(),
       "selected_epoch":epoch_best,"production_approved":False,
       "grade_level_claim":False},checkpoint)
    summary={
        "experiment":"023B-native-language","gate_passed":passed,
        "prior_sha256":hashlib.sha256(previous.read_bytes()).hexdigest(),
        "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "fresh_question_paraphrases_not_trained":True,
        "new_blind_original":new_before,"new_blind_repaired":new_after,
        "blank_passage":blank,
        "original_023_blind_baseline":old_before,
        "original_023_blind_candidate":old_after,
        "old_dialogue_baseline":replay_before,
        "old_dialogue_candidate":replay_after,
        "selected_epoch":epoch_best,"learning_curve":curve,
        "elapsed_seconds":round(time.monotonic()-started,1),
        "limitations":"Narrow supervised arithmetic and short-passage environment; not grade-level certification."
    }
    (out/"metrics_023b_language.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("AURORA023B_LANGUAGE_FINAL",json.dumps({
        "gate":passed,"baseline_addition":critical_prev,"repaired_addition":critical_new,
        "overall_before":new_before["exact"],"overall_after":new_after["exact"],
        "blank_value":blank["value_accuracy"],"replay_before":replay_before["exact"],
        "replay_after":replay_after["exact"],"seconds":summary["elapsed_seconds"]
    }),flush=True)

if __name__=="__main__":
    main()
