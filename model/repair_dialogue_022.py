"""Aurora Experiment 022-B: supervised paraphrase curriculum repair.

Starts from saved 022 neural weights. Builds additional conversational wording
with the same vocabulary. Training excludes entire reserved blind-2 prompts.
The model still generates its output autoregressively, not by answer lookup.
"""
from __future__ import annotations
import argparse
import copy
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
import dialogue_022 as d
from train_dialogue_022 import evaluate,counterfactual,teacher_eval

NEW_QUERIES={
"name":["which name did i give you ?","can you tell me my name again ?",
        "tell me the name that you remember ?","what name should you call me ?",
        "what did i tell you my name is ?"],
"color":["which color did i say i prefer ?","can you tell me what color i like ?",
         "please remind me of my favorite color ?","what did i tell you about my color ?",
         "do you recall my preferred color ?"],
"pet":["please remind me of the name of my pet ?","what name did i give my animal ?",
       "can you tell me what my pet is called ?","which pet name did i mention ?",
       "what is the name of my animal ?"],
"place":["can you recall which location i visited ?","tell me which place i went to ?",
         "what place did i say i visited ?","where did i go today ?",
         "do you remember where i went ?"],
"hobby":["tell me what activity i enjoy ?","can you recall the hobby i mentioned ?",
         "please remind me what i like doing ?","which favorite activity did i tell you ?",
         "do you remember what i enjoy doing ?"],
"creation":["can you tell me what i constructed ?","please remind me which thing i built ?",
            "what did i tell you i made ?","do you remember the thing i created ?",
            "which thing did i build earlier ?"],
"material":["what material did i say i used ?","can you remember what i used to make it ?",
            "tell me what it was built with ?","which material did i use earlier ?",
            "please remind me what i made it from ?"],
"game":["can you tell me which game i prefer ?","what did i say i like playing ?",
        "which game did i tell you i enjoy ?","please remind me of my favorite game ?",
        "do you remember which game i like ?"],
"greeting":["hello there aurora .","hello my friend aurora .","hey aurora how are you ?",
            "hi there .","good morning ."],
"identity":["can you tell me your name ?","please tell me who you are ?",
            "who is aurora ?","what name should i call you ?",
            "would you tell me your name ?"],
}
# Unseen complete sentences, withheld from training and checkpoint selection.
BLIND_TWO={
"name":"do you recall which name i gave you ?",
"color":"tell me again which color i liked ?",
"pet":"what was the name of the animal i told you about ?",
"place":"which location had i visited before our conversation ?",
"hobby":"remind me about the hobby i like ?",
"creation":"do you recall what i had built ?",
"material":"do you remember which material i used to build it ?",
"game":"please recall the game that i said i enjoy ?",
"greeting":"hey there aurora .",
"identity":"could you say what your name is ?",
}
assert set(NEW_QUERIES)==set(BLIND_TWO)==set(d.TASKS)
assert all(BLIND_TWO[task] not in NEW_QUERIES[task] for task in d.TASKS)
assert all(BLIND_TWO[task] not in d.SMALLTALK.get(task,{}).get("queries",[]) for task in d.SMALLTALK)

def make_examples(seed,n,split="train",repair=True,blind2=False):
    data=d.examples(seed,n,"train" if split!="blind" else "blind")
    rng=random.Random(int(seed)+55127)
    for row in data:
        key=row["task"]
        if blind2:
            row["question"]=BLIND_TWO[key]
        elif repair:
            if rng.random()<0.76:
                row["question"]=rng.choice(NEW_QUERIES[key])
    return data

def parse():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(ROOT/"baseline_022/dialogue_022.pt"))
    p.add_argument("--out",default=str(ROOT/"results_022b"))
    p.add_argument("--seed",type=int,default=20261222023)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--steps",type=int,default=115)
    p.add_argument("--batch",type=int,default=64)
    return p.parse_args()

def run():
    args=parse()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed);np.random.seed(args.seed%(2**32))
    random.seed(args.seed)
    rng=np.random.default_rng(args.seed)
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    began=time.time()
    raw=Path(args.source).read_bytes()
    loaded=torch.load(args.source,map_location="cpu",weights_only=True)
    if loaded.get("vocabulary")!=d.VOC or loaded.get("experiment")!="022":
        raise ValueError("022-B baseline checkpoint incompatible")
    original=d.Dialogue022();original.load_state_dict(loaded["model"]);original.eval()
    new=d.Dialogue022();new.load_state_dict(loaded["model"])
    train=make_examples(args.seed+11,6000,"train",repair=True)
    val=make_examples(args.seed+23,800,"validation",repair=True)
    test=make_examples(args.seed+41,1000,"blind",repair=False,blind2=True)
    old_test=make_examples(args.seed+41,1000,"blind",repair=False,blind2=False)
    train_x,train_y=d.batch(train)
    optim=torch.optim.AdamW(new.parameters(),lr=.00042,weight_decay=.003)
    best=float("inf");epoch_best=0;best_state=None;history=[]
    for epoch in range(args.epochs):
        new.train(); losses=[]
        for _ in range(args.steps):
            rows=torch.as_tensor(rng.integers(0,len(train),size=args.batch),dtype=torch.long)
            x=train_x[rows];y=train_y[rows]
            logits=new(x,y)
            loss=F.cross_entropy(logits.reshape(-1,len(d.VOC)),y[:,1:].reshape(-1),ignore_index=0)
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(new.parameters(),2.0)
            optim.step();losses.append(float(loss.item()))
        validation_loss=teacher_eval(new,val)
        row={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
             "validation_loss":validation_loss}
        history.append(row)
        print("AURORA022B_EPOCH",json.dumps(row),flush=True)
        if validation_loss<best:
            best=validation_loss;epoch_best=epoch+1;best_state=copy.deepcopy(new.state_dict())
    new.load_state_dict(best_state);new.eval()
    baseline=evaluate(original,test)
    proposed=evaluate(new,test)
    old_prompt_baseline=evaluate(original,old_test)
    old_prompt_new=evaluate(new,old_test)
    blank=evaluate(new,test,ablated=True)
    pairs_baseline=counterfactual(original,test,n=260)
    pairs_new=counterfactual(new,test,n=260)
    # Report all sources of regression, not only the new paraphrases.
    passed=bool(proposed["exact"]>=.52 and proposed["value_accuracy"]>=.60
      and proposed["value_accuracy"]>=blank["value_accuracy"]+.28
      and pairs_new["both_correct"]>=.47
      and pairs_new["answer_changed"]>=.66
      and proposed["by_task"].get("greeting",{}).get("exact",0)>=.70
      and proposed["by_task"].get("identity",{}).get("exact",0)>=.70
      and old_prompt_new["exact"]>=old_prompt_baseline["exact"]-.035)
    file=root/"dialogue_022b.pt"
    torch.save({"model":new.state_dict(),"vocabulary":d.VOC,
        "experiment":"022","training_revision":"paraphrase-022b","source_sha256":hashlib.sha256(raw).hexdigest(),
        "seed":args.seed,"selected_epoch":epoch_best,
        "production_approved":passed},file)
    report={"experiment":"022-B","gate_passed":passed,
        "source_checkpoint_sha256":hashlib.sha256(raw).hexdigest(),
        "checkpoint_sha256":hashlib.sha256(file.read_bytes()).hexdigest(),
        "synthetic_worlds":{"train":len(train),"validation":len(val),"blind":len(test)},
        "baseline_new_blind":baseline,"candidate_new_blind":proposed,
        "baseline_old_blind":old_prompt_baseline,"candidate_old_blind":old_prompt_new,
        "candidate_blank_history":blank,
        "baseline_changed_fact":pairs_baseline,
        "candidate_changed_fact":pairs_new,
        "selected_epoch":epoch_best,"curve":history,
        "runtime_seconds":round(time.time()-began,1),
        "warning":"New wording is held out as complete sentences; the 172-token vocabulary was established before the repair. This remains a small synthetic dialogue experiment."}
    (root/"metrics_022b.json").write_text(json.dumps(report,indent=2)+"\n")
    print("AURORA022B_FINAL",json.dumps({"passed":passed,"baseline_blind":baseline["exact"],
       "candidate_blind":proposed["exact"],"baseline_value":baseline["value_accuracy"],
       "candidate_value":proposed["value_accuracy"],"blank_value":blank["value_accuracy"],
       "counterfactual_both":pairs_new["both_correct"],"changed":pairs_new["answer_changed"],
       "identity":proposed["by_task"].get("identity"),"greeting":proposed["by_task"].get("greeting"),
       "epoch":epoch_best,"time":report["runtime_seconds"]}),flush=True)

if __name__=="__main__":run()
