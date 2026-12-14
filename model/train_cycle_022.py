"""Scheduled incremental Aurora 022 conversational research.

Runs new synthetic dialogues every cycle, warm-starting the latest accepted
conversation checkpoint. A challenger replaces it only if independent blind
utterances and counterfactual history checks improve without regression.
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
from train_dialogue_022 import teacher_eval,evaluate,counterfactual
from repair_dialogue_022 import make_examples


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(ROOT/"checkpoints/dialogue_022.pt"))
    p.add_argument("--out",default=str(ROOT/"results_cycle_022"))
    p.add_argument("--run-id",default="local-022-cycle")
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--steps",type=int,default=95)
    p.add_argument("--batch",type=int,default=56)
    return p.parse_args()

def main():
    opt=parse_args()
    torch.set_num_threads(2)
    seed=int(hashlib.sha256(("aurora-dialogue-022-"+opt.run_id).encode()).hexdigest()[:13],16)
    torch.manual_seed(seed);random.seed(seed)
    np.random.seed(seed%(2**32))
    rng=np.random.default_rng(seed)
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    path=Path(opt.source)
    previous_bytes=path.read_bytes()
    previous_sha=hashlib.sha256(previous_bytes).hexdigest()
    weights=torch.load(path,map_location="cpu",weights_only=True)
    if weights.get("experiment")!="022" or weights.get("vocabulary")!=d.VOC:
        raise ValueError("Current conversational checkpoint incompatible")
    baseline=d.Dialogue022();baseline.load_state_dict(weights["model"]);baseline.eval()
    candidate=d.Dialogue022();candidate.load_state_dict(weights["model"])
    train=make_examples(seed+7,1600,"train",repair=True)
    validation=make_examples(seed+17,300,"validation",repair=True)
    test=make_examples(seed+37,520,"blind",repair=False,blind2=True)
    optim=torch.optim.AdamW(candidate.parameters(),lr=0.00025,weight_decay=.005)
    best=1e5
    chosen=copy.deepcopy(candidate.state_dict())
    selected=0;hist=[]
    for epoch in range(opt.epochs):
        candidate.train();losses=[]
        for _ in range(opt.steps):
            idx=rng.integers(0,len(train),size=opt.batch)
            mini=[train[int(i)] for i in idx]
            x,y=d.batch(mini)
            logits=candidate(x,y)
            loss=F.cross_entropy(logits.reshape(-1,len(d.VOC)),y[:,1:].reshape(-1),ignore_index=0)
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(),2.0)
            optim.step();losses.append(float(loss.item()))
        val=teacher_eval(candidate,validation)
        row={"epoch":epoch+1,"loss":round(float(np.mean(losses)),4),"validation_loss":val}
        hist.append(row);print("AURORA022_CYCLE_EPOCH",json.dumps(row),flush=True)
        if val<best:
            best=val;selected=epoch+1;chosen=copy.deepcopy(candidate.state_dict())
    candidate.load_state_dict(chosen);candidate.eval()
    original=evaluate(baseline,test)
    proposed=evaluate(candidate,test)
    empty=evaluate(candidate,test,ablated=True)
    original_counter=counterfactual(baseline,test,n=180)
    proposed_counter=counterfactual(candidate,test,n=180)
    candidate_greet=proposed["by_task"].get("greeting",{}).get("exact",0)
    candidate_identity=proposed["by_task"].get("identity",{}).get("exact",0)
    prev_greet=original["by_task"].get("greeting",{}).get("exact",0)
    prev_identity=original["by_task"].get("identity",{}).get("exact",0)
    promote=bool(
        proposed["value_accuracy"]>=.67
        and proposed["exact"]>=.56
        and proposed["by_task"].get("greeting",{}).get("exact",0)>=.75
        and proposed["by_task"].get("identity",{}).get("exact",0)>=.75
        and proposed_counter["both_correct"]>=.50
        and proposed_counter["answer_changed"]>=.65
        and proposed["value_accuracy"]>=original["value_accuracy"]+.007
        and proposed["exact"]>=original["exact"]-.01
        and proposed_counter["both_correct"]>=original_counter["both_correct"]-.01
        and proposed_counter["answer_changed"]>=original_counter["answer_changed"]-.01
        and proposed["value_accuracy"]>=empty["value_accuracy"]+.25
        and candidate_greet>=prev_greet-.03 and candidate_identity>=prev_identity-.03
    )
    # Research learning can accumulate even before deployment-grade gates pass.
    # The public model remains frozen until the stronger 'promote' test passes.
    research_improved=bool(
        (proposed["value_accuracy"]>=original["value_accuracy"]+.004 and
         proposed["exact"]>=original["exact"]-.035 and
         proposed_counter["both_correct"]>=original_counter["both_correct"]-.035)
        or
        (proposed["exact"]>=original["exact"]+.008 and
         proposed["value_accuracy"]>=original["value_accuracy"]-.015 and
         proposed_counter["both_correct"]>=original_counter["both_correct"]-.025)
    )
    research_improved=bool(research_improved or promote)
    research_sha=None
    if research_improved:
        research_path=out/"research_022.pt"
        torch.save({"model":candidate.state_dict(),"experiment":"022",
                    "vocabulary":d.VOC,"seed":seed,"parent_sha256":previous_sha,
                    "selected_epoch":selected,"production_approved":False,
                    "training_scope":"incremental_research_unapproved"}, research_path)
        research_sha=hashlib.sha256(research_path.read_bytes()).hexdigest()
    saved=None
    if promote:
        p=out/"candidate_022.pt"
        torch.save({"model":candidate.state_dict(),"experiment":"022",
                    "vocabulary":d.VOC,"seed":seed,
                    "parent_sha256":previous_sha,"selected_epoch":selected,
                    "training_scope":"incremental_conversation_synthetic",
                    "production_approved":True},
                   p)
        saved=hashlib.sha256(p.read_bytes()).hexdigest()
    report={
      "experiment":"022-incremental","run_id":opt.run_id,"source_sha256":previous_sha,
      "proposed_sha256":saved,"approved":promote,
      "research_accepted":research_improved,"research_sha256":research_sha,
      "baseline_blind":original,"candidate_blind":proposed,
      "blank_history":empty,
      "baseline_counterfactual":original_counter,
      "candidate_counterfactual":proposed_counter,
      "train_count":len(train),"validation_count":len(validation),
      "blind_count":len(test),"seed":seed,"selected_epoch":selected,
      "train_curve":hist,"runtime_seconds":round(time.time()-start,1),
      "warning":"Synthetic dialogue grammar with fixed token vocabulary, not open-ended LLM or direct online user training."
    }
    (out/"metrics_022_cycle.json").write_text(json.dumps(report,indent=2)+"\n")
    (out/"promote.env").write_text(
       "PROMOTE="+("true" if promote else "false")+"\n"+
       "RESEARCH="+("true" if research_improved else "false")+"\n")
    print("AURORA022_CYCLE_FINAL",json.dumps({
       "promote":promote,"research":research_improved,
       "before_value":original["value_accuracy"],"after_value":proposed["value_accuracy"],
       "before_exact":original["exact"],"after_exact":proposed["exact"],
       "before_both":original_counter["both_correct"],"after_both":proposed_counter["both_correct"],
       "blank_value":empty["value_accuracy"],"chosen_epoch":selected,
       "sha256":saved,"duration":report["runtime_seconds"]}),flush=True)

if __name__=="__main__":main()
