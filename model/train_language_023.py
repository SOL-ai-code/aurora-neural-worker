"""Train Aurora's OWN broader-vocabulary language model from 022 weights.

This is distinct from the unmodified Qwen pretrained transfer baseline. It
adds real trainable parameters and teaches short reading passages, word
problems, comparative reasoning and uncertainty. Its score is NOT a claim of
human middle-school-level language competency.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import dialogue_022 as old
import language_023 as curriculum

ROOT=Path(__file__).resolve().parent

def parse():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(ROOT/"checkpoints/dialogue_022.pt"))
    p.add_argument("--out",default=str(ROOT/"results_023_language"))
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--steps",type=int,default=115)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=20261223023)
    return p.parse_args()

@torch.no_grad()
def generate_eval(model,data,model_version="023",blank=False):
    model.eval()
    total=0;exact=0;truth_value=0;value_cases=0
    per=Counter();counts=Counter();samples=[]
    for begin in range(0,len(data),64):
        batch=data[begin:begin+64]
        if blank:
            inp=[{**x,"context":[]} for x in batch]
        else:inp=batch
        if model_version=="023":
            x,_=curriculum.batch(inp)
            pred=model.generate(x)
            texts=[curriculum.decode(row.tolist()) for row in pred]
        else:
            x,_=old.batch(inp)
            pred=model.generate(x)[0]
            texts=[old.detokenize(row.tolist()) if hasattr(old,"detokenize") else
                   old.decode_tokens(row.tolist()) for row in pred]
        for item,answer in zip(batch,texts):
            good=answer==item["answer"].replace(" .",".").strip()
            total+=1;exact+=int(good)
            per[item["task"]]+=int(good);counts[item["task"]]+=1
            if item.get("truth") is not None:
                value_cases+=1
                truth=str(item["truth"])
                tokens=answer.replace("."," ").split()
                truth_value+=int(truth in tokens)
            if len(samples)<18:
                samples.append({"task":item["task"],"question":item["question"],
                                "reference":item["answer"].replace(" .","."),
                                "generated":answer,"correct":bool(good)})
    return {
        "exact":round(exact/max(1,total),4),
        "value_accuracy":round(truth_value/max(1,value_cases),4),
        "total":total,"value_cases":value_cases,
        "by_task":{k:round(per[k]/counts[k],4) for k in counts},
        "examples":samples}

@torch.no_grad()
def val_loss(model,data):
    model.eval()
    sums=0;tokens=0
    for begin in range(0,len(data),64):
        x,y=curriculum.batch(data[begin:begin+64])
        logits=model(x,y)
        sums+=float(F.cross_entropy(logits.reshape(-1,len(curriculum.VOC)),
             y[:,1:].reshape(-1),ignore_index=old.PAD,reduction="sum").item())
        tokens+=int(y[:,1:].ne(old.PAD).sum())
    return sums/max(1,tokens)

def main():
    opt=parse()
    if min(opt.epochs,opt.steps,opt.batch)<1:raise ValueError("Positive training sizes required")
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed%(2**32))
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    began=time.monotonic()
    source=Path(opt.source)
    base=torch.load(source,map_location="cpu",weights_only=True)
    if base.get("experiment")!="022" or not base.get("production_approved") or base["vocabulary"]!=old.VOC:
        raise RuntimeError("Native 023 training requires an approved Experiment 022 source")
    reference=old.Dialogue022()
    reference.load_state_dict(base["model"],strict=True);reference.eval()
    model=curriculum.Dialogue023()
    model.warm_start(base["model"])
    train=curriculum.make_examples(opt.seed+1,6000,"train",include_replay=True)
    validation=curriculum.make_examples(opt.seed+2,820,"train",include_replay=True)
    blind=curriculum.make_examples(opt.seed+3,960,"blind",include_replay=False)
    replay=old.examples(opt.seed+19,480,"blind")
    for ex in replay:ex["task"]="replay_"+ex["task"]
    print("AURORA023_LANGUAGE_DATA",json.dumps({
        "original_vocab":len(old.VOC),"expanded_vocab":len(curriculum.VOC),
        "train_samples":len(train),"blind_samples":len(blind),
        "tasks":curriculum.GRADE_TASKS,
        "model_parameters":sum(p.numel() for p in model.parameters())}),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00052,weight_decay=.004)
    train_x,train_y=curriculum.batch(train)
    minimum=999.;best_state=None;best_epoch=0;curve=[]
    for epoch in range(opt.epochs):
        model.train();losses=[]
        rng=np.random.default_rng(opt.seed+epoch*17)
        for _ in range(opt.steps):
            ix=torch.tensor(rng.integers(0,len(train),size=opt.batch))
            x=train_x[ix];y=train_y[ix]
            logits=model(x,y)
            loss=F.cross_entropy(logits.reshape(-1,len(curriculum.VOC)),
                                 y[:,1:].reshape(-1),ignore_index=old.PAD)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.5)
            optimizer.step()
            losses.append(float(loss.item()))
        held=val_loss(model,validation)
        row={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
             "validation_loss":round(held,4)}
        curve.append(row);print("AURORA023_LANGUAGE_EPOCH",json.dumps(row),flush=True)
        if held<minimum:
            minimum=held;best_epoch=epoch+1;best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    blind_eval=generate_eval(model,blind)
    empty_eval=generate_eval(model,blind,blank=True)
    new_replay=generate_eval(model,replay)
    old_replay=generate_eval(reference,replay,model_version="022")
    # This gate does not certify grade level; it only says 023 beats previous
    # vocabulary-limited methods on a narrow synthetic curriculum.
    passed=bool(blind_eval["exact"]>=.60 and blind_eval["value_accuracy"]>=.65
                and blind_eval["value_accuracy"]>=empty_eval["value_accuracy"]+.22
                and new_replay["exact"]>=old_replay["exact"]-.08)
    checkpoint=out/"language_023.pt"
    torch.save({"model":model.state_dict(),"experiment":"023",
       "parent_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
       "vocabulary":curriculum.VOC,
       "training_source":"supervised synthetic reading/math/science and 022 replay",
       "selected_epoch":best_epoch,"grade_level_claim":False,
       "production_approved":False},checkpoint)
    report={
      "experiment":"023-native-language","parameters":sum(p.numel() for p in model.parameters()),
      "original_vocab":len(old.VOC),"vocab_size":len(curriculum.VOC),
      "parent_022_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
      "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      "heldout_phrasing":blind_eval,"blank_passage":empty_eval,
      "baseline_022_replay":old_replay,"trained_023_replay":new_replay,
      "narrow_research_gate_passed":passed,
      "middle_school_level_established":False,
      "limitations":"Synthetic reading and word problems are not comprehensive school-level language tests. Real-world image understanding evaluated separately.",
      "selected_epoch":best_epoch,"learning_curve":curve,
      "seconds":round(time.monotonic()-began,1)}
    (out/"metrics_023_language.json").write_text(json.dumps(report,indent=2)+"\n")
    print("AURORA023_LANGUAGE_FINAL",json.dumps({
         "narrow_gate":passed,"blind_exact":blind_eval["exact"],
         "blind_value":blind_eval["value_accuracy"],
         "blank_value":empty_eval["value_accuracy"],
         "old_replay":old_replay["exact"],"new_replay":new_replay["exact"],
         "epoch":best_epoch,"elapsed":report["seconds"]}),flush=True)

if __name__=="__main__":main()
