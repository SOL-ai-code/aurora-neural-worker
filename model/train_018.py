"""Train Experiment 018 independently, using 017 visual representations as inputs.

This writes only separate exp018 files. It does not modify production 017.
All metrics compare hidden test stories, shuffled order, blank memory, and
held-out question wording. Text targets supervise language generation.
"""
import argparse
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

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
from worker.aurora_engine import AuroraEngine
import experiment_018 as ex

def arguments():
    p=argparse.ArgumentParser()
    p.add_argument("--train-worlds",type=int,default=400)
    p.add_argument("--val-worlds",type=int,default=90)
    p.add_argument("--test-worlds",type=int,default=100)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--updates-per-epoch",type=int,default=60)
    p.add_argument("--batch-size",type=int,default=48)
    p.add_argument("--seed",type=int,default=20261214018)
    p.add_argument("--out",default=str(HERE/"results_018"))
    return p.parse_args()

def main():
    opts=arguments()
    if min(opts.train_worlds,opts.val_worlds,opts.test_worlds,opts.epochs,opts.updates_per_epoch,opts.batch_size)<1:
        raise ValueError("Training settings must be positive")
    torch.set_num_threads(2)
    # Legacy NumPy MT19937 requires a 32-bit seed; keep the full seed elsewhere.
    np.random.seed(opts.seed % (2**32));random.seed(opts.seed);torch.manual_seed(opts.seed)
    out=Path(opts.out);out.mkdir(parents=True,exist_ok=True)
    model017=AuroraEngine()
    rng=np.random.default_rng(opts.seed)
    # Sample unique seed IDs directly: creating np.arange(1.9 billion) exhausts CI RAM.
    ordered=rng.choice(1900000000-1000000,
                       size=opts.train_worlds+opts.val_worlds+opts.test_worlds,
                       replace=False).astype(np.int64)+1000000
    stop=opts.train_worlds;vstop=stop+opts.val_worlds
    started=time.time()
    print("CACHE_VISUAL_CODES",flush=True)
    tr_x,tr_y=ex.prepare_codes(model017,ordered[:stop])
    va_x,va_y=ex.prepare_codes(model017,ordered[stop:vstop])
    te_x,te_y=ex.prepare_codes(model017,ordered[vstop:])
    model=ex.GroundedLanguage018()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005)
    best=-1.0
    curve=[]
    ckpt=out/"language_018.pt"
    for epoch in range(opts.epochs):
        model.train(); losses=[]
        for step in range(opts.updates_per_epoch):
            row=rng.integers(0,len(tr_y),size=opts.batch_size)
            tasks=rng.integers(0,ex.TASKS,size=opts.batch_size)
            texts=[ex.TRAIN[int(t)][int(rng.integers(0,len(ex.TRAIN[int(t)])))] for t in tasks]
            mem=torch.from_numpy(tr_x[row].astype(np.float32))
            qs=ex.batch_questions(texts)
            target=tr_y[row,tasks]
            answers=ex.batch_targets(target)
            logits,words=model(mem,qs,answers)
            loss=F.cross_entropy(logits,torch.from_numpy(target))
            loss+=0.4*F.cross_entropy(words.reshape(-1,len(ex.VOC)),answers[:,1:].reshape(-1),ignore_index=0)
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2)
            optimizer.step();losses.append(float(loss.item()))
        val=ex.evaluate(model,va_x,va_y,"trained")
        rec={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
             "validation_accuracy":val["accuracy"]}
        curve.append(rec);print("TRAIN018",json.dumps(rec),flush=True)
        if val["accuracy"]>best:
            best=val["accuracy"]
            torch.save({"model":model.state_dict(),"seed":opts.seed,
                        "train_worlds":opts.train_worlds,
                        "validation_accuracy":best,"visual017sha256":model017.sha256,
                        "vocabulary":ex.VOC,"task_count":ex.TASKS},ckpt)
    saved=torch.load(ckpt,map_location="cpu",weights_only=True)
    model.load_state_dict(saved["model"])
    # Distinct test split is never used for learning or checkpoint selection.
    report={
        "experiment":"018",
        "visual_checkpoint_sha256":model017.sha256,
        "random_seed":opts.seed,
        "story_counts":{"train":opts.train_worlds,"validation":opts.val_worlds,"test":opts.test_worlds},
        "tasks":ex.TASKS,
        "parameters":sum(p.numel() for p in model.parameters()),
        "model017_original_tasks":ex.baseline017(model017,te_x,te_y),
        "model018_trained_wording":ex.evaluate(model,te_x,te_y,"trained"),
        "model018_heldout_paraphrases":ex.evaluate(model,te_x,te_y,"heldout"),
        "model018_blank_memory":ex.evaluate(model,te_x,te_y,"trained","blank"),
        "model018_reversed_memory":ex.evaluate(model,te_x,te_y,"trained","reverse"),
        "model018_last_frame_only":ex.evaluate(model,te_x,te_y,"trained","last"),
        "sample_generation":ex.samples(model,te_x,te_y),
        "learning_curve":curve,
        "runtime_seconds":round(time.time()-started,1),
        "checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "conclusion":"This is closed-world learned language grounding, not open-ended LLM ability."
    }
    (out/"metrics_018.json").write_text(json.dumps(report,indent=2))
    print("EXPERIMENT018_FINAL",json.dumps({
        "model017_baseline":report["model017_original_tasks"]["accuracy"],
        "trained":report["model018_trained_wording"]["accuracy"],
        "heldout":report["model018_heldout_paraphrases"]["accuracy"],
        "blank":report["model018_blank_memory"]["accuracy"],
        "reverse":report["model018_reversed_memory"]["accuracy"],
        "checkpoint_sha256":report["checkpoint_sha256"]
    }),flush=True)

if __name__=="__main__":
    main()
