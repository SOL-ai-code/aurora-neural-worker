"""Train Aurora Experiment 023 on actual RGB images and natural-language questions.

A genuine neural CNN learns from real pixel arrays, not latent scene labels.
Test uses entirely withheld combinations of three bar heights, new noise
renderings, and never-trained question sentences. Blank-image and shuffled
image tests measure whether visual evidence matters.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import visual_023 as visual

ROOT=Path(__file__).resolve().parent

def args():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=7)
    p.add_argument("--updates",type=int,default=90)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=20261223023)
    p.add_argument("--out",default=str(ROOT/"results_023"))
    return p.parse_args()

def dataset_combinations(seed):
    triplets=list(itertools.permutations(range(1,10),3))
    rng=random.Random(seed)
    rng.shuffle(triplets)
    return triplets[:354],triplets[354:429],triplets[429:]

def render_examples(combos,seed,repeats):
    images=[];heights=[]
    for i,triplet in enumerate(combos):
        for j in range(repeats):
            images.append(visual.render_bars(triplet,seed+101*i+17*j))
            heights.append(triplet)
    return visual.pixel_tensor(np.stack(images)),np.asarray(heights,dtype=np.int64)

@torch.no_grad()
def evaluate(model,images,heights,blind=False,ablation=None):
    model.eval()
    if ablation=="blank":images=torch.zeros_like(images)+245
    if ablation=="shuffle":
        perm=torch.from_numpy(np.random.default_rng(90023).permutation(len(images)).copy())
        images=images[perm]
    qlist=[]
    image_ids=[]
    answers=[]
    task_ids=[]
    for task_index,task in enumerate(visual.TASK_NAMES):
        phrasing=visual.TASKS[task]["blind"][0] if blind else visual.TASKS[task]["train"][0]
        for img_index,triplet in enumerate(heights):
            qlist.append(phrasing)
            image_ids.append(img_index)
            answers.append(visual.A2I[visual.label(triplet,task)])
            task_ids.append(task)
    question=visual.encode_questions(qlist)
    actual=np.asarray(answers)
    predicted=[]
    for i in range(0,len(question),96):
        ix=image_ids[i:i+96]
        logits=model(images[ix],question[i:i+96])
        predicted.extend(logits.argmax(-1).cpu().tolist())
    pred=np.asarray(predicted)
    by_task={}
    for task in visual.TASK_NAMES:
        subset=np.asarray([name==task for name in task_ids])
        by_task[task]=round(float((actual[subset]==pred[subset]).mean()),4)
    return {"accuracy":round(float((actual==pred).mean()),4),
            "by_task":by_task,"correct":int((actual==pred).sum()),
            "n":int(len(actual))}

def main():
    opt=args()
    if min(opt.epochs,opt.updates,opt.batch)<1:raise ValueError("Use positive hyperparameters")
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed%(2**32))
    random.seed(opt.seed)
    rng=np.random.default_rng(opt.seed)
    directory=Path(opt.out)
    directory.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    training,val,test=dataset_combinations(opt.seed)
    assert len(set(training)&set(val))==0 and len(set(training)&set(test))==0
    assert len(set(val)&set(test))==0 and len(set(training))+len(val)+len(test)==504
    x,y=render_examples(training,opt.seed+11,4)
    xv,yv=render_examples(val,opt.seed+33,2)
    xt,yt=render_examples(test,opt.seed+77,2)
    model=visual.VisualQuestion023()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.004)
    count=sum(p.numel() for p in model.parameters())
    baseline=1/len(visual.ANSWERS)
    print("AURORA023_PIXEL_DATA",json.dumps({"pixels":list(x.shape),
        "train_triplets":len(training),"val_triplets":len(val),
        "heldout_triplets":len(test),"tasks":visual.TASK_NAMES,
        "neural_parameters":count,"random_aggregate_answer_chance":round(baseline,4)}),flush=True)
    best=-1;curve=[];saved=None
    for epoch in range(opt.epochs):
        model.train();losses=[]
        for update in range(opt.updates):
            indexes=rng.integers(0,len(x),size=opt.batch)
            tasks=rng.integers(0,len(visual.TASK_NAMES),size=opt.batch)
            phrasing=[]
            for task_id in tasks:
                choices=visual.TASKS[visual.TASK_NAMES[int(task_id)]]["train"]
                phrasing.append(choices[int(rng.integers(0,len(choices)))])
            q=visual.encode_questions(phrasing)
            labels=[visual.A2I[visual.label(y[idx],visual.TASK_NAMES[int(t)])] for idx,t in zip(indexes,tasks)]
            images=x[indexes]
            outputs=model(images,q)
            loss=F.cross_entropy(outputs,torch.tensor(labels,dtype=torch.long))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.0)
            optimizer.step()
            losses.append(float(loss.item()))
        checked=evaluate(model,xv,yv)
        record={"epoch":epoch+1,"loss":round(float(np.mean(losses)),4),
                "validation_accuracy":checked["accuracy"]}
        curve.append(record);print("AURORA023_VISION_EPOCH",json.dumps(record),flush=True)
        if checked["accuracy"]>best:
            best=checked["accuracy"]
            saved=copy.deepcopy(model.state_dict())
            best_epoch=epoch+1
    model.load_state_dict(saved)
    checkpoint=directory/"vision_023.pt"
    torch.save({"model":model.state_dict(),"experiment":"023",
       "architecture":"native_RGB_CNN_plus_neural_question_encoder",
       "vocabulary":visual.VOC,"answer_labels":visual.ANSWERS,
       "training_seed":opt.seed,"selected_epoch":best_epoch,
       "production_approved":False},checkpoint)
    normal=evaluate(model,xt,yt,blind=True)
    familiar=evaluate(model,xt,yt,blind=False)
    blank=evaluate(model,xt,yt,blind=True,ablation="blank")
    shuffled=evaluate(model,xt,yt,blind=True,ablation="shuffle")
    meaningful=normal["accuracy"]>=.60 and normal["accuracy"]-blank["accuracy"]>=.18 \
        and normal["accuracy"]-shuffled["accuracy"]>=.12
    outcome={
        "experiment":"023","source":"Real PIL RGB pixels, not precomputed visual latents",
        "learning_claim":"Neural visual chart comprehension on synthetic charts only",
        "limits":"Not trained to interpret ordinary photographs, not general 6th-8th-grade conversation",
        "seed":opt.seed,"train_triplets":len(training),"val_triplets":len(val),
        "heldout_triplets":len(test),"novel_height_triplets":True,
        "question_phrasing_heldout":True,"tasks":list(visual.TASK_NAMES),
        "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "selected_epoch":best_epoch,"parameters":count,"vision_proof_gate_passed":meaningful,
        "test_heldout_phrasing":normal,"test_familiar_phrasing":familiar,
        "blank_image_ablation":blank,"shuffled_image_ablation":shuffled,
        "learning_curve":curve,
        "elapsed_seconds":round(time.monotonic()-start,1)
    }
    (directory/"metrics_023.json").write_text(json.dumps(outcome,indent=2)+"\n")
    # Save a few actual unseen RGB images for manual inspection.
    for i in range(min(4,len(test))):
        from PIL import Image
        Image.fromarray(np.moveaxis(xt[i].numpy(),0,-1)).save(directory/f"heldout_chart_{i+1}.png")
    print("AURORA023_VISION_FINAL",json.dumps({
        "gate":meaningful,"test":normal["accuracy"],"familiar":familiar["accuracy"],
        "blank":blank["accuracy"],"shuffle":shuffled["accuracy"],
        "selected_epoch":best_epoch,"elapsed":outcome["elapsed_seconds"]}),flush=True)

if __name__=="__main__":main()
