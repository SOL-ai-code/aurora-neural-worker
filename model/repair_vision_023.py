"""Aurora 023-B repair for native visual question generalization.

Original 023 exposed a severe paraphrase weakness: 'highest' 16%, subtraction
0% on unseen phrasing. This trains more question meanings with existing
vision weights, oversamples the weak tasks, and tests a NEW withheld phrasing
bank. Previous 023 blind prompts are now development data, not a blind score.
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

import visual_023 as v
import train_vision_023 as exp

HERE=Path(__file__).resolve().parent
MORE={
"highest":["identify the color of the bar with the largest reading ?",
           "which color represents the maximum value ?",
           "what bar is higher than all other bars ?",
           "which has the greatest height red blue or green ?"],
"lowest":["name the colored bar that is below the others ?",
          "which reading is the minimum ?", "identify the smallest colored bar ?"],
"red_value":["state the red bar reading in units ?",
             "which number is the red bar height ?"],
"blue_value":["state the blue bar reading in units ?",
              "which number is the blue bar height ?"],
"comparison":["does the blue reading exceed the green reading ?",
              "is green lower than blue ?", "does blue beat green in height ?"],
"difference":["subtract the red bar height from the blue bar height ?",
              "calculate blue minus red ?","what is blue height less red height ?",
              "find the difference between the blue and red heights ?"],
"fraction":["what portion of the three bars exceeds five units ?",
            "what fraction is above the five unit mark ?",
            "how many out of three bars exceed five ?"],
}
BLIND_TWO={
"highest":"which colored bar has the greatest measurement of them all ?",
"lowest":"which colored reading is below every other reading ?",
"red_value":"how much does the red colored column measure ?",
"blue_value":"how much does the blue colored column measure ?",
"comparison":"is the green bar shorter than the blue bar ?",
"difference":"what number do you get from blue minus red ?",
"fraction":"which fraction of the bars are above the number five ?",
}
assert set(MORE)==set(BLIND_TWO)==set(v.TASK_NAMES)
assert all(BLIND_TWO[t] not in v.TASKS[t]["train"]+v.TASKS[t]["blind"]+MORE[t] for t in v.TASK_NAMES)
TRAIN={task:list(dict.fromkeys(v.TASKS[task]["train"]+v.TASKS[task]["blind"]+MORE[task])) for task in v.TASK_NAMES}

@torch.no_grad()
def evaluate(model,images,heights,prompts,blank=False,shuffled=False):
    model.eval()
    if blank:images=torch.zeros_like(images)+245
    if shuffled:
        index=np.random.default_rng(3023).permutation(len(images))
        images=images[index]
    q=[];index=[];correct=[];by={}
    for task in v.TASK_NAMES:
        for j,values in enumerate(heights):
            q.append(prompts[task])
            index.append(j)
            correct.append(v.A2I[v.label(values,task)])
    questions=v.encode_questions(q)
    expected=np.array(correct)
    pred=[]
    for i in range(0,len(q),90):
        logit=model(images[index[i:i+90]],questions[i:i+90])
        pred.extend(logit.argmax(-1).cpu().tolist())
    pred=np.array(pred)
    for i,name in enumerate(v.TASK_NAMES):
        a=i*len(images);b=(i+1)*len(images)
        by[name]=round(float((pred[a:b]==expected[a:b]).mean()),4)
    return {"accuracy":round(float((pred==expected).mean()),4),
            "by_task":by,"n":len(expected)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(HERE/"checkpoints/vision_023.pt"))
    p.add_argument("--out",default=str(HERE/"results_023b_vision"))
    p.add_argument("--epochs",type=int,default=7)
    p.add_argument("--updates",type=int,default=120)
    p.add_argument("--batch",type=int,default=64)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261223024)
    rng=np.random.default_rng(20261223024)
    random.seed(20261223024)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    old=torch.load(args.source,weights_only=True,map_location="cpu")
    assert old.get("experiment")=="023" and old["vocabulary"]==v.VOC
    baseline=v.VisualQuestion023();baseline.load_state_dict(old["model"]);baseline.eval()
    model=v.VisualQuestion023();model.load_state_dict(old["model"])
    train,val,test=exp.dataset_combinations(20261223023)
    images,labels=exp.render_examples(train,830023,5)
    val_images,val_labels=exp.render_examples(val,830024,2)
    test_images,test_labels=exp.render_examples(test,830025,2)
    task_weights=np.ones(len(v.TASK_NAMES))
    task_weights[v.TASK_NAMES.index("highest")]=5
    task_weights[v.TASK_NAMES.index("difference")]=5
    task_weights/=task_weights.sum()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00032,weight_decay=.005)
    best=-1;chosen=0;best_weights=None;curve=[]
    for epoch in range(args.epochs):
        model.train();losses=[]
        for _ in range(args.updates):
            idx=rng.integers(len(images),size=args.batch)
            ids=rng.choice(len(v.TASK_NAMES),size=args.batch,p=task_weights)
            q=[random.choice(TRAIN[v.TASK_NAMES[int(t)]]) for t in ids]
            targets=[v.A2I[v.label(labels[int(j)],v.TASK_NAMES[int(t)])] for j,t in zip(idx,ids)]
            answer=model(images[idx],v.encode_questions(q))
            loss=F.cross_entropy(answer,torch.tensor(targets,dtype=torch.long))
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.5)
            optimizer.step();losses.append(float(loss.item()))
        val_prompt={t:v.TASKS[t]["train"][0] for t in v.TASK_NAMES}
        validation=evaluate(model,val_images,val_labels,val_prompt)
        score=0.3*validation["accuracy"]+0.35*validation["by_task"]["highest"]+0.35*validation["by_task"]["difference"]
        record={"epoch":epoch+1,"loss":round(float(np.mean(losses)),4),
                "validation":validation["accuracy"],"highest":validation["by_task"]["highest"],
                "difference":validation["by_task"]["difference"],"selection":round(score,4)}
        curve.append(record);print("AURORA023B_VISION_EPOCH",json.dumps(record),flush=True)
        if score>best:
            best=score;chosen=epoch+1;best_weights=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights);model.eval()
    before=evaluate(baseline,test_images,test_labels,BLIND_TWO)
    after=evaluate(model,test_images,test_labels,BLIND_TWO)
    blank=evaluate(model,test_images,test_labels,BLIND_TWO,blank=True)
    shuffled=evaluate(model,test_images,test_labels,BLIND_TWO,shuffled=True)
    regression=max(before["by_task"][task]-after["by_task"][task] for task in v.TASK_NAMES if task not in ("highest","difference"))
    good=bool(after["accuracy"]>=before["accuracy"]+.12
      and after["by_task"]["highest"]>=.60
      and after["by_task"]["difference"]>=.55
      and regression<=.13
      and after["accuracy"]>=blank["accuracy"]+.25
      and after["accuracy"]>=shuffled["accuracy"]+.16)
    saved=out/"vision_023b.pt"
    torch.save({"model":model.state_dict(),"experiment":"023b",
       "vocabulary":v.VOC,"answer_labels":v.ANSWERS,
       "parent_sha256":hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
       "selected_epoch":chosen,"production_approved":False},saved)
    metrics={
       "experiment":"023-B-vision","baseline":before,"candidate":after,
       "blank":blank,"shuffled":shuffled,
       "worst_other_task_regression":round(float(regression),4),
       "new_blind_phrasing_not_trained":True,
       "limitation":"Height triples use the original reserved test partition. New question sentences are withheld; the original 023 test was inspected for error analysis.",
       "gate_passed":good,"selected_epoch":chosen,
       "source_sha256":hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
       "checkpoint_sha256":hashlib.sha256(saved.read_bytes()).hexdigest(),
       "curve":curve,"seconds":round(time.monotonic()-started,1)
    }
    (out/"metrics_023b_vision.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print("AURORA023B_VISION_FINAL",json.dumps({
      "approved":good,"baseline":before["accuracy"],"candidate":after["accuracy"],
      "highest":after["by_task"]["highest"],"difference":after["by_task"]["difference"],
      "blank":blank["accuracy"],"regression":metrics["worst_other_task_regression"],
      "time":metrics["seconds"]}),flush=True)

if __name__=="__main__":
    main()
