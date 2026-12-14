"""Train Aurora's own words -> compressed neural mental-image bridge.

A small RNN learns to evoke an image embedding close to one produced by
Aurora's *already-trained* 017 vision. This is measured via novel caption
word order and image-retrieval controls. Not a generic pretrained LLM.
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

import base_015 as b
import experiment_019 as e19
import imagination_024 as imag
from worker.aurora_engine import AuroraEngine

ROOT=Path(__file__).resolve().parent
SEED=20261224025


def args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-worlds",type=int,default=240)
    p.add_argument("--val-worlds",type=int,default=48)
    p.add_argument("--test-worlds",type=int,default=72)
    p.add_argument("--epochs",type=int,default=9)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--out",default=str(ROOT/"results_024_imagination"))
    return p.parse_args()

def visual_pairs(engine,seeds):
    features=[];events=[];group=[]
    with torch.inference_mode():
        for world,seed in enumerate(seeds):
            image_pair,_=e19.story_pair(engine,int(seed))
            ev=b.event_sequence(int(seed),73,16)
            scenes=np.stack((ev,ev[::-1]))
            features.append(np.ascontiguousarray(image_pair[:,:,:48]).reshape(-1,48))
            events.append(scenes.reshape(-1,4))
            group.append(np.repeat(world,32))
    return (torch.from_numpy(np.concatenate(features).astype(np.float32)),
            np.concatenate(events),
            np.concatenate(group))

@torch.inference_mode()
def validation_loss(net,images,events):
    net.eval();losses=[]
    for i in range(0,len(images),128):
        captions=[imag.caption(e,0) for e in events[i:i+128]]
        code=net(imag.encode_text(captions))
        target=images[i:i+len(code)]
        loss=F.smooth_l1_loss(code,target)+0.5*(1-imag.similarity(code,target)).mean()
        losses.append(float(loss))
    return round(float(np.mean(losses)),6)

@torch.inference_mode()
def retrieve(net,images,events,group,blind=False,shuffled=False):
    net.eval();r=random.Random(94829)
    total=0;hits=0;samples=[]
    # Four-way retrieval requires four distinct event identities in one scene.
    for world in sorted(set(group)):
        indices=np.flatnonzero(group==world)
        used={}
        for idx in indices:
            key=tuple(map(int,events[idx]))
            if key not in used:used[key]=int(idx)
        choices=list(used.values())
        if len(choices)<4:continue
        for trial in range(6):
            candidates=r.sample(choices,4)
            true_pos=r.randrange(4)
            true_idx=candidates[true_pos]
            # If mispaired, replace the query with a different event's caption.
            query_idx=(candidates[(true_pos+1)%4] if shuffled else true_idx)
            text=imag.caption(events[query_idx],trial,blind=blind)
            expected=images[candidates]
            mental=net(imag.encode_text([text]))
            scores=F.cosine_similarity(expected,mental.expand(len(expected),-1),dim=-1)
            found=int(scores.argmax().item())
            hits+=int(found==true_pos);total+=1
            if len(samples)<10 and (trial%2==0):
                samples.append({"caption":text,"retrieved_correctly":found==true_pos,
                                "target_event":list(map(int,events[true_idx])),
                                "selected_event":list(map(int,events[candidates[found]]))})
    return {"accuracy":round(hits/max(1,total),4),"correct":hits,"n":total,
            "random_choice_baseline":0.25,"examples":samples}


def run():
    opt=args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    random.seed(SEED)
    begin=time.monotonic()
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    seeds=rng.choice(1_690_000_000,size=opt.train_worlds+opt.val_worlds+opt.test_worlds,
                     replace=False).astype(np.int64)+8_000_000
    train=seeds[:opt.train_worlds];validation=seeds[opt.train_worlds:opt.train_worlds+opt.val_worlds]
    test=seeds[opt.train_worlds+opt.val_worlds:]
    assert not set(train)&set(validation) and not set(train)&set(test) and not set(validation)&set(test)
    engine=AuroraEngine()
    images,events,groups=visual_pairs(engine,train)
    val_images,val_events,_=visual_pairs(engine,validation)
    test_images,test_events,test_groups=visual_pairs(engine,test)
    model=imag.VisualImagination024()
    n=imag.parameter_count(model)
    if n>=55000:raise AssertionError("Mental-imagery text adapter exceeds small-weight design")
    print("AURORA024_IMAGINATION_SOURCE",json.dumps({
        "trained_from_other_LLM":False,"frozen_017_visual_sha256":engine.sha256,
        "word_to_image_trainable_weights":n,
        "full_original_image_memory":False,
        "target":"Aurora frozen 017 action-image 48-dimensional neural representation",
        "train_pairs":len(images),"test_pairs":len(test_images)}),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.003)
    best=1e9;best_epoch=0;best_state=None;curve=[]
    for epoch in range(opt.epochs):
        model.train();losses=[]
        for _ in range(opt.steps):
            idx=rng.integers(0,len(images),size=opt.batch)
            captions=[imag.caption(events[i],int(rng.integers(0,3))) for i in idx]
            encoded=imag.encode_text(captions)
            actual=images[idx]
            predicted=model(encoded)
            loss=F.smooth_l1_loss(predicted,actual)+0.5*(1-imag.similarity(predicted,actual)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
            optimizer.step()
            losses.append(float(loss.item()))
        val=validation_loss(model,val_images,val_events)
        row={"epoch":epoch+1,"training_loss":round(float(np.mean(losses)),5),
             "validation_image_alignment_loss":val}
        curve.append(row)
        print("AURORA024_IMAGINATION_EPOCH",json.dumps(row),flush=True)
        if val<best:
            best=val;best_epoch=epoch+1;best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state);model.eval()
    normal=retrieve(model,test_images,test_events,test_groups,blind=True)
    shifted=retrieve(model,test_images,test_events,test_groups,blind=True,shuffled=True)
    train_form=retrieve(model,test_images,test_events,test_groups,blind=False)
    valid=bool(normal["accuracy"]>=0.56
        and normal["accuracy"]>=shifted["accuracy"]+0.18
        and normal["accuracy"]>0.25)
    saved=out/"imagination_024.pt"
    torch.save({"experiment":"024-image-language-alignment",
      "model":model.state_dict(),"vocabulary":imag.VOC,"original_vision_sha256":engine.sha256,
      "trainable_weights":n,"production_approved":False,
      "external_LLM_weights_used":False,"selected_epoch":best_epoch},saved)
    record={
      "experiment":"024-B","description":"Neural language codes produce Aurora 017 compressed visual images",
      "frozen_original_visual_encoder_sha256":engine.sha256,
      "trainable_weights":n,"comparison_023_dialogue_trainable_weights":1150782,
      "external_llm_used":False,
      "source_visual_encoding":"Frozen original 017 action image halves (first 48 of 16x96)",
      "train_worlds":len(train),"validation_worlds":len(validation),"test_worlds":len(test),
      "train_events":len(images),"test_events":len(test_images),
      "test_new_word_order":normal,
      "test_mismatched_query":shifted,
      "test_training_word_order":train_form,
      "gate_passed":valid,
      "checkpoint_sha256":hashlib.sha256(saved.read_bytes()).hexdigest(),
      "selected_epoch":best_epoch,"curve":curve,
      "elapsed_seconds":round(time.monotonic()-begin,1),
      "limitations":"Visual association learned for a tiny simulated world of 3 actors, 2 objects and 3 places. Not real open-ended conversation, imagination or independent mental life."
    }
    (out/"metrics_imagination_024.json").write_text(json.dumps(record,indent=2)+"\n")
    print("AURORA024_IMAGINATION_FINAL",json.dumps({
      "passed":valid,"parameters":n,"heldout_retrieval":normal["accuracy"],
      "mismatched_caption":shifted["accuracy"],
      "training_wording":train_form["accuracy"],
      "seconds":record["elapsed_seconds"]}),flush=True)

if __name__=="__main__":run()
