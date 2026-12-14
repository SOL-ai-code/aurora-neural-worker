"""Experiment 024-C: repair small mental-image language's event-order errors.

Warm-starts 90,146 trained Aurora 024 weights. Every training pair contains
identical picture events reordered, with different expected answers where
order matters. Trainable weights remain unchanged; original image encoder
remains frozen. Unseen picture episodes and NEW question wording determine
whether this is a real improvement, not ordinary text memorization.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import experiment_018 as e18
import experiment_020 as e20
import mental_language_024 as mental
import train_mental_024 as prior
from worker.aurora_engine import AuroraEngine

ROOT=Path(__file__).resolve().parent
SEED=20261224026
FOCUS=(3,4,8,9,12,19)
NEW_BLIND=[
 "which character held the ball in the last pictured moment ?",
 "who is holding the book after every event has finished ?",
 "which individual first took possession of the ball ?",
 "what person last spoke to ask for the ball ?",
 "who last heard a question about the book ?",
 "the ball finally arrived at which place ?",
 "what was the book s final destination ?",
 "at what place was cara last seen traveling ?",
 "at ben s latest question who was carrying the ball ?",
 "did ada ask first before ben collected the ball ?",
 "what was the last thing that cara picked up ?",
 "what secret motive does the picture reveal for ben moving ?",
 "what observed action put the ball in its final location ?",
 "which person collected the ball most recently ?",
 "who collected the book in the last pickup ?",
 "where was ada last located in these pictures ?",
 "where was ben at the end of these scenes ?",
 "was the book ever collected by ben in the images ?",
 "was the ball ever collected by cara in the images ?",
 "name the person who traveled most recently in the story ?",
]
assert len(NEW_BLIND)==20
assert all(NEW_BLIND[t] not in e20.TRAIN[t] for t in range(20))
assert all(NEW_BLIND[t]!=prior.BLIND[t] for t in range(20))

def args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",default=str(ROOT/"baseline_024/mental_language_024.pt"))
    parser.add_argument("--out",default=str(ROOT/"results_024_temporal"))
    parser.add_argument("--train-worlds",type=int,default=340)
    parser.add_argument("--val-worlds",type=int,default=75)
    parser.add_argument("--test-worlds",type=int,default=105)
    parser.add_argument("--epochs",type=int,default=11)
    parser.add_argument("--updates",type=int,default=140)
    parser.add_argument("--batch-pairs",type=int,default=32)
    return parser.parse_args()

def main():
    opt=args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    begin=time.monotonic()
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    source=Path(opt.source)
    loaded=torch.load(source,map_location="cpu",weights_only=True)
    assert loaded["experiment"]=="024"
    assert loaded["pretrained_external_llm"] is False
    assert loaded["visual_memory_shape"]==[16,96]
    baseline=mental.MentalImageryLanguage024()
    baseline.load_state_dict(loaded["model"],strict=True);baseline.eval()
    candidate=mental.MentalImageryLanguage024()
    candidate.load_state_dict(loaded["model"],strict=True)
    n=mental.trainable_parameters(candidate)
    assert n==loaded["trainable_weights"] and n<160000
    engine=AuroraEngine()
    assert engine.sha256==loaded["visual_encoder_sha256"]
    seeds=prior.sample_seeds(rng,opt.train_worlds+opt.val_worlds+opt.test_worlds)
    train_s=seeds[:opt.train_worlds]
    val_s=seeds[opt.train_worlds:opt.train_worlds+opt.val_worlds]
    test_s=seeds[opt.train_worlds+opt.val_worlds:]
    with torch.inference_mode():
        train_images,train_y=prior.create_worlds(engine,train_s)
        val_images,val_y=prior.create_worlds(engine,val_s)
        test_images,test_y=prior.create_worlds(engine,test_s)
    weights=np.ones(20,dtype=np.float64)
    weights[list(FOCUS)]=4.0
    weights[11]=0.25
    weights/=weights.sum()
    optim=torch.optim.AdamW(candidate.parameters(),lr=.00040,weight_decay=.005)
    best=-99;selected=0;state=None;history=[]
    for epoch in range(opt.epochs):
        candidate.train();losses=[]
        for _ in range(opt.updates):
            worlds=rng.integers(0,opt.train_worlds,size=opt.batch_pairs)
            tasks=rng.choice(20,size=opt.batch_pairs,p=weights)
            indices=np.concatenate((2*worlds,2*worlds+1))
            asked=np.concatenate((tasks,tasks))
            questions=prior.task_questions(rng,asked)
            word,chars=mental.encode_questions(questions)
            truth=train_y[indices,asked]
            target=e18.batch_targets(truth.numpy())
            logits,tokens,_=candidate(train_images[indices],word,chars,target)
            classification=F.cross_entropy(logits,truth)
            speech=F.cross_entropy(tokens.reshape(-1,len(e18.VOC)),
                                   target[:,1:].reshape(-1),ignore_index=0)
            half=opt.batch_pairs
            changed=truth[:half]!=truth[half:]
            contrast=torch.zeros((),dtype=torch.float32)
            if bool(changed.any()):
                a=logits[:half][changed]
                b=logits[half:][changed]
                t_a=truth[:half][changed]
                t_b=truth[half:][changed]
                ar=torch.arange(len(t_a))
                contrast=(
                  F.relu(.30-(a[ar,t_a]-b[ar,t_a])).mean()
                  +F.relu(.30-(b[ar,t_b]-a[ar,t_b])).mean())
            loss=classification+.27*speech+.40*contrast
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(),2.5)
            optim.step();losses.append(float(loss.item()))
        val=prior.evaluate(candidate,val_images,val_y,[x[0] for x in e20.TRAIN])
        pairs=prior.pair_score(val["predictions"],val_y)
        score=.65*val["nonconstant_accuracy"]+.35*pairs["changed_prediction"]
        row={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
             "val_nonconstant":val["nonconstant_accuracy"],
             "val_order":pairs["changed_prediction"],"selection_score":round(score,4)}
        history.append(row)
        print("AURORA024_TEMPORAL_EPOCH",json.dumps(row),flush=True)
        if score>best:
            best=score;selected=epoch+1;state=copy.deepcopy(candidate.state_dict())
    candidate.load_state_dict(state);candidate.eval()
    before=prior.evaluate(baseline,test_images,test_y,NEW_BLIND)
    after=prior.evaluate(candidate,test_images,test_y,NEW_BLIND)
    blank=prior.evaluate(candidate,test_images,test_y,NEW_BLIND,mode="blank")
    shuffled=prior.evaluate(candidate,test_images,test_y,NEW_BLIND,mode="shuffle")
    old_pairs=prior.pair_score(before["predictions"],test_y)
    new_pairs=prior.pair_score(after["predictions"],test_y)
    word=prior.generated_speech(candidate,test_images,test_y,NEW_BLIND,samples=16)
    def clean(x):return {k:v for k,v in x.items() if k!="predictions"}
    gain=after["nonconstant_accuracy"]-before["nonconstant_accuracy"]
    margin=after["nonconstant_accuracy"]-blank["nonconstant_accuracy"]
    wrong=after["nonconstant_accuracy"]-shuffled["nonconstant_accuracy"]
    improved=bool(
        gain>=.025 and new_pairs["changed_prediction"]>=old_pairs["changed_prediction"]+.045
        and new_pairs["both_correct"]>=old_pairs["both_correct"]
        and margin>=.11 and wrong>=.08
        and word["sentence_matches_predicted_class"]>=.70)
    file=out/"mental_language_024_temporal.pt"
    torch.save({**loaded,"model":candidate.state_dict(),"experiment":"024-temporal",
               "parent_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
               "selected_epoch":selected,"production_approved":False},file)
    report={
        "experiment":"024-C","trained_from_other_LLM":False,
        "original_017_visual_sha256":engine.sha256,
        "trainable_weights":n,
        "paired_worlds":True,
        "train_worlds":len(train_s),"val_worlds":len(val_s),"test_worlds":len(test_s),
        "baseline_novel_wording":clean(before),"candidate_novel_wording":clean(after),
        "blank_images":clean(blank),"mismatched_image_memory":clean(shuffled),
        "baseline_pair_order":old_pairs,"candidate_pair_order":new_pairs,
        "candidate_spoken":word,
        "gain":round(gain,4),"image_ablation_gap":round(margin,4),
        "accepted":improved,"selected_epoch":selected,
        "parent_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "checkpoint_sha256":hashlib.sha256(file.read_bytes()).hexdigest(),
        "training_curve":history,"elapsed_seconds":round(time.monotonic()-begin,1),
        "limitations":"Only learned 20 task classes in a synthetic visual world; not a general conversational LLM."
    }
    (out/"metrics_024_temporal.json").write_text(json.dumps(report,indent=2)+"\n")
    print("AURORA024_TEMPORAL_FINAL",json.dumps({
        "accepted":improved,"weight_count":n,
        "before":before["nonconstant_accuracy"],
        "after":after["nonconstant_accuracy"],
        "order_before":old_pairs["changed_prediction"],
        "order_after":new_pairs["changed_prediction"],
        "blank":blank["nonconstant_accuracy"],
        "speech":word["sentence_matches_predicted_class"],
        "elapsed":report["elapsed_seconds"]}),flush=True)

if __name__=="__main__":
    main()
