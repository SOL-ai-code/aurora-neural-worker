"""Experiment 024: train original Aurora visual-memory -> small neural language.

Trains a NEW compact language head, not another LLM, using original Aurora
017 visual representations. 017 visual network stays frozen, and no pretrained
Qwen, GPT, Transformers, or outside model is loaded.

The benchmark is deliberately held out: episode seeds, question wording,
blank images, mismatched episodes and reversed timelines. Class targets are
simulator-derived during training only. The model never sees simulator event
metadata at inference.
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

import experiment_018 as e18
import experiment_019 as e19
import experiment_020 as e20
import mental_language_024 as mental
from worker.aurora_engine import AuroraEngine

ROOT=Path(__file__).resolve().parent
SEED=20261224024

# All of these complete sentences are withheld from gradient updates and
# checkpoint selection. They are checked on new visual episodes.
BLIND=[
 "in the final image who possesses the ball ?",
 "which character finished with the book ?",
 "who originally took possession of the ball ?",
 "which individual asked about the ball most recently ?",
 "who was spoken to most recently regarding the book ?",
 "where did the ball finally arrive ?",
 "in the final scene where is the book ?",
 "which destination did cara arrive at last ?",
 "at ben s last ball question who then owned the ball ?",
 "before ben picked it up had ada asked for the ball ?",
 "which object was the latest one collected by cara ?",
 "can these images tell us ben s secret reason for moving ?",
 "which observed event led to the ball s ending position ?",
 "who is the final collector of the ball ?",
 "who is the most recent collector of the book ?",
 "name ada s final destination in the story ?",
 "name ben s final destination in the story ?",
 "at any time did ben take the book ?",
 "at any time did cara take the ball ?",
 "who was the final individual to change location ?",
]
assert len(BLIND)==20
assert all(BLIND[i] not in e20.TRAIN[i] for i in range(20))


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-worlds",type=int,default=310)
    p.add_argument("--val-worlds",type=int,default=65)
    p.add_argument("--test-worlds",type=int,default=90)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--updates",type=int,default=140)
    p.add_argument("--batch",type=int,default=56)
    p.add_argument("--out",default=str(ROOT/"results_024"))
    return p.parse_args()

def sample_seeds(rng,total):
    # New independent 024 sequence. No use of test worlds in training.
    values=rng.choice(np.arange(1_200_000,1_700_000_000,dtype=np.int64),
                      size=total,replace=False)
    assert len(set(map(int,values)))==total
    return values

def create_worlds(engine,seeds):
    memories,answers=e19.paired_dataset(engine,seeds)
    assert memories.shape==(2*len(seeds),16,96)
    assert answers.shape==(2*len(seeds),20)
    return torch.from_numpy(memories.astype(np.float32)),torch.from_numpy(answers).long()

def task_questions(rng,indices):
    return [str(rng.choice(e20.TRAIN[int(t)])) for t in indices]

@torch.inference_mode()
def evaluate(model,memory,labels,phrases,mode="normal"):
    model.eval()
    summary={};hits=0;total=0;without_static_hits=0;without_static_total=0
    all_predictions=[]
    for task,question in enumerate(phrases):
        preds=[]
        for begin in range(0,len(memory),100):
            batch=memory[begin:begin+100]
            words,chars=mental.encode_questions([question]*len(batch))
            logits,_,_=model.infer(batch,words,chars,mode=mode)
            preds.extend(logits.argmax(-1).cpu().tolist())
        pred=np.asarray(preds)
        actual=labels[:,task].numpy()
        good=int((pred==actual).sum())
        hits+=good;total+=len(pred)
        if task!=11:
            without_static_hits+=good;without_static_total+=len(pred)
        summary[str(task)]={"accuracy":round(good/len(pred),4),
                            "n":len(pred)}
        all_predictions.append(pred)
    return {
      "accuracy":round(hits/total,4),
      "nonconstant_accuracy":round(without_static_hits/without_static_total,4),
      "n":total,"by_task":summary,
      "predictions":np.stack(all_predictions)
    }

@torch.inference_mode()
def pair_score(predictions,labels):
    # Each pair contains the same events in normal and reversed order.
    truths=labels.numpy()
    valid=0;both=0;changed_prediction=0
    for task in range(20):
        if task==11:continue
        true_a=true_b=none=None
        true_a=truths[0::2,task];true_b=truths[1::2,task]
        a=predictions[task,0::2];b=predictions[task,1::2]
        changed=true_a!=true_b
        valid+=int(changed.sum())
        both+=int(((a==true_a)&(b==true_b)&changed).sum())
        changed_prediction+=int(((a!=b)&changed).sum())
    return {"both_correct":round(both/max(valid,1),4),
            "changed_prediction":round(changed_prediction/max(valid,1),4),
            "changed_pairs":valid}

@torch.inference_mode()
def generated_speech(model,memory,labels,phrases,samples=18):
    model.eval();matched=0;real=0;count=0;items=[]
    for task,question in enumerate(phrases):
        im=memory[:samples]
        w,ch=mental.encode_questions([question]*len(im))
        output,sequence,_=model.speak(im,w,ch,max_words=12)
        for i in range(len(im)):
            sentence=e18.detokenize(sequence[i].cpu().numpy()).strip()
            predicted=e18.RESPONSES[int(output[i])].replace(" .",".").strip()
            target=e18.RESPONSES[int(labels[i,task])].replace(" .",".").strip()
            matched+=sentence==predicted
            real+=sentence==target
            count+=1
            if len(items)<16 and (task in [0,3,4,8,15,19]):
                items.append({"question":question,"spoken":sentence,
                              "expected":target,"matches":sentence==target})
    return {"n":count,
            "sentence_matches_predicted_class":round(matched/count,4),
            "sentence_matches_true_visual_scene":round(real/count,4),
            "examples":items}


def run():
    opt=parse_args()
    if min(opt.train_worlds,opt.val_worlds,opt.test_worlds,
           opt.epochs,opt.updates,opt.batch)<1:
        raise ValueError("All training sizes must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    rng=np.random.default_rng(SEED)
    start=time.monotonic()
    directory=Path(opt.out)
    directory.mkdir(parents=True,exist_ok=True)
    seeds=sample_seeds(rng,opt.train_worlds+opt.val_worlds+opt.test_worlds)
    train_s=seeds[:opt.train_worlds]
    validation_s=seeds[opt.train_worlds:opt.train_worlds+opt.val_worlds]
    test_s=seeds[opt.train_worlds+opt.val_worlds:]
    assert not set(train_s)&set(validation_s)
    assert not set(train_s)&set(test_s)
    assert not set(validation_s)&set(test_s)

    aurora=AuroraEngine()
    print("AURORA024_FROZEN_VISUAL",json.dumps({
        "sha256":aurora.sha256,
        "visual_checkpoint":"qa_continued_017.pt",
        "pretrained_language_model":False}),flush=True)
    with torch.inference_mode():
        train_images,train_labels=create_worlds(aurora,train_s)
        val_images,val_labels=create_worlds(aurora,validation_s)
        test_images,test_labels=create_worlds(aurora,test_s)
    net=mental.MentalImageryLanguage024()
    params=mental.trainable_parameters(net)
    print("AURORA024_NETWORK",json.dumps({
        "trainable_weights":params,
        "comparison_old_023_weights":1150782,
        "relative_weights_vs_old_023":round(params/1150782,4),
        "train_worlds":int(len(train_s)),
        "validation_worlds":int(len(validation_s)),
        "test_worlds":int(len(test_s)),
        "stored_visual_shape":[16,96],
        "trainable_image_encoder_weights":0}),flush=True)
    if params>=160000:
        raise AssertionError("Aurora 024 language model exceeded weight budget")

    optim=torch.optim.AdamW(net.parameters(),lr=0.0012,weight_decay=0.005)
    best=-1;best_state=None;best_epoch=0;history=[]
    for epoch in range(opt.epochs):
        net.train();all_losses=[]
        for _ in range(opt.updates):
            indexes=rng.integers(0,len(train_images),size=opt.batch)
            task_ids=rng.integers(0,20,size=opt.batch)
            qs=task_questions(rng,task_ids)
            words,chars=mental.encode_questions(qs)
            labels=train_labels[indexes,task_ids]
            target=e18.batch_targets(labels.cpu().numpy())
            logits,speech,_=net(train_images[indexes],words,chars,target)
            semantic_loss=F.cross_entropy(logits,labels)
            word_loss=F.cross_entropy(
                speech.reshape(-1,len(e18.VOC)),
                target[:,1:].reshape(-1),
                ignore_index=0)
            loss=semantic_loss+0.40*word_loss
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.5)
            optim.step()
            all_losses.append(float(loss.item()))
        validation=evaluate(net,val_images,val_labels,[x[0] for x in e20.TRAIN])
        score=validation["nonconstant_accuracy"]
        result={"epoch":epoch+1,
                "train_loss":round(float(np.mean(all_losses)),4),
                "validation_accuracy":validation["accuracy"],
                "nonconstant_accuracy":score}
        history.append(result)
        print("AURORA024_EPOCH",json.dumps(result),flush=True)
        if score>best:
            best=score;best_epoch=epoch+1;best_state=copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state);net.eval()

    normal=evaluate(net,test_images,test_labels,BLIND)
    blank=evaluate(net,test_images,test_labels,BLIND,mode="blank")
    shuffled=evaluate(net,test_images,test_labels,BLIND,mode="shuffle")
    reversed_frames=evaluate(net,test_images,test_labels,BLIND,mode="reverse")
    paired=pair_score(normal["predictions"],test_labels)
    spoken=generated_speech(net,test_images,test_labels,BLIND,samples=16)
    def strip(obj):return {k:v for k,v in obj.items() if k!="predictions"}
    control_gap=normal["nonconstant_accuracy"]-blank["nonconstant_accuracy"]
    shuffled_gap=normal["nonconstant_accuracy"]-shuffled["nonconstant_accuracy"]
    accepted=bool(normal["nonconstant_accuracy"]>=0.46
       and control_gap>=0.12 and shuffled_gap>=0.08
       and paired["changed_prediction"]>=0.40
       and spoken["sentence_matches_predicted_class"]>=0.68)
    checkpoint=directory/"mental_language_024.pt"
    torch.save({
        "experiment":"024","model":net.state_dict(),
        "vocabulary":e18.VOC,"labels":e18.LABELS,
        "visual_memory_shape":[16,96],
        "visual_encoder_sha256":aurora.sha256,
        "trainable_weights":params,
        "trained_only_from_original_aurora_visual_memory":True,
        "pretrained_external_llm":False,
        "production_approved":False,
        "selected_epoch":best_epoch
    },checkpoint)
    report={
       "experiment":"024",
       "goal":"Mental imagery first: words retrieve 16x96 Aurora visual memories and generate speech",
       "frozen_visual_checkpoint_sha256":aurora.sha256,
       "trainable_weights":params,
       "fewer_weights_than_023_dialogue":params<1150782,
       "weight_reduction_vs_023_dialogue":round(1-params/1150782,4),
       "external_pretrained_llm_used":False,
       "model_checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
       "seeds":{"first_train":int(train_s[0]),"first_test":int(test_s[0]),
                "disjoint_train_val_test":True},
       "data":{"train_worlds":len(train_s),"validation_worlds":len(validation_s),
               "test_worlds":len(test_s),"images":"Aurora 017 frozen encoder of synthetic action and state PNGs"},
       "validation_epoch":best_epoch,
       "novel_question_phrasing":strip(normal),
       "blank_mental_images":strip(blank),
       "mismatched_mental_images":strip(shuffled),
       "reverse_frame_control":strip(reversed_frames),
       "paired_event_order":paired,
       "autoregessive_speech":spoken,
       "visual_memory_gap":round(control_gap,4),
       "mismatched_memory_gap":round(shuffled_gap,4),
       "experimental_gate_passed":accepted,
       "trained_scope":"Closed-world synthetic visual memories, NOT middle-school conversation",
       "production_approved":False,
       "learning_curve":history,"elapsed_seconds":round(time.monotonic()-start,1)
    }
    (directory/"metrics_024.json").write_text(json.dumps(report,indent=2)+"\n")
    print("AURORA024_FINAL",json.dumps({
       "passed":accepted,"trainable_weights":params,
       "blind":normal["accuracy"],"nonconstant":normal["nonconstant_accuracy"],
       "blank":blank["nonconstant_accuracy"],
       "shuffled":shuffled["nonconstant_accuracy"],
       "order":paired["changed_prediction"],
       "speech":spoken["sentence_matches_predicted_class"],
       "seconds":report["elapsed_seconds"]}),flush=True)

if __name__=="__main__":
    run()
