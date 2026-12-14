"""Experiment 024-D: words -> mental image -> associative recall -> speech.

This REUSES Aurora's two trained native components:
  frozen 017 visual encoder (same Aurora identity)
  024-B words -> 48-dimensional visual event mental sketch (19,408 weights)
  024-A neural visual-memory language (90,146 weights).

Only the latter is fine-tuned. No other LLM, tokenizer, web model or service.
Training pairs original visual stories and verbal descriptions of those SAME
images. If speech works on a verbal scene, it must flow through the imagined
image vector, never through a hidden text-only answer branch.

A tiny three-character synthetic visual world is not general conversation.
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
import experiment_018 as e18
import experiment_019 as e19
import experiment_020 as e20
import imagination_024 as visionwords
import mental_language_024 as mental
import train_mental_024 as prior
from worker.aurora_engine import AuroraEngine

ROOT=Path(__file__).resolve().parent
SEED=20261224027

# NEW complete question wordings for the mixed-modality model's independent
# final test. They never appear in the training or selection dataset.
BLIND=[
 "which person holds the ball after all pictured events ?",
 "who ends up owning the book in these pictures ?",
 "which individual was earliest to collect the ball ?",
 "who was the last one to inquire about the ball ?",
 "who heard the last request concerning the book ?",
 "in what place does the ball finish up ?",
 "which place contains the book in the final moment ?",
 "what was the last place cara went toward ?",
 "when ben asked last who carried the ball at that time ?",
 "did ada ask for the ball before ben finally took it ?",
 "name the last object that cara collected ?",
 "do these pictures reveal ben s private thoughts for moving ?",
 "what visible action explains where the ball finished ?",
 "which person performed the final ball collection ?",
 "which person performed the final book collection ?",
 "what was ada s final place ?",
 "what was ben s final place ?",
 "was ben ever the person collecting the book ?",
 "did cara ever pick up the ball in the sequence ?",
 "who last traveled among the three characters ?",
]
assert len(BLIND)==20
assert all(BLIND[t] not in e20.TRAIN[t] for t in range(20))

def config():
    p=argparse.ArgumentParser()
    p.add_argument("--language",default=str(ROOT/"baseline_024/mental_language_024.pt"))
    p.add_argument("--imagination",default=str(ROOT/"imagination_checkpoint/imagination_024.pt"))
    p.add_argument("--out",default=str(ROOT/"results_024_bridge"))
    p.add_argument("--run-id",default="initial-024-bridge")
    p.add_argument("--train-worlds",type=int,default=330)
    p.add_argument("--val-worlds",type=int,default=75)
    p.add_argument("--test-worlds",type=int,default=110)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--updates",type=int,default=160)
    p.add_argument("--batch",type=int,default=64)
    return p.parse_args()

def events_for_seeds(seeds):
    pairs=[]
    for seed in seeds:
        events=b.event_sequence(int(seed),73,16)
        pairs.extend((events,np.ascontiguousarray(events[::-1])))
    return np.stack(pairs).astype(np.int64)

@torch.inference_mode()
def verbal_imagery(imager,events,seed,blind=False):
    r=random.Random(int(seed))
    captions=[visionwords.caption(e,variant=r.randrange(3),blind=blind)
        for story in events for e in story]
    x=visionwords.encode_text(captions)
    encoded=[]
    for i in range(0,len(x),256):
        encoded.append(imager(x[i:i+256]))
    action=torch.cat(encoded,dim=0).reshape(len(events),16,48)
    # We DO NOT invent the state-panel features: absent text means unknown
    # state. A learned temporal network must reason from imagined actions.
    state=torch.zeros_like(action)
    return torch.cat((action,state),dim=-1)

def short_report(data):
    return {k:v for k,v in data.items() if k!="predictions"}

def main():
    opt=config()
    torch.set_num_threads(2)
    run_seed=SEED if opt.run_id=="initial-024-bridge" else int(
        hashlib.sha256(("aurora-024-cycle-"+opt.run_id).encode()).hexdigest()[:12],16)
    torch.manual_seed(run_seed%(2**32))
    rng=np.random.default_rng(run_seed)
    begin=time.monotonic()
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    src=Path(opt.language)
    image=Path(opt.imagination)
    language_state=torch.load(src,weights_only=True,map_location="cpu")
    mental_state=torch.load(image,weights_only=True,map_location="cpu")
    assert language_state["experiment"] in ("024","024-visual-verbal-bridge")
    assert language_state["pretrained_external_llm"] is False
    assert mental_state["external_LLM_weights_used"] is False
    assert mental_state["experiment"]=="024-image-language-alignment"
    original=mental.MentalImageryLanguage024()
    original.load_state_dict(language_state["model"],strict=True)
    original.eval()
    net=mental.MentalImageryLanguage024()
    net.load_state_dict(language_state["model"],strict=True)
    imager=visionwords.VisualImagination024()
    imager.load_state_dict(mental_state["model"],strict=True)
    imager.eval()
    for p in imager.parameters():p.requires_grad_(False)
    assert mental.trainable_parameters(net)==language_state["trainable_weights"]
    assert visionwords.parameter_count(visionwords.VisualImagination024())==mental_state["trainable_weights"]
    engine=AuroraEngine()
    assert engine.sha256==language_state["visual_encoder_sha256"]==mental_state["original_vision_sha256"]
    seeds=prior.sample_seeds(rng,opt.train_worlds+opt.val_worlds+opt.test_worlds)
    train_s=seeds[:opt.train_worlds]
    val_s=seeds[opt.train_worlds:opt.train_worlds+opt.val_worlds]
    test_s=seeds[opt.train_worlds+opt.val_worlds:]
    with torch.inference_mode():
        train_visual,train_y=prior.create_worlds(engine,train_s)
        val_visual,val_y=prior.create_worlds(engine,val_s)
        test_visual,test_y=prior.create_worlds(engine,test_s)
        train_text=verbal_imagery(imager,events_for_seeds(train_s),seed=run_seed+1)
        val_text=verbal_imagery(imager,events_for_seeds(val_s),seed=run_seed+2)
        test_text=verbal_imagery(imager,events_for_seeds(test_s),seed=run_seed+3,blind=True)
    assert train_visual.shape==train_text.shape
    baseline_visual=prior.evaluate(original,test_visual,test_y,BLIND)
    baseline_text=prior.evaluate(original,test_text,test_y,BLIND)
    print("AURORA024_BRIDGE_COMPONENTS",json.dumps({
      "pretrained_other_LLM":False,
      "frozen_visual_sha":engine.sha256,
      "trainable_language":mental.trainable_parameters(net),
      "frozen_learned_imagination":mental_state["trainable_weights"],
      "combined_neural_weights":mental.trainable_parameters(net)+mental_state["trainable_weights"],
      "mental_memory_shape":[16,96],
      "text_memory_first48_imagined":True,
      "text_memory_last48_no_fabricated_state":True,
      "source_visual_baseline":baseline_visual["nonconstant_accuracy"],
      "source_verbal_baseline":baseline_text["nonconstant_accuracy"]}),flush=True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.003)
    best=-10;state=None;chosen=0;curve=[]
    for epoch in range(opt.epochs):
        net.train();losses=[]
        for _ in range(opt.updates):
            ids=rng.integers(0,len(train_visual),size=opt.batch)
            task=rng.integers(0,20,size=opt.batch)
            q=prior.task_questions(rng,task)
            w,ch=mental.encode_questions(q)
            target_labels=train_y[ids,task]
            target=e18.batch_targets(target_labels.numpy())
            sample=train_visual[ids].clone()
            use_imagined=rng.random(opt.batch)<.58
            sample[use_imagined]=train_text[ids][use_imagined]
            logits,speech,_=net(sample,w,ch,target)
            cls=F.cross_entropy(logits,target_labels)
            seq=F.cross_entropy(speech.reshape(-1,len(e18.VOC)),
                   target[:,1:].reshape(-1),ignore_index=0)
            loss=cls+.28*seq
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.5)
            optimizer.step()
            losses.append(float(loss.item()))
        net.eval()
        phrasing=[x[0] for x in e20.TRAIN]
        text_eval=prior.evaluate(net,val_text,val_y,phrasing)
        vision_eval=prior.evaluate(net,val_visual,val_y,phrasing)
        score=.60*text_eval["nonconstant_accuracy"]+.40*vision_eval["nonconstant_accuracy"]
        row={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
             "val_imagined_text":text_eval["nonconstant_accuracy"],
             "val_real_visual":vision_eval["nonconstant_accuracy"],
             "selection":round(score,4)}
        curve.append(row)
        print("AURORA024_BRIDGE_EPOCH",json.dumps(row),flush=True)
        if score>best:
            best=score;chosen=epoch+1;state=copy.deepcopy(net.state_dict())
    net.load_state_dict(state);net.eval()
    learned_text=prior.evaluate(net,test_text,test_y,BLIND)
    learned_vision=prior.evaluate(net,test_visual,test_y,BLIND)
    blank=prior.evaluate(net,test_text,test_y,BLIND,mode="blank")
    shuffled=prior.evaluate(net,test_text,test_y,BLIND,mode="shuffle")
    paired_text=prior.pair_score(learned_text["predictions"],test_y)
    spoken=prior.generated_speech(net,test_text,test_y,BLIND,samples=12)
    text_gap=learned_text["nonconstant_accuracy"]-blank["nonconstant_accuracy"]
    wrong_gap=learned_text["nonconstant_accuracy"]-shuffled["nonconstant_accuracy"]
    gain=learned_text["nonconstant_accuracy"]-baseline_text["nonconstant_accuracy"]
    visual_loss=baseline_visual["nonconstant_accuracy"]-learned_vision["nonconstant_accuracy"]
    gate=bool(
        learned_text["nonconstant_accuracy"]>=0.43
        and gain>=0.08
        and text_gap>=0.12 and wrong_gap>=0.10
        and visual_loss<=0.08
        and paired_text["changed_prediction"]>=0.28
        and spoken["sentence_matches_predicted_class"]>=.70
    )
    path=out/"mental_language_024_bridge.pt"
    torch.save({**language_state,
        "model":net.state_dict(),"experiment":"024-visual-verbal-bridge",
        "parent_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
        "imagination_parent_sha256":hashlib.sha256(image.read_bytes()).hexdigest(),
        "selected_epoch":chosen,"production_approved":False},path)
    stats={
       "experiment":"024-D","architecture":"Text -> Aurora trained neural image code -> compressed recalled memory -> small neural speech",
       "external_pretrained_LLM_used":False,
       "original_visual_sha256":engine.sha256,
       "language_trainable_weights":mental.trainable_parameters(net),
       "imagination_frozen_weights":mental_state["trainable_weights"],
       "total_two_network_parameters":mental.trainable_parameters(net)+mental_state["trainable_weights"],
       "run_id":opt.run_id,"run_seed":run_seed,
       "trained_worlds":len(train_s),"validation_worlds":len(val_s),"test_worlds":len(test_s),
       "visual_mental_shape":[16,96],
       "test_novel_visual_question_wording":True,
       "test_novel_spoken_event_word_order":True,
       "baseline_visual":short_report(baseline_visual),
       "baseline_spoken_memory":short_report(baseline_text),
       "trained_visual":short_report(learned_vision),
       "trained_spoken_imagery":short_report(learned_text),
       "blank_mental_memory":short_report(blank),
       "mismatched_imagined_memory":short_report(shuffled),
       "temporal_reverse_pairs":paired_text,
       "neural_word_generation":spoken,
       "spoken_imagery_gain":round(gain,4),
       "imagery_vs_blank_gap":round(text_gap,4),
       "imagery_vs_wrong_episode_gap":round(wrong_gap,4),
       "source_visual_accuracy_loss":round(visual_loss,4),
       "research_gate_passed":gate,
       "production_approved":False,
       "checksum":hashlib.sha256(path.read_bytes()).hexdigest(),
       "learning_curve":curve,"selected_epoch":chosen,
       "elapsed_seconds":round(time.monotonic()-begin,1),
       "limitations":"Synthetic verbal descriptions of 3 actors, 2 objects and 3 places only. This is NOT general conversation, actual spontaneous mental imagery, or Grade 6-8 language."
    }
    (out/"metrics_024_bridge.json").write_text(json.dumps(stats,indent=2)+"\n")
    print("AURORA024_BRIDGE_FINAL",json.dumps({
        "passed":gate,"original_text":baseline_text["nonconstant_accuracy"],
        "improved_text":learned_text["nonconstant_accuracy"],
        "original_visual":baseline_visual["nonconstant_accuracy"],
        "improved_visual":learned_vision["nonconstant_accuracy"],
        "blank":blank["nonconstant_accuracy"],
        "wrong_episode":shuffled["nonconstant_accuracy"],
        "imagery_gap":round(text_gap,4),"words":spoken["sentence_matches_predicted_class"],
        "parameters_total":stats["total_two_network_parameters"],
        "elapsed":stats["elapsed_seconds"]}),flush=True)

if __name__=="__main__":main()
