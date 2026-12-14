"""Train Aurora 024-E state-transition imagination from HER existing images.

Original 017 vision encodes each event as 48 action and 48 scene-state
features. New language-evoked images were missing the latter. This compact
recurrent model learns visual state transitions only from real paired
original images; image-derived semantic labels are never inference inputs.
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

import imagination_024 as imag
import mental_language_024 as language
import mental_state_024 as states
import train_mental_024 as tasks
import train_bridge_024 as bridge
from worker.aurora_engine import AuroraEngine

ROOT=Path(__file__).resolve().parent
SEED=20261224028

def args():
    p=argparse.ArgumentParser()
    p.add_argument("--imagination",default=str(ROOT/"imagination_checkpoint/imagination_024.pt"))
    p.add_argument("--language",default=str(ROOT/"language_bridge_checkpoint/mental_language_024_bridge.pt"))
    p.add_argument("--out",default=str(ROOT/"results_024_state"))
    p.add_argument("--train-worlds",type=int,default=280)
    p.add_argument("--val-worlds",type=int,default=65)
    p.add_argument("--test-worlds",type=int,default=95)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--updates",type=int,default=130)
    p.add_argument("--batch",type=int,default=48)
    return p.parse_args()

@torch.inference_mode()
def test_state(net,actions,truth):
    net.eval()
    result=net(actions)
    return {"mae":round(float((result-truth).abs().mean()),5),
            "cosine":round(float(F.cosine_similarity(result,truth,dim=-1).mean()),5),
            "zeros_mae":round(float(truth.abs().mean()),5)}

def run():
    opt=args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    start=time.monotonic()
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    imagination_state=torch.load(opt.imagination,map_location="cpu",weights_only=True)
    language_state=torch.load(opt.language,map_location="cpu",weights_only=True)
    assert imagination_state["experiment"]=="024-image-language-alignment"
    assert language_state["experiment"]=="024-visual-verbal-bridge"
    assert imagination_state["external_LLM_weights_used"] is False
    assert language_state["pretrained_external_llm"] is False
    engine=AuroraEngine()
    assert engine.sha256==imagination_state["original_vision_sha256"]==language_state["visual_encoder_sha256"]
    imager=imag.VisualImagination024()
    imager.load_state_dict(imagination_state["model"],strict=True)
    imager.eval()
    for p in imager.parameters():p.requires_grad_(False)
    speaker=language.MentalImageryLanguage024()
    speaker.load_state_dict(language_state["model"],strict=True)
    speaker.eval()
    for p in speaker.parameters():p.requires_grad_(False)
    seeds=tasks.sample_seeds(rng,opt.train_worlds+opt.val_worlds+opt.test_worlds)
    n0=opt.train_worlds;n1=n0+opt.val_worlds
    train_s=seeds[:n0];val_s=seeds[n0:n1];test_s=seeds[n1:]
    with torch.inference_mode():
        raw_train,train_y=tasks.create_worlds(engine,train_s)
        raw_val,val_y=tasks.create_worlds(engine,val_s)
        raw_test,test_y=tasks.create_worlds(engine,test_s)
        text_train=bridge.verbal_imagery(imager,bridge.events_for_seeds(train_s),SEED+1)
        text_val=bridge.verbal_imagery(imager,bridge.events_for_seeds(val_s),SEED+2)
        text_test=bridge.verbal_imagery(imager,bridge.events_for_seeds(test_s),SEED+3,blind=True)
    net=states.MentalStateTransition024()
    count=states.weight_count(net)
    assert count<35000
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
    best=999;best_weights=None;epoch_best=0;curve=[]
    for epoch in range(opt.epochs):
        net.train();losses=[]
        for _ in range(opt.updates):
            indices=rng.integers(0,len(raw_train),size=opt.batch)
            input_actions=raw_train[indices,:,:48].clone()
            mask=rng.random(opt.batch)<0.6
            input_actions[mask]=text_train[indices,:,:,][:,:,:48][mask]
            truth=raw_train[indices,:,48:]
            guessed=net(input_actions)
            loss=F.smooth_l1_loss(guessed,truth)+.25*(1-F.cosine_similarity(guessed,truth,dim=-1)).mean()
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.0)
            optimizer.step()
            losses.append(float(loss.item()))
        real=test_state(net,raw_val[:,:,:48],raw_val[:,:,48:])
        imagined=test_state(net,text_val[:,:,:48],raw_val[:,:,48:])
        score=.4*real["mae"]+.6*imagined["mae"]
        row={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),4),
             "validation_real_images_mae":real["mae"],
             "validation_imagined_images_mae":imagined["mae"]}
        curve.append(row)
        print("AURORA024_STATE_EPOCH",json.dumps(row),flush=True)
        if score<best:
            best=score;best_weights=copy.deepcopy(net.state_dict());epoch_best=epoch+1
    net.load_state_dict(best_weights)
    net.eval()
    new_text_state=test_state(net,text_test[:,:,:48],raw_test[:,:,48:])
    original_state=test_state(net,raw_test[:,:,:48],raw_test[:,:,48:])
    with torch.inference_mode():
        full_text=torch.cat((text_test[:,:,:48],net(text_test[:,:,:48])),dim=-1)
        empty_state=text_test
    baseline=tasks.evaluate(speaker,empty_state,test_y,bridge.BLIND)
    proposed=tasks.evaluate(speaker,full_text,test_y,bridge.BLIND)
    mismatched=tasks.evaluate(speaker,full_text,test_y,bridge.BLIND,mode="shuffle")
    gap=proposed["nonconstant_accuracy"]-baseline["nonconstant_accuracy"]
    grounded=bool(new_text_state["mae"]<.72*new_text_state["zeros_mae"])
    qa_improves=bool(gap>.035 and
        proposed["nonconstant_accuracy"]-mismatched["nonconstant_accuracy"]>.09)
    accepted=bool(grounded and qa_improves)
    file=out/"mental_state_024.pt"
    torch.save({"model":net.state_dict(),"experiment":"024-mental-state-transitions",
      "visual_encoder_sha256":engine.sha256,
      "caption_encoder_sha256":hashlib.sha256(Path(opt.imagination).read_bytes()).hexdigest(),
      "trained_on_original_visual_state_latents":True,
      "external_pretrained_LLM_used":False,
      "production_approved":False},file)
    def public(r):return {k:v for k,v in r.items() if k!="predictions"}
    report={
        "experiment":"024-E",
        "goal":"Learn changing scene state from language-evoked visual action representations",
        "only_original_Aurora_visual_training":True,
        "other_pretrained_LLM_used":False,
        "state_model_weights":count,
        "language_weights":language.trainable_parameters(speaker),
        "caption_encoder_weights":imag.parameter_count(imag.VisualImagination024()),
        "combined_small_component_weights":count+language.trainable_parameters(speaker)+imag.parameter_count(imag.VisualImagination024()),
        "frozen_visual_encoder_sha256":engine.sha256,
        "new_worlds":{"train":len(train_s),"validation":len(val_s),"test":len(test_s)},
        "state_reconstruction_imagined_action":new_text_state,
        "state_reconstruction_real_action":original_state,
        "language_accuracy_no_imagined_state":public(baseline),
        "language_accuracy_with_imagined_state":public(proposed),
        "language_accuracy_wrong_episode":public(mismatched),
        "language_accuracy_difference":round(gap,4),
        "state_alignment_gate":grounded,"downstream_neural_speech_gate":qa_improves,
        "research_acceptance_gate":accepted,
        "checkpoint_sha256":hashlib.sha256(file.read_bytes()).hexdigest(),
        "selected_epoch":epoch_best,"curve":curve,
        "elapsed_seconds":round(time.monotonic()-start,1),
        "limitations":"Still only three characters, two objects and three locations. Action-to-state imagery is not arbitrary human thought or middle-school conversation."
    }
    (out/"metrics_024_state.json").write_text(json.dumps(report,indent=2)+"\n")
    print("AURORA024_STATE_FINAL",json.dumps({
        "accepted":accepted,
        "state_weights":count,
        "imagined_state_mae":new_text_state["mae"],
        "zero_state_mae":new_text_state["zeros_mae"],
        "visual_words_before":baseline["nonconstant_accuracy"],
        "visual_words_after":proposed["nonconstant_accuracy"],
        "wrong_episodic_memory":mismatched["nonconstant_accuracy"],
        "elapsed":report["elapsed_seconds"]}),flush=True)

if __name__=="__main__":run()
