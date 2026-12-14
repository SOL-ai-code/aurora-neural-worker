"""Train and blind-evaluate Aurora 022 conversational neural branch.

All dialogue responses are decoded autoregressively by a trained network.
No canned inference replies or template-based response selection. Synthetic
training dialogues supervise grammar, turn memory, recency and fact recall;
held-out phrasing and counterfactual replacements test generalization.
"""
import argparse
import copy
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import dialogue_022 as d

ROOT=Path(__file__).resolve().parent
def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=20261222022)
    p.add_argument("--train",type=int,default=4500)
    p.add_argument("--validation",type=int,default=700)
    p.add_argument("--test",type=int,default=1000)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--steps",type=int,default=145)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--out",default=str(ROOT/"results_022"))
    return p.parse_args()

def teacher_eval(model,data,batch_size=64):
    model.eval(); loss_total=0;num=0
    with torch.no_grad():
        for start in range(0,len(data),batch_size):
            x,y=d.batch(data[start:start+batch_size])
            logits=model(x,y)
            loss=F.cross_entropy(logits.reshape(-1,len(d.VOC)),y[:,1:].reshape(-1),
                                  ignore_index=0,reduction="sum")
            loss_total+=float(loss.item());num+=int(y[:,1:].ne(0).sum().item())
    return round(loss_total/max(1,num),5)

@torch.no_grad()
def evaluate(model,data,batch_size=64,ablated=False):
    model.eval()
    good=0;total=0;value_good=0;facts=0
    per=Counter();counts=Counter();examples=[]
    for start in range(0,len(data),batch_size):
        portion=data[start:start+batch_size]
        if ablated:
            portion=[{**sample,"context":[]} for sample in portion]
        x,_=d.batch(portion)
        tokens,probs=model.generate(x)
        for row,item in enumerate(portion):
            text=d.decode_tokens(tokens[row].tolist())
            expected=item["answer"].strip().replace(" .",".")
            ok=text==expected
            good+=ok;total+=1;per[item["task"]]+=int(ok);counts[item["task"]]+=1
            if item["value"] is not None:
                facts+=1
                value_good+=int(item["value"] in d.tokenize(text))
            if len(examples)<20 and ((item["task"] not in ("greeting","identity") and len(examples)<15) or len(examples)>=15):
                examples.append({"task":item["task"],"query":item["question"],
                                 "truth":expected,"generated":text,"exact":bool(ok),
                                 "context_turns":len(item["context"]),
                                 "corrected":bool(item["corrected"])})
    return {
        "exact":round(good/max(1,total),4),
        "value_accuracy":round(value_good/max(1,facts),4),
        "n":total,"fact_n":facts,
        "by_task":{task:{"exact":round(per[task]/counts[task],4),"n":counts[task]} for task in counts},
        "examples":examples,
    }

def counterfactual(model,data,n=300):
    """Change only one mentioned fact; the neural answer must change too."""
    rng=random.Random(9128703)
    sample=[copy.deepcopy(x) for x in data if x["task"] in d.SLOTS][:n]
    swapped=[]
    for item in sample:
        values=[v for v in d.SLOTS[item["task"]]["values"] if v!=item["value"]]
        revised=rng.choice(values)
        for turn in item["context"]:
            turn["body"]=re.sub(r"\b"+re.escape(item["value"])+r"\b",revised,turn["body"])
        item["answer"]=d.SLOTS[item["task"]]["answer"].format(v=revised)
        item["value"]=revised
        swapped.append(item)
    old=evaluate(model,[x for x in data if x["task"] in d.SLOTS][:n])
    new=evaluate(model,swapped)
    # Distinct predicted outputs are measured rather than assumed from accuracy.
    differences=0;correct_both=0
    with torch.no_grad():
        unmodified=[x for x in data if x["task"] in d.SLOTS][:n]
        for i in range(0,n,64):
            a=unmodified[i:i+64];b=swapped[i:i+64]
            ya=model.generate(d.batch(a)[0])[0]
            yb=model.generate(d.batch(b)[0])[0]
            for k in range(len(a)):
                text_a=d.decode_tokens(ya[k].tolist())
                text_b=d.decode_tokens(yb[k].tolist())
                differences+=int(text_a!=text_b)
                correct_both+=int(text_a==a[k]["answer"].replace(" .",".") and text_b==b[k]["answer"].replace(" .","."))
    return {"original_exact":old["exact"],"swapped_exact":new["exact"],
            "answer_changed":round(differences/max(1,n),4),
            "both_correct":round(correct_both/max(1,n),4),"n":n}

def run():
    opt=parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed%(2**32))
    random.seed(opt.seed)
    rng=np.random.default_rng(opt.seed)
    out=Path(opt.out);out.mkdir(parents=True,exist_ok=True)
    begun=time.time()
    train=d.examples(opt.seed+17,opt.train,"train")
    validation=d.examples(opt.seed+59,opt.validation,"validation")
    test=d.examples(opt.seed+99,opt.test,"blind")
    model=d.Dialogue022()
    optim=torch.optim.AdamW(model.parameters(),lr=0.0011,weight_decay=.006)
    best=999;best_epoch=0
    checkpoint=out/"dialogue_022.pt"
    history=[]
    print("AURORA022_DATA",json.dumps({"train":len(train),"validation":len(validation),
       "test":len(test),"vocabulary":len(d.VOC),
       "parameters":sum(x.numel() for x in model.parameters())}),flush=True)
    for epoch in range(opt.epochs):
        model.train();losses=[]
        for step in range(opt.steps):
            idx=rng.integers(0,len(train),size=opt.batch)
            examples=[train[int(i)] for i in idx]
            x,y=d.batch(examples)
            logits=model(x,y)
            loss=F.cross_entropy(logits.reshape(-1,len(d.VOC)),y[:,1:].reshape(-1),ignore_index=0)
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
            optim.step()
            losses.append(float(loss.item()))
        val_loss=teacher_eval(model,validation)
        row={"epoch":epoch+1,"training_loss":round(float(np.mean(losses)),4),"validation_teacher_forced_loss":val_loss}
        history.append(row)
        print("AURORA022_EPOCH",json.dumps(row),flush=True)
        if val_loss<best:
            best=val_loss
            best_epoch=epoch+1
            torch.save({"model":model.state_dict(),"vocabulary":d.VOC,"seed":opt.seed,
                        "experiment":"022","selected_epoch":best_epoch,
                        "architecture":"recurrent_text_attention_decoder",
                        "visual_baseline":"experiment-021-preserved"},
                       checkpoint)
    ckpt=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(ckpt["model"])
    result=evaluate(model,test)
    absent=evaluate(model,test,ablated=True)
    pair=counterfactual(model,test)
    exact_on_trained=evaluate(model,validation[:300])
    gate=bool(result["exact"]>=.55 and result["value_accuracy"]>=.7
              and absent["value_accuracy"]+.30 < result["value_accuracy"]
              and pair["both_correct"]>=.48
              and pair["answer_changed"]>=.65
              and result["by_task"].get("greeting",{}).get("exact",0)>=.60
              and result["by_task"].get("identity",{}).get("exact",0)>=.60)
    report={
      "experiment":"022",
      "description":"Autoregressive neural conversational language and multi-turn fact retrieval; synthetic dialogues only.",
      "disclaimer":"Not a general-purpose LLM, no real webcam scene learning, does not train directly on public chats.",
      "training":{"seed":opt.seed,"train":len(train),"validation":len(validation),
                  "blind":len(test),"selected_epoch":best_epoch,"new_examples_per_cycle":False},
      "weights_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      "vocab_size":len(d.VOC),"parameter_count":sum(x.numel() for x in model.parameters()),
      "heldout_question_phrasing":result,
      "validation_training_wording":exact_on_trained,
      "blank_history_ablation":absent,
      "counterfactual_fact_replacement":pair,
      "gate_passed":gate,
      "learning_curve":history,"runtime_seconds":round(time.time()-begun,1)
    }
    (out/"metrics_022.json").write_text(json.dumps(report,indent=2)+"\n")
    print("AURORA022_FINAL",json.dumps({
       "gate":gate,"heldout_exact":result["exact"],
       "fact_value_accuracy":result["value_accuracy"],
       "blank_fact_accuracy":absent["value_accuracy"],
       "pair_both":pair["both_correct"],"pair_changes":pair["answer_changed"],
       "greeting":result["by_task"].get("greeting"),"identity":result["by_task"].get("identity"),
       "chosen_epoch":best_epoch,"seconds":report["runtime_seconds"],
       "sha256":report["weights_sha256"]
    }),flush=True)

if __name__=="__main__":run()
