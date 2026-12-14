"""Aurora Experiment 022: learned, context-conditioned conversational language.

This is an independent neural dialogue branch within Aurora, never a pretrained
chatbot. Synthetic supervised conversations teach token generation and retrieving
facts across turns. At inference there is no response-template lookup, prompt
matching, or label passed from the simulator. This is NOT a general-purpose LLM.
"""
from __future__ import annotations

import re
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SLOTS={
 "name":{
   "values":["maya","nora","leo","tess","aria","milo","zane","ada","ben","cara","eli","iris"],
   "statements":["my name is {v} .","you can call me {v} .","i am {v} ."],
   "queries":["what is my name ?","do you remember my name ?","what should you call me ?"],
   "blind":["can you tell me the name i gave you ?","which name did i tell you ?"],
   "answer":"your name is {v} .",
 },
 "color":{
   "values":["red","blue","green","yellow","purple","orange","silver","gold"],
   "statements":["my favorite color is {v} .","i like the color {v} .","i prefer {v} ."],
   "queries":["what color do i like ?","which color is my favorite ?","do you remember my color ?"],
   "blind":["remind me of my preferred color ?","which color did i say i preferred ?"],
   "answer":"you like {v} .",
 },
 "pet":{
   "values":["miso","luna","pepper","buddy","pippin","olive","max","coco","nova","penny"],
   "statements":["my pet is named {v} .","i call my pet {v} .","my animal is called {v} ."],
   "queries":["what is my pet called ?","can you recall my pet name ?","what did i name my pet ?"],
   "blind":["please tell me the name of my pet ?","which name did my animal have ?"],
   "answer":"your pet is called {v} .",
 },
 "place":{
   "values":["library","forest","river","museum","garden","school","lake","park","beach"],
   "statements":["i went to the {v} .","today i visited the {v} .","we traveled to the {v} ."],
   "queries":["where did i go ?","what place did i visit ?","where did i travel ?"],
   "blind":["can you recall the place i visited ?","which location did i tell you about ?"],
   "answer":"you went to the {v} .",
 },
 "hobby":{
   "values":["drawing","painting","reading","dancing","singing","gardening","building","running"],
   "statements":["i enjoy {v} .","i like {v} .","my favorite activity is {v} ."],
   "queries":["what do i enjoy ?","what activity do i like ?","what is my favorite activity ?"],
   "blind":["can you recall what i enjoy doing ?","tell me the hobby i mentioned ?"],
   "answer":"you enjoy {v} .",
 },
 "creation":{
   "values":["castle","tower","bridge","house","robot","rocket","boat","train"],
   "statements":["i built a {v} .","i made a {v} .","today i created a {v} ."],
   "queries":["what did i build ?","what did i make ?","what did i create ?"],
   "blind":["remind me what i constructed ?","which thing did i create earlier ?"],
   "answer":"you built a {v} .",
 },
 "material":{
   "values":["blocks","wood","paper","clay","stone","cardboard","bricks","plastic"],
   "statements":["i used {v} to make it .","i made it from {v} .","it was built with {v} ."],
   "queries":["what did i use to build it ?","what was it made from ?","which material did i use ?"],
   "blind":["name the material i mentioned ?","can you recall what i used to make it ?"],
   "answer":"you used {v} .",
 },
 "game":{
   "values":["chess","pokemon","gundam","checkers","cards","puzzles","riftbound","tetris"],
   "statements":["i enjoy playing {v} .","my favorite game is {v} .","i like the game {v} ."],
   "queries":["what game do i like ?","what do i enjoy playing ?","which game is my favorite ?"],
   "blind":["tell me which game i said i enjoyed ?","what game did i mention earlier ?"],
   "answer":"you like playing {v} .",
 },
}
SMALLTALK={
 "greeting":{"queries":["hello aurora .","hi aurora .","good morning aurora ."],
    "blind":["hey aurora .","hello there aurora ."],"answer":"hello ."},
 "identity":{"queries":["what is your name ?","who are you aurora ?","tell me your name ?"],
    "blind":["what should i call you ?","can you tell me who you are ?"],"answer":"my name is aurora ."},
}
TASKS=list(SLOTS)+list(SMALLTALK)
SPECIAL=["<pad>","<bos>","<eos>","<unk>","<user>","<aurora>","<ask>"]
TKN=re.compile(r"[a-z]+|[?.!,]",re.IGNORECASE)
MAX_SRC=100
MAX_TGT=20

def tokenize(s):
    return TKN.findall(str(s).lower())

def build_vocab():
    texts=[]
    for slot,conf in SLOTS.items():
        texts+=conf["queries"]+conf["blind"]
        texts += [x.format(v=value) for value in conf["values"] for x in conf["statements"]]
        texts += [conf["answer"].format(v=value) for value in conf["values"]]
    for conf in SMALLTALK.values():
        texts+=conf["queries"]+conf["blind"]+[conf["answer"]]
    texts += ["actually my name is red .","wait i changed my mind .","okay .",
              "i told you this earlier .","remember that .","i said it already ."]
    return SPECIAL+sorted(set(token for s in texts for token in tokenize(s)))
VOC=build_vocab()
W2I={token:i for i,token in enumerate(VOC)}
assert len(set(VOC))==len(VOC)
PAD=0; BOS=1;EOS=2;UNK=3

def source_tokens(context,question):
    sequence=["<bos>"]
    for turn in list(context)[-8:]:
        role=turn.get("role","user")
        sequence.append("<aurora>" if role=="aurora" else "<user>")
        sequence+=tokenize(turn.get("body",""))[:40]
    sequence.append("<ask>")
    sequence+=tokenize(question)[:28]
    sequence.append("<eos>")
    # Preserve the last messages/current question if the history is long.
    return [sequence[0]]+sequence[-(MAX_SRC-1):] if len(sequence)>MAX_SRC else sequence

def to_ids(tokens,max_len):
    ids=[W2I.get(t,UNK) for t in tokens[:max_len]]
    return ids+[PAD]*(max_len-len(ids))

def batch(examples):
    inp=torch.tensor([to_ids(source_tokens(x["context"],x["question"]),MAX_SRC) for x in examples],
                     dtype=torch.long)
    y=torch.tensor([to_ids(["<bos>"]+tokenize(x["answer"])+["<eos>"],MAX_TGT) for x in examples],
                   dtype=torch.long)
    return inp,y

def encode_prompt(context,question):
    return torch.tensor([to_ids(source_tokens(context,question),MAX_SRC)],dtype=torch.long)

def decode_tokens(tokens):
    out=[]
    for token_id in tokens:
        w=VOC[int(token_id)]
        if w in ("<eos>","<pad>"):break
        if w not in SPECIAL:out.append(w)
    return " ".join(out).replace(" .",".").replace(" ?", "?").replace(" !","!").replace(" ,",",")

def generate_example(rng,split="train",force_task=None,forced_values=None):
    task=force_task or rng.choice(TASKS)
    if task in SMALLTALK:
        c=SMALLTALK[task]
        q=rng.choice(c["queries"] if split in ("train","validation") else c["blind"])
        return {"context":[],"question":q,"answer":c["answer"],"task":task,"value":None,
                "corrected":False}
    keys=list(SLOTS)
    chosen=rng.sample([k for k in keys if k!=task],k=rng.randint(2,4))
    chosen.insert(rng.randint(0,len(chosen)),task)
    values={k:rng.choice(SLOTS[k]["values"]) for k in chosen}
    if forced_values: values.update({k:v for k,v in forced_values.items() if k in values})
    context=[]
    corrected=rng.random()<0.28
    for key in chosen:
        item=SLOTS[key]
        conf=item["statements"]
        phr=rng.choice(conf).format(v=values[key])
        context.append({"role":"user","body":phr})
        if key==task and corrected:
            alternatives=[v for v in item["values"] if v!=values[key]]
            wrong=rng.choice(alternatives)
            # Latest statement always overrides the earlier value.
            context[-1]["body"]=rng.choice(conf).format(v=wrong)
            context.append({"role":"user","body":rng.choice(conf).format(v=values[key])})
    if rng.random()<0.35:
        context.insert(rng.randrange(len(context)+1),{"role":"aurora","body":"okay ."})
    if split=="train":
        question=rng.choice(SLOTS[task]["queries"])
    elif split=="validation":
        question=rng.choice(SLOTS[task]["queries"])
    else:
        question=rng.choice(SLOTS[task]["blind"])
    return {"context":context,"question":question,"answer":SLOTS[task]["answer"].format(v=values[task]),
            "task":task,"value":values[task],"corrected":corrected}

def examples(seed,n,split="train"):
    rng=random.Random(int(seed))
    return [generate_example(rng,split,force_task=TASKS[i%len(TASKS)]) for i in range(n)]

class Dialogue022(nn.Module):
    def __init__(self):
        super().__init__()
        embedding=96;hidden=128;encdim=256
        self.embedding=nn.Embedding(len(VOC),embedding,padding_idx=PAD)
        self.encoder=nn.GRU(embedding,hidden,bidirectional=True,batch_first=True)
        self.init=nn.Linear(encdim,encdim)
        self.key=nn.Linear(encdim,encdim)
        self.query=nn.Linear(encdim,encdim)
        self.decoder=nn.GRUCell(embedding+encdim,encdim)
        self.out=nn.Sequential(nn.Linear(encdim*2,encdim),nn.Tanh(),nn.Linear(encdim,len(VOC)))

    def encode(self,source):
        lengths=source.ne(PAD).sum(-1).clamp(min=1)
        packed=nn.utils.rnn.pack_padded_sequence(
            self.embedding(source),lengths.cpu(),batch_first=True,enforce_sorted=False)
        pack_out,h=self.encoder(packed)
        sequence,_=nn.utils.rnn.pad_packed_sequence(pack_out,batch_first=True,total_length=source.shape[1])
        last=torch.cat((h[-2],h[-1]),dim=-1)
        state=torch.tanh(self.init(last))
        return sequence,state,source.eq(PAD)

    def advance(self,prev,state,seq,padding):
        scores=torch.bmm(self.key(seq),self.query(state).unsqueeze(-1)).squeeze(-1)/16.0
        scores=scores.masked_fill(padding,-1e4)
        weights=F.softmax(scores,dim=-1)
        context=torch.bmm(weights[:,None,:],seq)[:,0,:]
        next_state=self.decoder(torch.cat((self.embedding(prev),context),dim=-1),state)
        logits=self.out(torch.cat((next_state,context),dim=-1))
        return next_state,logits

    def forward(self,source,target):
        sequence,state,mask=self.encode(source)
        logits=[]
        for step in range(target.size(1)-1):
            state,word=self.advance(target[:,step],state,sequence,mask)
            logits.append(word)
        return torch.stack(logits,dim=1)

    @torch.no_grad()
    def generate(self,source,max_tokens=MAX_TGT-1):
        self.eval()
        sequence,state,mask=self.encode(source)
        prev=torch.full((len(source),),BOS,device=source.device,dtype=torch.long)
        outputs=[];probs=[]
        ended=torch.zeros(len(source),dtype=torch.bool,device=source.device)
        for _ in range(max_tokens):
            state,logits=self.advance(prev,state,sequence,mask)
            likelihood=F.softmax(logits,dim=-1)
            selected=likelihood.argmax(-1)
            confidence=likelihood.gather(1,selected.unsqueeze(1)).squeeze(1)
            prev=torch.where(ended,torch.full_like(selected,EOS),selected)
            probs.append(confidence)
            outputs.append(prev)
            ended|=prev.eq(EOS)
            if bool(ended.all()):break
        return torch.stack(outputs,dim=1),torch.stack(probs,dim=1)
