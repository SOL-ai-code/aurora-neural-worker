"""Experiment 018: learned language-to-visual-memory attention and token generation.

Ablations and untouched 017 model are controls. Simulator labels supervise TRAINING
and score blinded held-out stories, never enter inference. No scripted response
lookup is used when the model answers. This is a small experimental neural
language system, not a general LLM or a third-grade language model.
"""
from __future__ import annotations
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import base_015 as b
import experiment_016 as prior

EXTRA_TRAIN = [
 ["who was the last person to take the ball?", "who took the ball most recently?", "who last collected the ball?"],
 ["who was the last person to take the book?", "who took the book most recently?", "who last collected the book?"],
 ["where is ada now?", "where is ada at the end?", "at which place is ada?"],
 ["where is ben now?", "where is ben at the end?", "at which place is ben?"],
 ["did ben take the book?", "has ben picked up the book?", "was ben seen taking the book?"],
 ["did cara take the ball?", "has cara picked up the ball?", "was cara seen taking the ball?"],
 ["who moved last?", "who was the last person to move?", "who traveled most recently?"],
]
EXTRA_HOLDOUT = [
 "tell me who collected the ball last?",
 "tell me who collected the book last?",
 "which location did ada reach?",
 "which location did ben reach?",
 "was the book ever picked up by ben?",
 "was the ball ever picked up by cara?",
 "name the latest traveler?",
]
BASE_TRAIN = [list(x) for x in b.QUESTIONS] + [list(prior.EXTRA_QUESTIONS)]
BASE_HELDOUT = list(b.ALT_QUESTIONS) + [prior.EXTRA_ALT]
TRAIN = BASE_TRAIN + EXTRA_TRAIN
HELDOUT = BASE_HELDOUT + EXTRA_HOLDOUT
TASKS = len(TRAIN)
assert TASKS == 20 and len(HELDOUT) == TASKS
LABELS = prior.LABELS
RESPONSES = prior.RESPONSE_STRINGS

def tokenize(s):
    return re.findall(r"[a-z]+|[?.!]", s.lower())

SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
VOC = SPECIAL + sorted(set(tokenize(" ".join(
    [x for group in TRAIN for x in group] + HELDOUT + RESPONSES))))
W2I = {v:i for i,v in enumerate(VOC)}
QMAX = 32
AMAX = 30

def text_ids(s, width, bos=True):
    words = (["<bos>"] if bos else []) + tokenize(s) + ["<eos>"]
    return [W2I.get(x,3) for x in words[:width]] + [0] * max(0,width-len(words))

def batch_questions(texts):
    return torch.tensor([text_ids(t,QMAX) for t in texts],dtype=torch.long)

def batch_targets(labels):
    return torch.tensor([text_ids(RESPONSES[int(i)],AMAX) for i in labels],dtype=torch.long)

def detokenize(ids):
    words = []
    for v in ids:
        word = VOC[int(v)]
        if word in ("<pad>","<eos>"): break
        if word != "<bos>": words.append(word)
    return " ".join(words).replace(" .",".").replace(" ?", "?")

def episode_labels(seed):
    events=b.event_sequence(int(seed),73,16)
    baseline,hist=b.state_and_answers(events)
    cause=prior.causal_answer(events,hist)
    def last(verb, arg=None):
        ok=np.flatnonzero((events[:,0]==verb)&(True if arg is None else (events[:,2]==arg)))
        return int(events[ok[-1],1]) if len(ok) else 11
    def ever(actor,arg):
        return 8 if np.any((events[:,0]==0)&(events[:,1]==actor)&(events[:,2]==arg)) else 9
    extra=[
        last(0,0),
        last(0,1),
        3 + int(hist[-1][3][0]),
        3 + int(hist[-1][3][1]),
        ever(1,1),
        ever(2,0),
        last(2)
    ]
    return np.concatenate([baseline,np.array([cause]+extra,dtype=np.int64)])

class GroundedLanguage018(nn.Module):
    def __init__(self):
        super().__init__()
        h=128
        self.mem_input=nn.Sequential(nn.Linear(96,h),nn.LayerNorm(h),nn.GELU())
        self.timeline=nn.GRU(h,h,batch_first=True)
        self.word=nn.Embedding(len(VOC),64,padding_idx=0)
        self.question=nn.GRU(64,h//2,batch_first=True,bidirectional=True)
        self.attention=nn.MultiheadAttention(h,4,batch_first=True)
        self.fusion=nn.Sequential(nn.Linear(h*3,h),nn.GELU(),nn.LayerNorm(h))
        self.answer_head=nn.Linear(h,len(LABELS))
        self.decoder_initial=nn.Linear(h,h)
        self.decoder=nn.GRU(64,h,batch_first=True)
        self.token_head=nn.Linear(h,len(VOC))

    def core(self,mem,question,mode="normal"):
        if mode=="blank": mem=torch.zeros_like(mem)
        elif mode=="reverse": mem=mem.flip(1)
        elif mode=="last": mem=torch.cat((torch.zeros_like(mem[:,:-1]),mem[:,-1:]),dim=1)
        hs,_=self.timeline(self.mem_input(mem))
        count=question.ne(0).sum(1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(self.word(question),count,batch_first=True,enforce_sorted=False)
        _,qhidden=self.question(packed)
        q=torch.cat((qhidden[0],qhidden[1]),dim=-1)
        context,_=self.attention(q.unsqueeze(1),hs,hs,need_weights=False)
        rep=self.fusion(torch.cat((q,context[:,0,:],hs[:,-1,:]),dim=-1))
        return self.answer_head(rep),rep

    def forward(self,mem,question,answer=None,mode="normal"):
        classes,rep=self.core(mem,question,mode)
        if answer is None:return classes,None
        state=torch.tanh(self.decoder_initial(rep)).unsqueeze(0)
        sequence,_=self.decoder(self.word(answer[:,:-1]),state)
        return classes,self.token_head(sequence)

    @torch.no_grad()
    def speak(self,mem,question,mode="normal"):
        self.eval()
        logits,rep=self.core(mem,question,mode)
        h=torch.tanh(self.decoder_initial(rep)).unsqueeze(0)
        prev=torch.full((len(mem),1),W2I["<bos>"],dtype=torch.long,device=mem.device)
        sequence=[]
        for _ in range(AMAX-1):
            out,h=self.decoder(self.word(prev),h)
            prev=self.token_head(out[:,-1,:]).argmax(-1).unsqueeze(1)
            sequence.append(prev[:,0])
        return logits.argmax(-1),torch.stack(sequence,dim=1)

def prepare_codes(engine,seeds,progress=None):
    features=[]; labels=[]
    for ix,seed in enumerate(seeds):
        z,orig,_=engine.new_episode(int(seed))
        all_labels=episode_labels(seed)
        if not np.array_equal(all_labels[:prior.TOTAL_TASKS],orig):
            raise RuntimeError("Simulator and 017 memory generation disagree")
        features.append(z);labels.append(all_labels)
        if progress is not None and ((ix+1)%100==0 or ix+1==len(seeds)):
            progress(ix+1,len(seeds))
    return np.stack(features).astype(np.float16),np.stack(labels).astype(np.int64)

@torch.no_grad()
def evaluate(model,features,labels,wording="heldout",mode="normal"):
    model.eval()
    totals=0;correct=0;per={}
    for task in range(TASKS):
        truth=labels[:,task]
        hits=0
        prompt=HELDOUT[task] if wording=="heldout" else TRAIN[task][0]
        for a in range(0,len(labels),64):
            bnd=min(a+64,len(labels))
            x=torch.from_numpy(features[a:bnd].astype(np.float32))
            q=batch_questions([prompt]*(bnd-a))
            preds,_=model.core(x,q,mode=mode)
            hits+=int((preds.argmax(-1).numpy()==truth[a:bnd]).sum())
        totals+=len(labels); correct+=hits
        per[str(task)]={"accuracy":round(hits/len(labels),4),"n":int(len(labels))}
    return {"accuracy":round(correct/totals,4),"hits":correct,"n":totals,"by_task":per}

@torch.no_grad()
def baseline017(engine,features,labels,mode="normal"):
    engine.model.eval();hits=0;total=0
    for task in range(prior.TOTAL_TASKS):
        sentence=prior.EXTRA_QUESTIONS[0] if task==prior.TOTAL_TASKS-1 else b.QUESTIONS[task][0]
        q=torch.from_numpy(np.stack([prior.encode(sentence,prior.MAXQ)]*len(labels)))
        for a in range(0,len(features),64):
            z=torch.from_numpy(features[a:a+64].astype(np.float32))
            logit,_=engine.model.core(z,q[a:a+64],mode=mode)
            truth=labels[a:a+len(z),task]
            hits+=int((logit.argmax(-1).numpy()==truth).sum());total+=len(z)
    return {"accuracy":round(hits/total,4),"hits":hits,"n":total}

@torch.no_grad()
def samples(model,features,labels,count=12):
    samples=[]
    model.eval()
    for task in range(min(TASKS,count)):
        q=batch_questions([HELDOUT[task]])
        mem=torch.from_numpy(features[task:task+1].astype(np.float32))
        predicted,words=model.speak(mem,q)
        expected=int(labels[task,task])
        samples.append({
           "question":HELDOUT[task],
           "expected_label":LABELS[expected],
           "predicted_label":LABELS[int(predicted[0])],
           "generated":detokenize(words[0].numpy()),
           "reference_answer":RESPONSES[expected],
        })
    return samples
