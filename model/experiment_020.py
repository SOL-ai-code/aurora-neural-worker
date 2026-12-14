"""Experiment 020: trainable event-indexed visual memory and character-aware language.

No hand-written inference rules, answer lookups, or privileged event metadata enter
the test-time model. Simulator event/state labels supervise the visual EVENT READER
during training only. The live Experiment 017 model is unchanged.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import base_015 as b
import experiment_016 as e16
import experiment_018 as e18
import experiment_019 as e19

TASKS=e19.TASKS
FOCUS=(3,4,8,9,12)
MORE=[
 ["who possesses the ball when the story finishes ?", "tell me the final keeper of the ball ?"],
 ["who possesses the book when the story finishes ?", "tell me the final keeper of the book ?"],
 ["who initially grabbed the ball ?", "identify the first ball collector ?"],
 ["which person made the most recent ball request ?", "who requested the ball in the last asking event ?"],
 ["which person was asked about the book most recently ?", "identify the last person addressed about the book ?"],
 ["at the finish where was the ball ?", "give the final destination of the ball ?"],
 ["at the finish where was the book ?", "give the final destination of the book ?"],
 ["where had cara traveled most recently ?", "name the last location cara traveled to ?"],
 ["who possessed the ball during ben s last question about it ?", "when ben last requested the ball who held it ?"],
 ["did ada s request for the ball precede ben taking it ?", "was ada asking earlier than ben s last ball pickup ?"],
 ["name the most recent object picked up by cara ?", "what object did cara take most recently ?"],
 ["could you see the hidden reason ben traveled ?", "what unobserved motive did ben have ?"],
 ["which events caused the ball s final position ?", "what visibly brought the ball to its final place ?"],
 ["which character collected the ball at the latest time ?", "who most recently took the ball ?"],
 ["which character collected the book at the latest time ?", "who most recently took the book ?"],
 ["identify the final location of ada ?", "at the end where did ada end up ?"],
 ["identify the final location of ben ?", "at the end where did ben end up ?"],
 ["was there a moment when ben took the book ?", "did ben collect the book at any point ?"],
 ["was there a moment when cara took the ball ?", "did cara collect the ball at any point ?"],
 ["who traveled later than everyone else ?", "identify the latest moving person ?"],
]
BLIND=[
 "at story conclusion who possesses the ball ?",
 "upon completion who carries the book ?",
 "identify the earliest ball collector ?",
 "which character made the final request for the ball ?",
 "which character was the last recipient of a book question ?",
 "where was the ball located at the conclusion ?",
 "at the conclusion what place was the book in ?",
 "where did cara travel for the final time ?",
 "during ben s last ball inquiry who held it ?",
 "was ada s ball inquiry earlier than ben s pickup ?",
 "which object did cara acquire most recently ?",
 "what private reason made ben travel ?",
 "give the cause of the ball s eventual location ?",
 "who grabbed the ball for the last time ?",
 "who grabbed the book for the last time ?",
 "at completion what destination did ada occupy ?",
 "at completion what destination did ben occupy ?",
 "had ben ever grabbed the book in these scenes ?",
 "had cara ever grabbed the ball in these scenes ?",
 "who was the final traveler ?",
]
TRAIN=[list(dict.fromkeys([*e19.TRAIN[i],*MORE[i]])) for i in range(TASKS)]
assert len(MORE)==len(BLIND)==TASKS==20
assert all(BLIND[t] not in TRAIN[t] for t in range(TASKS))
assert all(len(x)>4 for x in TRAIN)

CHARS="abcdefghijklmnopqrstuvwxyz?.!"
CID={c:i+1 for i,c in enumerate(CHARS)}
CHARMAX=18

def qbatch(texts):
    """Retain old 018 word ids and supply character codes for unseen words."""
    word=e18.batch_questions(texts)
    chars=np.zeros((len(texts),e18.QMAX,CHARMAX),dtype=np.int64)
    for i,sentence in enumerate(texts):
        toks=(["<bos>"]+e18.tokenize(sentence)+["<eos>"])[:e18.QMAX]
        for j,tok in enumerate(toks):
            for k,char in enumerate(tok[:CHARMAX]):
                chars[i,j,k]=CID.get(char,0)
    return word,torch.from_numpy(chars)

class VisualLanguage020(e19.GroundedLanguage019):
    def __init__(self):
        super().__init__()
        h=128
        self.char_embedding=nn.Embedding(len(CID)+1,16,padding_idx=0)
        self.char_conv=nn.Conv1d(16,64,3,padding=1)
        self.char_gate=nn.Parameter(torch.tensor(-3.0))
        self.event_input=nn.Sequential(nn.Linear(96,h),nn.LayerNorm(h),nn.GELU())
        self.event_position=nn.Embedding(16,h)
        self.verb_head=nn.Linear(h,3)
        self.actor_head=nn.Linear(h,3)
        self.argument_head=nn.Linear(h,3)
        self.recipient_head=nn.Linear(h,4)
        self.state_head=nn.Linear(h,15)
        self.step_key=nn.Linear(h*2,h)
        self.question_key=nn.Linear(h,h)
        self.retrieve_fusion=nn.Sequential(nn.Linear(h*3,h),nn.GELU(),nn.LayerNorm(h))
        self.retrieve_residual=nn.Linear(h,h)
        self.retrieve_out=nn.Linear(h,len(e18.LABELS))
        self.class_to_decoder=nn.Linear(len(e18.LABELS),h,bias=False)
        for layer in (self.retrieve_residual,self.retrieve_out,self.class_to_decoder):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:nn.init.zeros_(layer.bias)

    def encode_question(self,question):
        if isinstance(question,tuple):
            tokens,characters=question
            bsz,qcount,maxchars=characters.shape
            x=self.char_embedding(characters).reshape(bsz*qcount,maxchars,-1).transpose(1,2)
            letter_features=F.gelu(self.char_conv(x)).mean(dim=-1).reshape(bsz,qcount,64)
            words=self.word(tokens)
            strength=torch.sigmoid(self.char_gate)
            strength=torch.where(tokens==e18.W2I["<unk>"],torch.ones_like(tokens,dtype=torch.float32),strength)
            embedded=words+strength.unsqueeze(-1)*letter_features
        else:
            tokens=question
            embedded=self.word(tokens)
        length=tokens.ne(0).sum(1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(embedded,length,batch_first=True,enforce_sorted=False)
        _,hidden=self.question(packed)
        return torch.cat((hidden[0],hidden[1]),dim=-1)

    def classify_intent(self,question):
        return self.task_head(self.encode_question(question))

    def event_features(self,mem):
        return self.event_input(mem)

    def auxiliary(self,mem):
        events=self.event_features(mem)
        return {
           "verb":self.verb_head(events),
           "actor":self.actor_head(events),
           "argument":self.argument_head(events),
           "recipient":self.recipient_head(events),
           "state":self.state_head(events).reshape(len(mem),len(mem[0]),5,3),
        }

    def core(self,mem,question,mode="normal"):
        if mode=="blank": mem=torch.zeros_like(mem)
        elif mode=="reverse": mem=mem.flip(1)
        elif mode=="last":mem=torch.cat([torch.zeros_like(mem[:,:-1]),mem[:,-1:]],dim=1)
        hs,_=self.timeline(self.mem_input(mem))
        q=self.encode_question(question)
        context,_=self.attention(q[:,None,:],hs,hs,need_weights=False)
        base_rep=self.fusion(torch.cat((q,context[:,0,:],hs[:,-1,:]),dim=-1))
        base_logits=self.answer_head(base_rep)
        steps=self.event_features(mem)
        position=self.event_position(torch.arange(steps.shape[1],device=steps.device))[None]
        keys=self.step_key(torch.cat((hs,steps+position),dim=-1))
        query=self.question_key(q)[:,None,:]
        scores=(keys*query).sum(-1)/math.sqrt(keys.shape[-1])
        att=F.softmax(scores,dim=1)
        selected=(att.unsqueeze(-1)*(steps+position)).sum(dim=1)
        local=self.retrieve_fusion(torch.cat((base_rep,selected,q),dim=-1))
        rep=base_rep+self.retrieve_residual(local)
        logits=base_logits+self.retrieve_out(local)
        return logits,rep

    def decoder_state(self,logits,rep):
        conditioned=rep+self.class_to_decoder(F.softmax(logits,dim=-1))
        return torch.tanh(self.decoder_initial(conditioned))[None]

    def forward(self,mem,question,answer=None,mode="normal"):
        logits,rep=self.core(mem,question,mode)
        if answer is None:return logits,None
        hidden=self.decoder_state(logits,rep)
        seq,_=self.decoder(self.word(answer[:,:-1]),hidden)
        return logits,self.token_head(seq)

    @torch.no_grad()
    def speak(self,mem,question,mode="normal"):
        self.eval()
        logits,rep=self.core(mem,question,mode)
        h=self.decoder_state(logits,rep)
        prev=torch.full((len(mem),1),e18.W2I["<bos>"],dtype=torch.long,device=mem.device)
        seq=[]
        for _ in range(e18.AMAX-1):
            output,h=self.decoder(self.word(prev),h)
            prev=self.token_head(output[:,-1:,:]).argmax(-1)
            seq.append(prev[:,0])
        return logits.argmax(-1),torch.stack(seq,dim=1)

def training_dataset(engine,seeds):
    """World event labels are used exclusively for learning/scoring, not inference."""
    memory,answers=e19.paired_dataset(engine,seeds)
    events=[];states=[]
    for seed in seeds:
        ev=b.event_sequence(int(seed),73,16)
        for scene in (ev,ev[::-1]):
            events.append(np.array(scene,copy=True).astype(np.int64))
            _,history=b.state_and_answers(scene)
            after=np.stack([np.concatenate((x[2],x[3])) for x in history])
            states.append(after.astype(np.int64))
    events=np.stack(events);states=np.stack(states)
    assert memory.shape[:2]==events.shape[:2]==states.shape[:2]
    return memory,answers,events,states

def forward_scores(model,mem,prompt,mode="normal",batch=96):
    q=qbatch([prompt])
    preds=[]
    with torch.no_grad():
        for i in range(0,len(mem),batch):
            inp=torch.from_numpy(mem[i:i+batch].astype(np.float32))
            qq=tuple(x.expand(len(inp),*x.shape[1:]) for x in q)
            y,_=model.core(inp,qq,mode)
            preds.append(y.argmax(-1).cpu().numpy())
    return np.concatenate(preds)

@torch.no_grad()
def evaluate(model,mem,labels,prompts,mode="normal"):
    model.eval();per={};hits=0;total=0;nonconstant_hits=0;nonconstant_total=0
    for t,question in enumerate(prompts):
        pred=forward_scores(model,mem,question,mode)
        good=int((pred==labels[:,t]).sum())
        hits+=good;total+=len(mem)
        if t!=11:nonconstant_hits+=good;nonconstant_total+=len(mem)
        per[str(t)]={"accuracy":round(good/len(mem),4),"n":int(len(mem))}
    return {"accuracy":round(hits/total,4),"nonconstant_accuracy":round(nonconstant_hits/nonconstant_total,4),
            "weak_tasks_accuracy":round(float(np.mean([per[str(i)]["accuracy"] for i in (3,4,8)])),4),
            "hits":hits,"n":total,"by_task":per,"question_oov_fraction":e19.token_unknown_fraction(prompts)}

@torch.no_grad()
def pairs(model,mem,labels,prompts):
    model.eval();changed=0;both=0;different=0;foc_changed=0;foc_both=0
    for t,q in enumerate(prompts):
        if t==11:continue
        idx=np.arange(len(mem)//2)
        a=idx*2; bidx=a+1
        need=labels[a,t]!=labels[bidx,t]
        p=forward_scores(model,mem,q)
        current=int(need.sum())
        joint=int(((p[a]==labels[a,t])&(p[bidx]==labels[bidx,t])&need).sum())
        changed+=current;both+=joint;different+=int(((p[a]!=p[bidx])&need).sum())
        if t in (3,4,8):
            foc_changed+=current;foc_both+=joint
    return {"both_correct":round(both/max(1,changed),4),
            "changed_predictions":round(different/max(1,changed),4),
            "changed_pairs":changed,"weak_both_correct":round(foc_both/max(1,foc_changed),4),
            "weak_changed_pairs":foc_changed}

@torch.no_grad()
def sentence_consistency(model,mem,labels,prompts,n=48):
    """Grammar response references are used for EVALUATION only, never inference."""
    model.eval();agree=0;truth_exact=0;correct_class=0;total=0;examples=[]
    for t,q in enumerate(prompts):
        m=torch.from_numpy(mem[:n].astype(np.float32))
        question=qbatch([q]*len(m))
        predicted,tokens=model.speak(m,question)
        for i in range(len(m)):
            y=int(predicted[i]);actual=e18.detokenize(tokens[i].numpy())
            expected_pred=e18.RESPONSES[y].replace(" .",".").strip()
            expected_true=e18.RESPONSES[int(labels[i,t])].replace(" .",".").strip()
            agree+=actual==expected_pred
            truth_exact+=actual==expected_true
            correct_class+=y==int(labels[i,t])
            total+=1
            if len(examples)<14 and (t in FOCUS or i==0):
                examples.append({"task":t,"question":q,"label":e18.LABELS[int(labels[i,t])],
                                 "predicted_label":e18.LABELS[y],"spoken":actual})
    return {"sentence_matches_predicted_label":round(agree/total,4),
            "sentence_matches_true_label":round(truth_exact/total,4),
            "classification_accuracy_same_samples":round(correct_class/total,4),
            "n":total,"examples":examples}

@torch.no_grad()
def baseline_sentences(original,mem,labels,prompts,n=48):
    original.eval();agree=0;correct=0;total=0
    for t,q in enumerate(prompts):
        m=torch.from_numpy(mem[:n].astype(np.float32))
        question=e18.batch_questions([q]*len(m))
        predicted,tokens=original.speak(m,question)
        for i in range(len(m)):
            y=int(predicted[i]);actual=e18.detokenize(tokens[i].numpy())
            expected=e18.RESPONSES[y].replace(" .",".").strip()
            agree+=actual==expected;correct+=y==int(labels[i,t]);total+=1
    return {"sentence_matches_predicted_label":round(agree/total,4),
            "classification_accuracy_same_samples":round(correct/total,4),"n":total}
