"""Experiment 019: improve 018's paraphrase learning and temporal visual grounding.

Fine-tune the real Experiment 018 neural weights, without changing production 017.
Simulator event metadata supplies supervised TRAINING targets and held-out scoring
only. At inference the model sees learned 16x96 image latents and question tokens.
Text variants below are training examples, not answer lookup rules at inference.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
import base_015 as b
import experiment_016 as ex16
import experiment_018 as ex18

TASKS=ex18.TASKS
ADDITIONS=[
    ["at the end who has the ball ?", "who has the ball at the end ?"],
    ["at the end who has the book ?", "who has the book at the end ?"],
    ["who first picked up the ball ?", "which person took the ball first ?"],
    ["who asked about the ball last ?", "which person wanted the ball most recently ?"],
    ["who received the last request about the book ?", "who was asked about the book most recently ?"],
    ["at the end where is the ball ?", "where did the ball arrive at the end ?"],
    ["at the end where is the book ?", "where did the book arrive at the end ?"],
    ["which place did cara move to last ?", "where did cara travel last ?"],
    ["when ben asked about the ball who had it ?", "who had the ball at ben s last request ?"],
    ["before ben took it did ada ask for the ball ?", "was ada s ball request before ben took it ?"],
    ["which item did cara take last ?", "what item did cara most recently pick up ?"],
    ["what was ben thinking when he moved ?", "what caused ben to move ?"],
    ["how did the ball reach the last place ?", "explain what caused the ball to arrive ?"],
    ["which person took the ball last ?", "who collected the ball most recently ?"],
    ["which person took the book last ?", "who collected the book most recently ?"],
    ["where did ada arrive at the end ?", "at the end which place is ada at ?"],
    ["where did ben arrive at the end ?", "at the end which place is ben at ?"],
    ["did ben ever pick up the book ?", "was the book picked up by ben ?"],
    ["did cara ever pick up the ball ?", "was the ball picked up by cara ?"],
    ["who was the last person to move ?", "which person traveled last ?"],
]
# Truly withheld wording: never used for training nor checkpoint selection.
NOVEL=[
    "who is holding the ball at the end of the story ?",
    "at the end of the story who is holding the book ?",
    "tell me who picked up the ball first ?",
    "name the person who requested the ball last ?",
    "about the book who was asked last ?",
    "tell me the location of the ball now ?",
    "tell me the location of the book now ?",
    "where is cara after the last move ?",
    "about the ball when ben last asked who held it ?",
    "was ada asking before ben picked up the ball ?",
    "what was the last item cara collected ?",
    "tell me why ben was moving ?",
    "what brought the ball to its final location ?",
    "who took the ball at the last time ?",
    "who took the book at the last time ?",
    "name where ada ended up ?",
    "name where ben ended up ?",
    "was the book taken by ben in the story ?",
    "was the ball taken by cara in the story ?",
    "who traveled at the last time ?",
]
assert len(ADDITIONS)==TASKS==len(NOVEL)
TRAIN=[list(dict.fromkeys([*ex18.TRAIN[i],ex18.HELDOUT[i],*ADDITIONS[i]])) for i in range(TASKS)]
assert all(NOVEL[i] not in TRAIN[i] for i in range(TASKS))

class GroundedLanguage019(ex18.GroundedLanguage018):
    """Add a question-only semantic head; all answers still read visual memory."""
    def __init__(self):
        super().__init__()
        self.task_head=nn.Linear(128,TASKS)

    def encode_question(self, question):
        lengths=question.ne(0).sum(1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(
            self.word(question),lengths,batch_first=True,enforce_sorted=False
        )
        _,hidden=self.question(packed)
        return torch.cat((hidden[0],hidden[1]),dim=-1)

    def classify_intent(self, question):
        return self.task_head(self.encode_question(question))

def answer_labels(events):
    """Ground truth from event simulator for supervised training/scoring only."""
    original,hist=b.state_and_answers(events)
    cause=ex16.causal_answer(events,hist)
    def last(verb,arg=None):
        test=events[:,0]==verb
        if arg is not None:test=test & (events[:,2]==arg)
        found=np.flatnonzero(test)
        return int(events[found[-1],1]) if len(found) else 11
    def ever(actor,item):
        found=(events[:,0]==0)&(events[:,1]==actor)&(events[:,2]==item)
        return 8 if np.any(found) else 9
    extra=[last(0,0),last(0,1),3+int(hist[-1][3][0]),
           3+int(hist[-1][3][1]),ever(1,1),ever(2,0),last(2)]
    return np.concatenate((original,np.array([cause,*extra],dtype=np.int64)))

@torch.no_grad()
def story_pair(engine,seed):
    """Encode an original and a reordered story with identical event multiset."""
    seed=int(seed)
    normal,base_labels,_=engine.new_episode(seed)
    ev=b.event_sequence(seed,73,16)
    expected=answer_labels(ev)
    if not np.array_equal(base_labels,expected[:ex16.TOTAL_TASKS]):
        raise AssertionError("019 and 017 story targets disagree")
    rev=np.ascontiguousarray(ev[::-1])
    labels_rev=answer_labels(rev)
    _,hist=b.state_and_answers(rev)
    actions=b.render_story(rev,split=7300000+seed)
    scenes=np.stack([ex16.state_panel(h[2],h[3]) for h in hist])
    new=engine.model.visual.latent(torch.from_numpy(actions),torch.from_numpy(scenes)).numpy().astype(np.float16)
    assert normal.shape==new.shape==(16,96)
    return (np.stack((normal,new)),np.stack((expected,labels_rev)))

def paired_dataset(engine,seeds):
    features=[];targets=[]
    for seed in seeds:
        images,labels=story_pair(engine,seed)
        features.append(images);targets.append(labels)
    return (np.concatenate(features).astype(np.float16),
            np.concatenate(targets).astype(np.int64))

def token_unknown_fraction(sentences):
    toks=[token for s in sentences for token in ex18.tokenize(s)]
    return round(sum(t not in ex18.W2I for t in toks)/max(1,len(toks)),4)

@torch.no_grad()
def evaluation(model,mem,labels,prompts,mode="normal",omit_constant=False):
    """Exact answer-label accuracy; same episodes/questions for 018 and 019."""
    model.eval()
    count=0; correct=0;by_task={}
    for task in range(TASKS):
        if omit_constant and task==11:continue
        truth=labels[:,task]
        q=ex18.batch_questions([prompts[task]])
        hits=0
        for first in range(0,len(mem),96):
            x=torch.from_numpy(mem[first:first+96].astype(np.float32))
            qs=q.expand(len(x),-1)
            logits,_=model.core(x,qs,mode=mode)
            hits+=int((logits.argmax(-1).numpy()==truth[first:first+len(x)]).sum())
        count+=len(mem);correct+=hits
        by_task[str(task)]={"accuracy":round(hits/len(mem),4),"n":int(len(mem))}
    return {"accuracy":round(correct/count,4),"hits":correct,"n":count,
            "by_task":by_task,"question_oov_rate":token_unknown_fraction(prompts)}

@torch.no_grad()
def order_pair_test(model,mem,labels,prompts):
    """Require different answers on order-reversed inputs when truth differs."""
    model.eval()
    changed=0;both=0;flip_pred=0;first_correct=0;second_correct=0
    n=len(mem)//2
    for task in range(TASKS):
        if task==11:continue
        for j in range(0,n,96):
            idx=np.arange(j,min(j+96,n))
            truth1=labels[2*idx,task];truth2=labels[2*idx+1,task]
            relevant=truth1!=truth2
            if not relevant.any():continue
            m1=torch.from_numpy(mem[2*idx].astype(np.float32))
            m2=torch.from_numpy(mem[2*idx+1].astype(np.float32))
            q=ex18.batch_questions([prompts[task]]*len(idx))
            p1=model.core(m1,q)[0].argmax(-1).numpy()
            p2=model.core(m2,q)[0].argmax(-1).numpy()
            changed+=int(relevant.sum())
            both+=int(((p1==truth1)&(p2==truth2)&relevant).sum())
            flip_pred+=int(((p1!=p2)&relevant).sum())
            first_correct+=int(((p1==truth1)&relevant).sum())
            second_correct+=int(((p2==truth2)&relevant).sum())
    return {"accuracy_both_correct_when_truth_changes":round(both/max(1,changed),4),
            "prediction_changed_when_truth_changes":round(flip_pred/max(1,changed),4),
            "first_correct":round(first_correct/max(1,changed),4),
            "second_correct":round(second_correct/max(1,changed),4),
            "changed_pairs":changed}

@torch.no_grad()
def generation_samples(model,mem,labels,prompts,count=12):
    model.eval();out=[]
    for i in range(min(count,TASKS)):
        inp=ex18.batch_questions([prompts[i]])
        code=torch.from_numpy(mem[2*i:2*i+1].astype(np.float32))
        y,words=model.speak(code,inp)
        target=int(labels[2*i,i])
        sentence=ex18.detokenize(words[0].numpy())
        out.append({"question":prompts[i],"target":ex18.LABELS[target],
                    "classified":ex18.LABELS[int(y[0])],
                    "generated":sentence,
                    "reference":ex18.RESPONSES[target]})
    return out
