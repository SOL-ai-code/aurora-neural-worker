"""Experiment 023 native Aurora language-breadth experiment.

Warm-starts the *trained* Experiment 022 recurrent dialogue model and expands
its vocabulary beyond the original 172 words. New synthetic short passages and
word problems teach multi-sentence comprehension and early secondary-school
math. Separate train/validation/test question phrasings test transfer.
No pretrained third-party LLM is used by this particular student model.
"""
from __future__ import annotations
import random
import re
import torch
from torch import nn
import dialogue_022 as old

SRCMAX=115
TGTMAX=26
NUMBER_WORDS=[str(i) for i in range(0,151)]
ADDITIONAL="""which results support claim study planted buffer evidence
stream rainfall watershed nitrate samples volunteers monday tuesday collected
more fewer total highest lowest reading creek river polluted cleaner scientists
recorded average mean rate per hour minutes liters dollar dollars discount percent
club bought cost price notebooks kits water community test testing observed
because soil erosion roots vegetation prevent runoff ground hillside cloudy
after before compared changed changes change decrease increase slowly fast
evaporates condenses vapor cool lid droplets heat heated energy algae fish aquatic
insects plants animals forest pavement garden pollution storm nutrients
science mathematics biology explain reason based passage solve percent solve
three four six eight twelve twenty forty value its their there how many
could i know cousin name i have never told you my name unknown information
facts facts evidence compare hypothesis observation inference
"""
TOK=re.compile(r"[a-z]+|[0-9]+|[?.!,%$]",re.I)

def tokenize(text):
    return TOK.findall(str(text).lower())

TEACH={
 "addition":{
 "train":["how many samples did the volunteers collect in all ?",
          "what is the total number of samples ?",
          "how many samples altogether ?"],
 "blind":["what is the combined number of collected samples ?"],
 "story":"on monday volunteers collected {a} samples . on tuesday they collected {b} more samples .",
 "answer":"they collected {answer} samples ."
 },
 "multiplication":{
 "train":["how many dollars did the club spend ?",
          "what was the total cost of the kits ?",
          "how much did all the kits cost ?"],
 "blind":["calculate the money spent on all the kits ?"],
 "story":"the club bought {a} water testing kits . each kit cost {b} dollars .",
 "answer":"the total cost was {answer} dollars ."
 },
 "discount":{
 "train":["what price did the club pay after the discount ?",
          "what was the final price ?",
          "how many dollars did they pay ?"],
 "blind":["find the cost after applying the discount ?"],
 "story":"the kit cost {a} dollars . a discount reduced the price by {b} percent .",
 "answer":"the final price was {answer} dollars ."
 },
 "rate":{
 "train":["how many samples will they collect in ten minutes ?",
          "at the same rate how many samples in ten minutes ?",
          "how many samples would that be in ten minutes ?"],
 "blind":["project the number of collected samples over ten minutes ?"],
 "story":"the club collected {a} samples in {b} minutes at a steady rate .",
 "answer":"they will collect {answer} samples ."
 },
 "comparison":{
 "train":["which creek had the higher nitrate reading ?",
          "which site recorded more nitrate ?",
          "where was the greater nitrate measurement ?"],
 "blind":["identify the location whose nitrate value was greatest ?"],
 "story":"creek a had {a} nitrate units . creek b had {b} nitrate units .",
 "answer":"creek {answer} had more nitrate ."
 },
 "science":{
 "train":["why did the stream become cloudy ?",
          "what caused the water to become cloudy ?",
          "explain the cause of the cloudy stream ?"],
 "blind":["which change led to sediment in the stream ?"],
 "story":"the hillside lost its trees . heavy rain washed loose soil into the stream . the water became cloudy .",
 "answer":"soil washed into the stream ."
 },
 "reading":{
 "train":["why did the stream become cleaner ?",
          "what helped reduce the runoff ?",
          "what change improved the stream water ?"],
 "blind":["which action probably lowered the amount of polluted runoff ?"],
 "story":"volunteers planted trees beside the stream . the roots held soil in place . after storms less soil entered the water .",
 "answer":"planting trees helped reduce soil runoff ."
 },
 "uncertainty":{
 "train":["what is the name of my cousin ?","do you know my cousin name ?",
          "can you tell me a name i never said ?"],
 "blind":["who is my cousin if i never told you ?"],
 "story":"i never told you my cousin name .",
 "answer":"i do not know ."
 },
}
GRADE_TASKS=list(TEACH)
EXTRA_VOC=sorted(set(TOK.findall(ADDITIONAL)) |
    {w for d in TEACH.values() for s in d["train"]+d["blind"]+[d["story"],d["answer"]]
     for w in tokenize(s)}|set(NUMBER_WORDS))
VOC=list(old.VOC)+[w for w in EXTRA_VOC if w not in old.W2I]
W2I={w:i for i,w in enumerate(VOC)}
assert VOC[:len(old.VOC)]==old.VOC and len(VOC)>len(old.VOC)+100

def source(context,question):
    sequence=["<bos>"]
    for turn in list(context)[-6:]:
        sequence.append("<aurora>" if turn.get("role")=="aurora" else "<user>")
        sequence.extend(tokenize(turn.get("body",""))[:90])
    sequence+=["<ask>"]+tokenize(question)[:35]+["<eos>"]
    if len(sequence)>SRCMAX:sequence=[sequence[0]]+sequence[-(SRCMAX-1):]
    return sequence

def _pad(tokens,maximum):
    seq=[W2I.get(w,old.UNK) for w in tokens[:maximum]]
    return seq+[old.PAD]*(maximum-len(seq))

def batch(examples):
    x=torch.tensor([_pad(source(ex["context"],ex["question"]),SRCMAX) for ex in examples])
    y=torch.tensor([_pad(["<bos>"]+tokenize(ex["answer"])+["<eos>"],TGTMAX) for ex in examples])
    return x,y

def decode(tokens):
    words=[]
    for v in tokens:
        w=VOC[int(v)]
        if w in ("<eos>","<pad>"):break
        if w not in old.SPECIAL:words.append(w)
    return " ".join(words).replace(" .",".").replace(" ,",",").replace(" ?","?")

def lesson(seed,kind="train",task=None):
    rng=random.Random(seed)
    category=task or rng.choice(GRADE_TASKS)
    rule=TEACH[category]
    a=rng.randint(2,18);b=rng.randint(2,14)
    if category=="addition":value=a+b
    elif category=="multiplication":a=rng.randint(2,8);b=rng.randint(3,10);value=a*b
    elif category=="discount":
        a=rng.choice([20,40,60,80,100])
        b=rng.choice([10,20,25,50])
        value=int(a*(100-b)/100)
    elif category=="rate":
        b=rng.choice([2,5]);rate=rng.randint(1,6);a=b*rate;value=rate*10
    elif category=="comparison":
        a=rng.randint(2,16);b=rng.randint(2,16)
        if a==b:b=b+1
        value="a" if a>b else "b"
    elif category in ("science","reading","uncertainty"):value=None
    else:raise KeyError(category)
    wording=rng.choice(rule["blind"] if kind=="blind" else rule["train"])
    paragraph=rule["story"].format(a=a,b=b)
    answer=rule["answer"].format(answer=value)
    return {"context":[{"role":"user","body":paragraph}],
            "question":wording,"answer":answer,
            "task":category,"truth":value}

def make_examples(seed,n,split="train",include_replay=False):
    rng=random.Random(seed)
    result=[]
    for i in range(n):
        if include_replay and rng.random()<.30:
            original=old.generate_example(rng,"train" if split=="train" else "blind")
            original["task"]="replay_"+original["task"]
            result.append(original)
        else:
            result.append(lesson(rng.randrange(10**10),kind=split,
                                 task=GRADE_TASKS[i%len(GRADE_TASKS)]))
    rng.shuffle(result)
    return result

class Dialogue023(old.Dialogue022):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(len(VOC),96,padding_idx=0)
        self.out[-1]=nn.Linear(256,len(VOC))

    def warm_start(self,old_state):
        own=self.state_dict()
        for key,value in old_state.items():
            if key in own and tuple(own[key].shape)==tuple(value.shape):
                own[key]=value.clone()
        for key in ("embedding.weight","out.2.weight","out.2.bias"):
            if key not in own or key not in old_state:raise RuntimeError("Missing 022 weights")
            target=own[key]
            source=old_state[key]
            target[:len(old.VOC)]=source
            own[key]=target
        self.load_state_dict(own,strict=True)

    @torch.no_grad()
    def generate(self,source,max_tokens=TGTMAX-1):
        self.eval()
        sequence,state,mask=self.encode(source)
        prev=torch.full((len(source),),old.BOS,device=source.device,dtype=torch.long)
        outputs=[];ended=torch.zeros(len(source),dtype=torch.bool,device=source.device)
        for _ in range(max_tokens):
            state,logits=self.advance(prev,state,sequence,mask)
            selected=logits.argmax(dim=-1)
            prev=torch.where(ended,torch.full_like(selected,old.EOS),selected)
            outputs.append(prev)
            ended|=prev.eq(old.EOS)
            if bool(ended.all()):break
        return torch.stack(outputs,dim=1)
