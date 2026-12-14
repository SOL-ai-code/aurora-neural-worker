"""Aurora 025: compact pixel -> 16x96 neural imagery -> question retrieval -> words.

No pretrained LLM, model weights or symbolic scene graph are used in inference.
The 16x96 shape matches Aurora's existing memory storage dimensions but has
an independently learned feature basis; it cannot be injected into the 017
checkpoint without a validated learned compatibility adapter.
"""
import re, math
import torch
from torch import nn
from torch.nn import functional as F

PAT=re.compile(r"[a-z]+|[0-9]+|[?.!,]",re.I)
MAX_Q=24
MAX_A=34
SPECIAL=['<pad>','<bos>','<eos>','<unk>']

def words(text):return PAT.findall(str(text).lower())
def vocab_for(lessons):
    seq=[]
    for lesson in lessons:
        seq.extend(words(' '.join(lesson['teach'])))
        for qa in lesson['questions']:
            seq.extend(words(qa['question']))
            seq.extend(words(qa['answer']))
    seq+=words('Describe this scene. I do not know. What color does the object have?')
    vocab=SPECIAL+sorted(set(seq)-set(SPECIAL))
    return vocab

def encode(sentences,vocabulary,width=MAX_Q,add_bos=False):
    lookup={w:i for i,w in enumerate(vocabulary)}
    seq=[]
    for sentence in sentences:
        tokens=([SPECIAL[1]] if add_bos else [])+words(sentence)+([SPECIAL[2]] if add_bos else [])
        tokens=tokens[:width]
        ids=[lookup.get(x,3) for x in tokens]
        seq.append(ids+[0]*(width-len(ids)))
    return torch.tensor(seq,dtype=torch.long)

def decode(token_ids,vocabulary):
    output=[]
    for t in token_ids:
        v=vocabulary[int(t)]
        if v in ('<pad>','<eos>'):break
        if v not in ('<bos>','<unk>'):output.append(v)
    return ' '.join(output).replace(' .','.').replace(' ,',',').replace(' ?','?')

class AuroraImageLanguage025(nn.Module):
    def __init__(self,vocab,answers):
        super().__init__()
        self.vocab=vocab;self.answers=answers
        self.pixels=nn.Sequential(
            nn.Conv2d(3,16,5,stride=2,padding=2),nn.GELU(),
            nn.Conv2d(16,24,3,stride=2,padding=1),nn.GELU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.GELU(),
            nn.Conv2d(32,48,3,stride=2,padding=1),nn.GELU(),
            nn.AdaptiveAvgPool2d((4,4)))
        self.compressor=nn.Sequential(nn.Linear(48,96),nn.LayerNorm(96),nn.Tanh())
        self.word=nn.Embedding(len(vocab),32,padding_idx=0)
        self.ask=nn.GRU(32,48,batch_first=True)
        self.qkey=nn.Linear(48,96)
        self.think=nn.Sequential(nn.Linear(96*2+48,96),nn.GELU(),nn.LayerNorm(96))
        self.classifier=nn.Linear(96,len(answers))
        self.speaker=nn.GRUCell(96+32,96)
        self.voice=nn.Linear(96,len(vocab))
    def image_memory(self,raw):
        if raw.ndim!=4 or raw.shape[1]!=3:raise ValueError('Expected Bx3xHxW image pixels')
        p=self.pixels(raw.float()/255.0)
        tokens=p.permute(0,2,3,1).reshape(-1,16,48)
        return self.compressor(tokens)  # 16 x 96 compressed mental imagery
    def think_from_memory(self,memory,question):
        lengths=question.ne(0).sum(-1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(self.word(question),lengths,batch_first=True,enforce_sorted=False)
        _,h=self.ask(packed)
        q=h[-1]
        logits=(memory*self.qkey(q)[:,None,:]).sum(-1)/math.sqrt(96)
        a=F.softmax(logits,dim=1)
        retrieved=(a.unsqueeze(-1)*memory).sum(1)
        mean=memory.mean(1)
        thought=self.think(torch.cat((retrieved,mean,q),dim=-1))
        return thought,a
    def forward(self,images,questions,answer_tokens=None,mode='normal'):
        mental=self.image_memory(images)
        if mode=='blank':mental=torch.zeros_like(mental)
        elif mode=='shuffle':mental=mental.roll(1,0)
        thought,attention=self.think_from_memory(mental,questions)
        classes=self.classifier(thought)
        if answer_tokens is None:return classes,mental,attention
        state=thought
        output=[]
        for j in range(answer_tokens.shape[1]-1):
            state=self.speaker(torch.cat((self.word(answer_tokens[:,j]),thought),dim=-1),state)
            output.append(self.voice(state))
        return classes,torch.stack(output,dim=1),attention
    @torch.inference_mode()
    def speak(self,images,questions,max_words=MAX_A-1):
        self.eval()
        thought,_=self.think_from_memory(self.image_memory(images),questions)
        current=torch.full((len(images),),1,dtype=torch.long,device=images.device)
        state=thought
        words=[];done=torch.zeros_like(current,dtype=torch.bool)
        for _ in range(max_words):
            state=self.speaker(torch.cat((self.word(current),thought),dim=-1),state)
            current=self.voice(state).argmax(-1)
            words.append(current)
            done|=current.eq(2)
            if bool(done.all()):break
        return torch.stack(words,dim=1)

def parameter_count(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)