"""Aurora Experiment 024 — SMALL language network over her ORIGINAL mental imagery.

No pretrained language model. The only pretrained component is Aurora's own
frozen 017 image encoder, preserving her 16 x 96 compressed image memories.

Architecture:
  neural image codes -> learned temporal index -> query-dependent mental recall
  question characters + words -> retrieval key
  retrieved mental image -> tiny word-by-word speech decoder.

Labels/response text are training targets ONLY. At inference the model sees
just the learned visual-memory vectors and text token codes. This is restricted
experimental synthetic-scene language, not human middle-school comprehension.
"""
from __future__ import annotations
import math
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import experiment_018 as e18
import experiment_020 as e20

QMAX=e18.QMAX
AMAX=e18.AMAX
WORD_VOC=e18.VOC
LABELS=e18.LABELS
CHARS="abcdefghijklmnopqrstuvwxyz0123456789?.!'- "
CH2ID={c:i+1 for i,c in enumerate(CHARS)}
CWIDTH=16


def encode_questions(phrases):
    """Word indices are not trusted for unknown words: char features disambiguate."""
    words=e18.batch_questions(phrases)
    chars=np.zeros((len(phrases),QMAX,CWIDTH),dtype=np.int64)
    for k,line in enumerate(phrases):
        tokens=(["<bos>"]+e18.tokenize(line)+["<eos>"])[:QMAX]
        for j,token in enumerate(tokens):
            for m,char in enumerate(token[:CWIDTH]):
                chars[k,j,m]=CH2ID.get(char,0)
    return words,torch.from_numpy(chars)


class MentalImageryLanguage024(nn.Module):
    """Compact trainable language from visual *thought*, not a second text-only LLM."""
    def __init__(self):
        super().__init__()
        width=48
        self.word=nn.Embedding(len(WORD_VOC),24,padding_idx=0)
        self.chars=nn.Embedding(len(CH2ID)+1,8,padding_idx=0)
        self.question=nn.GRU(32,32,bidirectional=True,batch_first=True)
        self.vision=nn.Sequential(nn.Linear(96,width),nn.Tanh())
        self.timeline=nn.GRU(width,width,batch_first=True)
        self.position=nn.Embedding(16,width)
        self.query=nn.Linear(64,width)
        self.keys=nn.Linear(width,width)
        self.thought=nn.Sequential(nn.Linear(width*2+64,64),nn.Tanh())
        self.classifier=nn.Linear(64,len(LABELS))
        self.decoder=nn.GRUCell(24+64,64)
        self.vocab_head=nn.Linear(64,len(WORD_VOC))

    def ask(self,words,chars):
        b,t,c=chars.shape
        char_emb=self.chars(chars).sum(dim=2)
        counts=chars.ne(0).sum(dim=2).clamp(min=1).unsqueeze(-1)
        char_emb=char_emb/counts
        combined=torch.cat((self.word(words),char_emb),dim=-1)
        lengths=words.ne(0).sum(-1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(
            combined,lengths,batch_first=True,enforce_sorted=False)
        _,h=self.question(packed)
        return torch.cat((h[-2],h[-1]),dim=-1)

    def remember(self,images,query,mode="normal"):
        """Select a time-stamped visual trace, not a question->answer text lookup."""
        if mode=="blank":
            images=torch.zeros_like(images)
        elif mode=="shuffle":
            # Explicit test-time image *episode* mismatch, not frame reversal.
            images=images.roll(1,0)
        elif mode=="reverse":
            images=images.flip(1)
        encoded=self.vision(images)
        history,_=self.timeline(encoded)
        pos=self.position(torch.arange(history.shape[1],device=history.device))[None]
        keys=torch.tanh(self.keys(history+pos))
        query_key=self.query(query)[:,None,:]
        scores=(keys*query_key).sum(-1)/math.sqrt(keys.shape[-1])
        att=F.softmax(scores,dim=1)
        recalled=(att.unsqueeze(-1)*history).sum(dim=1)
        last=history[:,-1]
        # Both recalled event and last mental state are needed to speak.
        thought=self.thought(torch.cat((recalled,last,query),dim=-1))
        return thought,att

    def infer(self,images,words,chars,mode="normal"):
        query=self.ask(words,chars)
        thought,attention=self.remember(images,query,mode)
        return self.classifier(thought),thought,attention

    def forward(self,images,words,chars,answer_tokens,mode="normal"):
        labels,thought,attention=self.infer(images,words,chars,mode)
        state=thought
        outputs=[]
        for t in range(answer_tokens.shape[1]-1):
            dec_input=torch.cat((self.word(answer_tokens[:,t]),thought),dim=-1)
            state=self.decoder(dec_input,state)
            outputs.append(self.vocab_head(state))
        return labels,torch.stack(outputs,dim=1),attention

    @torch.inference_mode()
    def speak(self,images,words,chars,mode="normal",max_words=18):
        self.eval()
        label,thought,att=self.infer(images,words,chars,mode)
        previous=torch.full((len(images),),e18.W2I["<bos>"],dtype=torch.long,device=images.device)
        state=thought
        sequence=[]
        done=torch.zeros(len(images),dtype=torch.bool,device=images.device)
        for _ in range(max_words):
            state=self.decoder(torch.cat((self.word(previous),thought),dim=-1),state)
            previous=self.vocab_head(state).argmax(-1)
            sequence.append(previous)
            done |= previous.eq(e18.W2I["<eos>"])
            if bool(done.all()):break
        return label.argmax(-1),torch.stack(sequence,dim=1),att

def trainable_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
