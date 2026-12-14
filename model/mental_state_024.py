"""Aurora 024-E — mental scene-state changes learned from visual events.

An event visual memory has 48 action features + 48 observed state features.
024-B can evoke the action features from words. This tiny recurrent neural
model learns how a sequence of those actions changes Aurora's internal
VISUAL state, predicting the next 48 state features in the ORIGINAL 017
visual latent space. It does not query a symbolic simulator at inference.

No separate LLM, no scripted state update rules and no another Aurora.
"""
import torch
from torch import nn

class MentalStateTransition024(nn.Module):
    def __init__(self):
        super().__init__()
        self.beginning=nn.Parameter(torch.zeros(1,1,48))
        self.sequence=nn.GRU(48,48,batch_first=True)
        self.visual_state=nn.Sequential(nn.Linear(48,48),nn.Tanh())

    def forward(self,actions):
        if actions.ndim!=3 or actions.shape[-1]!=48:
            raise ValueError("Expected batch of 48-feature Aurora action images")
        hidden=self.beginning.permute(1,0,2).expand(1,len(actions),48).contiguous()
        sequence,_=self.sequence(actions,hidden)
        return self.visual_state(sequence)

def weight_count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
