"""Match the distribution of interactions with each reader's clicked articles."""
import torch
from torch import nn
import torch.nn.functional as F


class HistoryKernel(nn.Module):
    def __init__(self,dim,history):
        super().__init__()
        self.project=nn.Sequential(nn.Dropout(.12),nn.Linear(dim,128,bias=False))
        self.decay=nn.Parameter(torch.zeros(history))
        self.mlp=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,16),nn.SiLU())
        self.output=nn.Linear(16,1,bias=False)

    def forward(self,features,history_mask,category,subcategory):
        length=history_mask.shape[1]
        embedded=F.normalize(self.project(features).float(),dim=-1)
        prior=embedded[:,:length]
        current=embedded[:,length:]
        mask=history_mask[:,None,:]
        count=mask.sum(-1).float().clamp_min(1)
        recency=self.decay[-length:].expand(len(features),-1).masked_fill(~history_mask,-1e4)
        recent=(recency.softmax(-1)*history_mask)[:,None,:]
        trained=torch.bmm(current,prior.transpose(1,2)).float()
        fixed=torch.bmm(features[:,length:,:384],features[:,:length,:384].transpose(1,2)).float()/384
        # Preserve distinct interests, including rare topics that only match once.
        fields=[]
        for sim in (trained,fixed):
            x=sim*mask
            valid=sim.masked_fill(~mask,-1e4)
            fields.extend([x.sum(-1)/count,(x*recent).sum(-1),x.square().sum(-1)/count,
                           x.amax(-1)])
            for temp in (3.,8.,16.):
                attn=(valid*temp).softmax(-1)*mask
                fields.extend([(attn*x).sum(-1),attn.amax(-1),
                               (attn*category).sum(-1), (attn*subcategory).sum(-1)])
        z=torch.stack(fields,-1)
        score=self.output(self.mlp(z)).squeeze(-1)
        return score.float()*history_mask.any(-1,keepdim=True)
