"""Candidate-aware ranking over a complete impression, with no news or user ID parameters."""
import torch
from torch import nn
import torch.nn.functional as F
from .history_kernel import HistoryKernel


def list_loss(score, y, mask):
    # Sample weight = one per impression. Every positive competes with every negative.
    score = score.float()
    neg_logsum = torch.logsumexp(score.masked_fill(~(mask&~y), -1e9), -1,keepdim=True)
    return ((F.softplus(neg_logsum-score)*y).sum(1)/y.sum(1).clamp_min(1)).mean()


def pair_loss(score,y,mask):
    """Mean logistic loss for all clicked/unclicked pairs, then mean over rows."""
    score=score.float()
    pairs=(y&mask)[:,:,None] & (mask&~y)[:,None,:]
    difference=score[:,None,:]-score[:,:,None]
    loss=F.softplus(difference).masked_fill(~pairs,0)
    return (loss.sum((1,2))/pairs.sum((1,2)).clamp_min(1)).mean()


def pooled(x,mask):
    weight = mask.float().unsqueeze(1)
    return torch.bmm(weight/weight.sum(-1,keepdim=True).clamp_min(1),x)


def extend_neighbor_weights(state,attention=None):
    """Insert zero columns for new raw neighbor features and their slate residuals."""
    w=state['context.0.weight']
    # Original feature layout is [past statistics, 18 other fields, residuals].
    d=(w.shape[1]-18)//2
    if d<40 or 2*d+18!=w.shape[1]:
        raise ValueError('Expected a ranker with prior audience statistics')
    zeros=w.new_zeros(len(w),16)
    matrix=torch.cat([w[:,:d],zeros,w[:,d:],zeros],dim=1)
    expanded={**state,'context.0.weight':matrix}
    key='slate_attention.local.0.weight'
    if key in state:
        if attention is None:
            raise ValueError('Cannot remove an existing attention layer')
        # The local map consumes the same context, then two 32-wide embeddings.
        local=state[key]
        pad=local.new_zeros(len(local),16)
        n=w.shape[1]
        expanded[key]=torch.cat([local[:,:d],pad,local[:,d:n],pad,local[:,n:]],1)
    elif attention is not None:
        # Enable the new branch gradually while leaving the source function intact.
        expanded.update({'slate_attention.'+k:v for k,v in attention.state_dict().items()})
        first=state['head.0.weight']
        expanded['head.0.weight']=F.pad(first,(0,32))
    return expanded


class SlateInteraction(nn.Module):
    """Let each article compare its context and relevance with competing items."""
    def __init__(self,dim):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(dim+64,96),nn.LayerNorm(96),nn.SiLU())
        self.qkv=nn.Linear(96,192)
        self.combine=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,32))

    def forward(self,raw,item,cross,mask):
        # Weighted moments in FP32. Small denominators are regularized so that
        # nearly constant features do not overwhelm differences in cold slates.
        with torch.autocast(device_type=raw.device.type,enabled=False):
            weight=mask.float().unsqueeze(-1)/mask.sum(1)[:,None,None].clamp_min(1)
            delta=raw.float()-(raw.float()*weight).sum(1,keepdim=True)
            scale=(delta.square()*weight).sum(1,keepdim=True).add(.0025).rsqrt()
            relative=(delta*scale).clamp(-5,5)
        x=self.local(torch.cat([relative,item,cross],-1))
        b,w=mask.shape
        q,k,v=self.qkv(x).view(b,w,3,4,16).permute(2,0,3,1,4).unbind()
        v=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:])
        return self.combine(torch.cat([x,v.transpose(1,2).reshape(b,w,64)],-1))


class ContextRanker(nn.Module):
    def __init__(self, features, meta, dim=128, dropout=.2, history=64, audience=False, depth=False,
                 coexposure=False, affinity=False, neighbors=False, containment=False, readership=False, overlap=False, visibility=False, slate_attention=False, history_kernel=False, revisit=False, omission=False):
        super().__init__()
        self.history = history
        self.audience = audience
        if (depth or coexposure or affinity or neighbors or containment or readership or overlap or visibility or revisit or omission) and not audience:
            raise ValueError("Fine-grained exposure statistics require --audience")
        self.register_buffer('features',features,persistent=False)
        self.register_buffer('meta',meta,persistent=False)
        self.category = nn.Embedding(int(meta[:,0].max())+1,16,padding_idx=0)
        self.subcategory = nn.Embedding(int(meta[:,1].max())+1,32,padding_idx=0)
        self.encoder = nn.Sequential(nn.Dropout(dropout),nn.Linear(features.shape[1]+48,dim),
                                     nn.LayerNorm(dim),nn.SiLU(),nn.Dropout(dropout))
        self.query = nn.Linear(dim,dim)
        self.key = nn.Linear(dim,dim)
        self.value = nn.Linear(dim,dim)
        self.interest = nn.Linear(dim,dim)
        self.pool = nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,1))
        self.position = nn.Parameter(torch.zeros(history,4))
        self.match_bias = nn.Parameter(torch.tensor([1.,0.,0.,0.]))
        self.item = nn.Sequential(nn.Linear(dim,32),nn.SiLU())
        # Candidates, candidate-specific and global interests, impression context.
        self.cross = nn.Sequential(nn.Linear(3*dim,96),nn.SiLU(),nn.Dropout(dropout),nn.Linear(96,32))
        context_dim = 34 + 64*(int(audience)+int(depth)) + 32*sum([coexposure,affinity,neighbors,containment,readership,overlap,visibility,revisit,omission])
        self.context = nn.Sequential(nn.Linear(context_dim,96 if audience else 64),
                                     nn.SiLU(),nn.Linear(96 if audience else 64,32))
        self.slate_attention = SlateInteraction(context_dim) if slate_attention else None
        self.head = nn.Sequential(nn.Linear(160 if slate_attention else 128,128),nn.SiLU(),nn.Dropout(dropout),
                                  nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))

        self.kernel=HistoryKernel(features.shape[1],history) if history_kernel else None

    def forward(self,h,c,mask,exposure,ctx,return_interest=False):
        h = h[:,-self.history:]
        b,w=c.shape
        length = h.shape[1]
        hm = h!=0
        ids = torch.cat([h,c],1)
        meta = self.meta[ids]
        features = self.features[ids]
        x = self.encoder(torch.cat([features,self.category(meta[:,:,0]),
                                    self.subcategory(meta[:,:,1])],-1))
        prev, candidate = x.split([length,w],1)
        def heads(t):
            return t.reshape(b,-1,4,t.shape[-1]//4).transpose(1,2)
        q,k,v = heads(self.query(candidate)),heads(self.key(prev)),heads(self.value(prev))
        dot = (q@k.transpose(-1,-2))*(q.shape[-1]**-.5)
        sim = torch.bmm(features[:,length:,:384],features[:,:length,:384].transpose(1,2))/384
        align = dot + self.position[-length:].T[None,:,None,:].to(dot.dtype)
        align = align + self.match_bias.to(dot.dtype)[None,:,None,None]*(sim[:,None]*5)
        align = align.masked_fill(~hm[:,None,None,:],-1e4)
        weights = align.softmax(-1)*hm[:,None,None,:]
        targeted = (weights@v).transpose(1,2).reshape(b,w,-1)
        weight = self.pool(prev).float().squeeze(-1).masked_fill(~hm,-1e4).softmax(-1)*hm
        user = torch.bmm(weight[:,None,:],self.interest(prev))
        slate = pooled(candidate,mask)
        interaction = self.cross(torch.cat([candidate*targeted,candidate*user,candidate*slate],-1))
        # Match statistics retain strong individual clicks that would vanish in a mean.
        stats=[]
        for relevance in (sim, meta[:,length:,None,0]==meta[:,None,:length,0],
                          meta[:,length:,None,1]==meta[:,None,:length,1]):
            rel = relevance.float()*hm[:,None,:]
            stats.extend([rel.amax(-1),rel.sum(-1)/hm.sum(1,keepdim=True).clamp_min(1),
                          rel[:,:,-5:].sum(-1)/hm[:,-5:].sum(1,keepdim=True).clamp_min(1)])
        extra = meta[:,length:,2:].float().log1p()/4
        hour = ctx[:,2].float().remainder(86400)*(6.283185307/86400)
        user_ctx = torch.stack([ctx[:,3].float().log1p()/4,mask.sum(1).float().log()/4,
                                hour.sin(),hour.cos()],-1)[:,None,:].expand(-1,w,-1)
        cat = meta[:,length:,0]
        # Categorical share is computed within the current slate only.
        cat_share = ((cat[:,:,None]==cat[:,None,:])&mask[:,None,:]).sum(-1)/mask.sum(1,keepdim=True)
        sem_share = torch.bmm(features[:,length:,:384],pooled(features[:,length:,:384],mask).transpose(1,2)).squeeze(-1)/384
        raw = torch.cat([exposure,extra,user_ctx,torch.stack(stats+[cat_share,sem_share],-1)],-1)
        if self.audience:
            # Within-slate residuals distinguish unusual exposure patterns from traffic changes.
            residual = exposure - pooled(exposure,mask).float()
            raw = torch.cat([raw,residual],-1)
        context = self.context(raw)
        mean_context = pooled(context,mask).expand(-1,w,-1)
        item = self.item(candidate)
        inputs = [item,interaction,context,mean_context]
        if self.slate_attention is not None:
            inputs.append(self.slate_attention(raw,item,interaction,mask))
        combined = torch.cat(inputs,-1)
        # Keep final scores in FP32 to reduce ties between very similar candidates.
        with torch.autocast(device_type=c.device.type, enabled=False):
            logits=self.head(combined.float()).squeeze(-1)
        if self.kernel is not None:
            cat=meta[:,length:,None,0]==meta[:,None,:length,0]
            subcat=meta[:,length:,None,1]==meta[:,None,:length,1]
            interest=self.kernel(features,hm,cat,subcat)
            logits=logits+interest
            if return_interest:
                return logits,interest
        return logits
