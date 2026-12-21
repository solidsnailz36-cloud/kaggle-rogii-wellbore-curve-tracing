from oracle import ROOT, linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34
from safetensors.torch import load_file


def position(x):
    y,u = torch.meshgrid(*(torch.linspace(-1,1,n,device=x.device) for n in x.shape[-2:]),indexing='ij')
    f = torch.linspace(1,64,32,device=x.device)[:,None,None]
    return torch.cat([fn(a*f) for a in (y,u) for fn in (torch.sin,torch.cos)]).to(x.dtype)


class Curves(nn.Module):
    def __init__(self):
        super().__init__()
        enc = resnet34()
        path = next((ROOT.parent/'hf_cache/hub/blobs/bc').glob('bcb692*'))
        missing,extra = enc.load_state_dict(load_file(str(path)),strict=False)
        assert set(missing)<= {'fc.weight','fc.bias'} and not extra,(missing,extra)
        self.stages = nn.ModuleList([nn.Sequential(*list(enc.children())[:5]),enc.layer2,enc.layer3,enc.layer4])
        self.proj = nn.ModuleList(nn.Sequential(nn.Conv2d(c,128,1),nn.GroupNorm(8,128)) for c in (64,128,256,512))
        self.pixel = nn.Sequential(nn.Conv2d(176,128,3,padding=1),nn.GroupNorm(8,128),nn.GELU(),nn.Conv2d(128,128,1))
        self.query = nn.Embedding(64,128)
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(128,4,384,dropout=0,batch_first=True,norm_first=True) for _ in range(4))
        self.norm = nn.LayerNorm(128)
        self.cls = nn.Linear(128,2)
        self.mask = nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,128))

    def forward(self,image):
        x = image
        features = []
        for stage,proj in zip(self.stages,self.proj):
            x = stage(x)
            features.append(proj(x))
        for i in (2,1,0):
            features[i] = features[i]+F.interpolate(features[i+1],scale_factor=2)
        pix = self.pixel(torch.cat([features[0]+position(features[0]),F.pixel_unshuffle(image,4)],1))
        queries = self.query.weight[None].expand(len(image),-1,-1)
        outputs = []
        for layer,index in zip(self.layers,(2,1,2,0)):
            feat = features[index]
            memory = (feat+position(feat)).flatten(2).transpose(1,2)
            blocked = None
            if outputs:
                blocked = F.adaptive_max_pool2d(outputs[-1][1].detach().float(),feat.shape[-2:]).flatten(2)<0
                blocked = (blocked & ~blocked.all(2,keepdim=True)).repeat_interleave(4,0)
            queries = layer(queries,memory,memory_mask=blocked)
            q = self.norm(queries)
            outputs.append((self.cls(q),torch.einsum('bqc,bchw->bqhw',self.mask(q),pix)))
        return outputs


def objective(outputs,target):
    truth = target.flatten(1).float()
    near = F.max_pool2d(target.amax(0)[None,None].float(),3,1,1).flatten().nonzero().flatten()
    samples = torch.cat([near[torch.randint(len(near),(3072,),device='cuda')],torch.randint(truth.size(1),(1024,),device='cuda')])
    labels = truth[:,samples]
    loss = 0
    for classes,masks in outputs:
        logits = masks[0].flatten(1).float()
        points = logits[:,samples]
        cls = classes[0].float()
        with torch.no_grad():
            prob = points.sigmoid()
            dice = (2*prob@labels.T+1)/(prob.sum(1,keepdim=True)+labels.sum(1)+1)
            bce = F.softplus(points).mean(1,keepdim=True)-points@labels.T/labels.size(1)
            cost = bce-5*dice-cls.softmax(1)[:,1:]*.3
            rows,cols = linear_sum_assignment(cost.cpu().numpy())
        category = torch.zeros(64,dtype=torch.long,device='cuda')
        category[rows] = 1
        matched = logits[rows]
        expected = truth[cols]
        p = matched.sigmoid()
        overlap = (2*(p*expected).sum(1)+1)/(p.sum(1)+expected.sum(1)+1)
        loss = loss+F.cross_entropy(cls,category,weight=cls.new_tensor([.1,1]))+5*(1-overlap.mean())+2*F.binary_cross_entropy_with_logits(points[rows],labels[cols])
    return loss/4


@torch.no_grad()
def full_dice(masks,target):
    hard = (masks[0].flatten(1)>0).float()
    truth = target.flatten(1).float()
    dice = (2*hard@truth.T)/(hard.sum(1,keepdim=True)+truth.sum(1)).clamp_min(1)
    rows,cols = linear_sum_assignment(-dice.cpu().numpy())
    return float(dice[rows,cols].sum()/len(truth))
