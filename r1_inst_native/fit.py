import random,time,json
import numpy as np
from samples import synth,background,tensor
from model import Curves,objective,full_dice,torch,ROOT
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
net = Curves().cuda()
image,mask = synth(background(),22)
x = tensor(image)
target = torch.from_numpy(mask).cuda()
opt = torch.optim.AdamW([dict(params=net.stages.parameters(),lr=.00015),dict(params=[p for k,p in net.named_parameters() if not k.startswith('stages.')],lr=.001)])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,200,eta_min=.00002)
start = time.monotonic()
for step in range(1,201):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        outputs = net(x)
    loss = objective(outputs,target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    opt.step()
    sched.step()
    if step%20==0 or step==1:
        dice = full_dice(outputs[-1][1],target)
        report = dict(step=step,dice=dice,loss=loss.item(),seconds=time.monotonic()-start,reserved=torch.cuda.max_memory_reserved())
        print(report)
        assert report['reserved']<=6800000000
assert dice>.85
(ROOT/'fit_pass.json').write_text(json.dumps(report))
