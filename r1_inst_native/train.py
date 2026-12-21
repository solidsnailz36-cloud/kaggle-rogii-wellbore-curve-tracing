import os, copy, math, time, random, json
from oracle import train, valid, ROOT, DATA, metric, records, raster, P, sha, cv2, np
from model import Curves, objective, torch
from samples import tensor, synth


def windows():
    cache = {}
    for w,cell,z,b in records(train):
        assert w in train and w not in valid
        cache[w] = (cell,b)
    assert set(cache)==train
    while True:
        wells = sorted(train)
        random.shuffle(wells)
        for w in wells:
            cell,b = cache[w]
            image = cv2.imread(str(DATA/f'train_images_b{b:02d}/{w}.tif'))
            height,width = image.shape[:2]
            width32 = (width+31)//32*32
            masks = [raster(parts,4) for parts in metric._parse_curves(cell,ValueError,w)]
            candidates = []
            for y in range(0,height-767,384):
                n = sum(a.searchsorted((y//4+192)*P)>a.searchsorted(y//4*P) for a in masks)
                if n:
                    candidates.extend([y]*(3 if n>=12 else 1))
            if not candidates:
                continue
            for y in random.choices(candidates,k=32):
                tile = np.full((768,width32,3),255,np.uint8)
                tile[:,:width] = image[y:y+768,:,::-1]
                labels = []
                for a in masks:
                    start,end = a.searchsorted([y//4*P,(y//4+192)*P])
                    cells = a[start:end]
                    x = cells%P-P//2
                    keep = (x>=0)&(x<width32//4)
                    if keep.any():
                        mask = np.zeros((192,width32//4),np.uint8)
                        mask[cells[keep]//P-y//4,x[keep]] = 1
                        labels.append(mask)
                if not labels:
                    continue
                yield tile,np.stack(labels)
                offset = random.randrange(0,max(1,width32-512+1),4)
                erase = cv2.resize(np.maximum.reduce(labels),(width32,768),interpolation=cv2.INTER_NEAREST)
                erase = cv2.dilate(erase[:,offset:offset+512],np.ones((9,9),np.uint8))
                bg = cv2.inpaint(tile[:,offset:offset+512],erase,3,cv2.INPAINT_TELEA)
                count = random.randint(16,32) if random.random()<.6 else random.randint(10,36)
                yield synth(bg,count)
            del image


def main():
    check = json.loads((ROOT/'fit_pass.json').read_text())
    assert check['dice']>.85 and check['reserved']<=6800000000
    assert sha=='6429c8055cd8e07339a195df375f0918103ba844bf2cc10097d2beba33ac91c2'
    random.seed(73)
    np.random.seed(73)
    torch.manual_seed(73)
    net = Curves().cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    params = [dict(params=net.stages.parameters(),lr=.00004),dict(params=[p for k,p in net.named_parameters() if not k.startswith('stages.')],lr=.00025)]
    opt = torch.optim.AdamW(params)
    checkpoint = ROOT/'resume.pt'
    completed, used = 0, 0
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert state['split']==sha
        net.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        completed, used = state['step'],state['elapsed']
        random.seed(73+completed)
        np.random.seed(73+completed)
        torch.manual_seed(73+completed)
        del state
    print('ready',os.getpid(),time.ctime())
    stream = windows()
    first = next(stream)
    start = time.monotonic()-used
    next_eval = 1680*(1+int(used//1680))
    history = []
    for step in range(completed+1,200001):
        image,masks = first if step==completed+1 else next(stream)
        elapsed = time.monotonic()-start
        for group,lr in zip(opt.param_groups,(4e-5,2.5e-4)):
            group['lr'] = lr*min(1,step/300)*(.05+.475*(1+math.cos(math.pi*min(1,elapsed/10800))))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out = net(tensor(image))
        loss = objective(out,torch.from_numpy(masks).cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.002,1/step))
            for dst,src in zip(ema.buffers(),net.buffers()):
                dst.copy_(src)
        history.append(loss.item())
        del out,loss
        if step%50==0 or step==1:
            print('step',step,'loss',np.mean(history),'seconds',round(time.monotonic()-start,2),'reserved',torch.cuda.max_memory_reserved(),time.ctime())
            history.clear()
        final = elapsed>=10800 or step==200000
        if step==200 or step%2000==0:
            tmp = checkpoint.with_suffix('.tmp')
            torch.save(dict(net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                            step=step,elapsed=elapsed,split=sha),tmp)
            tmp.replace(checkpoint)
            print('saved',step,flush=True)
        if elapsed>=next_eval or final:
            name = 'final' if final else f'quick{step}'
            torch.save(dict(ema=ema.state_dict(),step=step,split=sha),ROOT/(name+'.tmp'))
            (ROOT/(name+'.tmp')).replace(ROOT/(name+'.pt'))
            from evaluate import evaluate
            evaluate(ema,name,final)
            next_eval += 1680
            if final:
                break

if __name__=='__main__':
    main()
