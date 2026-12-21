import random
import numpy as np
import cv2
import torch
from oracle import DATA,metric,records,train


def tensor(image):
    x = torch.from_numpy(image.copy()).cuda().permute(2,0,1).float()/255
    return ((x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None])[None]


def synth(bg,n):
    image = bg.copy()
    h,w = image.shape[:2]
    masks = np.zeros((n,h//4,w//4),np.uint8)
    y = np.arange(h)
    for i in range(n):
        x = (i+.5)*w/n + np.sin(y/random.uniform(35,90)+random.random()*6)*random.uniform(20,70)
        x += np.interp(y,np.arange(0,h,24),np.random.randn(h//24)*5)
        xy = np.stack([x.astype(np.int32)%w,y.astype(np.int32)],1)
        color = random.choice([(12,22,38),(0,75,178),(185,25,30),(32,125,70),(105,26,135),(48,48,48)])
        thick = random.choice([1,2,2,3])
        dash = random.random()<.2
        for part in np.split(xy,np.flatnonzero(abs(np.diff(xy[:,0]))>w//2)+1):
            cv2.polylines(masks[i],[part//4],False,1,1)
            lines = [part[k:k+14] for k in range(0,len(part),21)] if dash else [part]
            cv2.polylines(image,lines,False,color,thick,cv2.LINE_AA)
    return image,masks


def background():
    w = '00397565'
    assert w in train
    _,cell,_,batch = next(records({w}))
    im = cv2.imread(str(DATA/f'train_images_b{batch:02d}/{w}.tif'))[384:1152,640:1152,::-1].copy()
    erase = np.zeros(im.shape[:2],np.uint8)
    for parts in metric._parse_curves(cell,ValueError,w):
        cv2.polylines(erase,[(part-[640,384]).astype(np.int32) for part in parts],False,255,9)
    return cv2.inpaint(im,erase,3,cv2.INPAINT_TELEA)
