import cv2,numpy as np,torch
from ada.zoom import quarters
SIDE=560
def tiles(im):
    h,w=im.shape[:2]
    for c in [(0,0,w,h)]+quarters(w,h):
        t=im[c[1]:c[3],c[0]:c[2]];s=SIDE/max(t.shape[:2]);H,Wd=[max(14,round(v*s/14)*14) for v in t.shape[:2]]
        yield c,cv2.resize(t,(Wd,H),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
def look(net,t):
    """last layer and the 8th, as h,w,768"""
    x=torch.from_numpy(t[...,::-1].copy()).permute(2,0,1)[None].float()/255;keep=[]
    hk=net.blocks[7].register_forward_hook(lambda m,i,o:keep.append(o))
    with torch.no_grad():_,p=net(x)
    hk.remove();_,h,w,_=p.shape
    return torch.cat([p[0],torch.nn.functional.layer_norm(keep[0][0,1:],(384,)).reshape(h,w,384)],-1)
