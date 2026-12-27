# the same cut-outs as refine.py (own parts) and pfeat.py (older parts), seen through DINOv2: dinofeat.py NUMBERS.npz OUT.npz [LIMIT]
import sys,csv,cv2,numpy as np,glob,os,torch
from ada.dino import Dino,short
from ada.pointer import cut
from tools.score_name_test import KINDS
net=Dino(np.load(sys.argv[1]));lim=int(sys.argv[3]) if len(sys.argv)>3 else 10**9;W='/workspace/work/'
T=[];O={'t':[],'w':[]};B={'t':[],'w':[]};meta=[]
def flush():
    for k in B:
        if B[k]:
            x=torch.from_numpy(np.stack(B[k])[...,::-1].copy()).permute(0,3,1,2).float()/255
            with torch.no_grad():O[k].append(short(*net(x)).half().numpy())
            B[k].clear()
def add(im,b,mg,kw,m):
    B['t'].append(cut(im,b,mg,**kw));B['w'].append(cut(im,b,mg+.7,**kw));meta.append(m)
    if len(B['t'])==32:flush()
rng=np.random.default_rng(0);R=W+'t3all/all'
for p in sorted(glob.glob(R+'/images/*')):
    if len(meta)>=lim:break
    st=os.path.splitext(os.path.basename(p))[0];lab=R+'/labels/'+st+'.txt'
    if not os.path.exists(lab):continue
    im=cv2.imread(p);h,w=im.shape[:2]
    for f in map(str.split,open(lab)):
        c,cx,cy,bw,bh=int(f[0]),*map(float,f[1:5])
        if c==16 or bw*w<6 or bh*h<6:continue
        b=[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]
        for v in range(4):
            bb,kw,mg=b,{},.15
            if v:
                s=max(b[2]-b[0],b[3]-b[1])*.08;dx,dy=rng.uniform(-s,s,2);bb=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy];kw=dict(angle=rng.uniform(-180,180),flip=bool(rng.integers(2)),gain=rng.uniform(.7,1.3));mg=rng.uniform(.05,.4)
            add(im,bb,mg,kw,(c,st,v,'own'))
flush();rng=np.random.default_rng(0);P='/workspace/up/parts/'
for r in csv.DictReader(open(P+'list.csv')):
    if r['source']=='ai_breadboard':continue
    if len(meta)>=2*lim:break
    im=cv2.imread(P+r['file']);n=im.shape[0];pw,ph=float(r['part_w']),float(r['part_h'])
    for v in(0,1):
        dx=dy=0;kw={};mg=.15;im2=im
        if v:
            q=max(pw,ph)*.08;dx,dy=rng.uniform(-q,q,2);kw=dict(angle=rng.uniform(-180,180),flip=bool(rng.integers(2)),gain=rng.uniform(.6,1.3));mg=rng.uniform(.05,.4)
            if rng.random()<.5:f=rng.uniform(.15,.5);im2=cv2.resize(cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),(n,n),interpolation=1)
        add(im2,[n/2-pw/2+dx,n/2-ph/2+dy,n/2+pw/2+dx,n/2+ph/2+dy],mg,kw,(KINDS.index(r['kind']),r['picture'],v,'older'))
flush();m=list(zip(*meta));np.savez(sys.argv[2],t=np.concatenate(O['t']),w=np.concatenate(O['w']),y=np.array(m[0]),p=np.array(m[1]),v=np.array(m[2]),src=np.array(m[3]));print('saved',len(meta))
