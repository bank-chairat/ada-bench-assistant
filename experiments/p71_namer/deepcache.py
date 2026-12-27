# layer 6 outputs (half precision) of tight cuts: deepcache.py WEIGHTS OUT
import sys,csv,cv2,numpy as np,glob,os,torch
from tools.score_folder import load
from ada.pointer import cut
from tools.score_name_test import KINDS
net=load(sys.argv[1]).model.float().eval().model;W='/workspace/work/';rng=np.random.default_rng(0);C=[];O=[];M=[]
def flush():
    if not C:return
    y=torch.from_numpy(np.stack(C)[...,::-1].copy()).permute(0,3,1,2).float()/255
    with torch.no_grad():
        for i in range(7):y=net[i](y)
    O.append(y.half().numpy());C.clear()
def soft(im,f):
    h,w=im.shape[:2];return cv2.resize(cv2.resize(im,(max(8,int(w*f)),max(8,int(h*f))),interpolation=cv2.INTER_AREA),(w,h),interpolation=1)
def add(im,b,v,meta):
    kw={};mg=.15;bb=b
    if v:
        s=max(b[2]-b[0],b[3]-b[1]);dx,dy=rng.uniform(-.08*s,.08*s,2);bb=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy];kw=dict(angle=rng.uniform(-180,180),flip=bool(rng.integers(2)),gain=rng.uniform(.6,1.3));mg=rng.uniform(.05,.45)
    c=cut(im,bb,mg,**kw)
    if v and rng.random()<.5:c=soft(c,rng.uniform(.12,.5))
    C.append(c);M.append(meta+(v,))
    if len(C)==64:flush()
R=W+'t3all/all'
for p in sorted(glob.glob(R+'/images/*')):
    st=os.path.splitext(os.path.basename(p))[0];lab=R+'/labels/'+st+'.txt'
    if not os.path.exists(lab):continue
    im=cv2.imread(p);h,w=im.shape[:2]
    for f in map(str.split,open(lab)):
        c,cx,cy,bw,bh=int(f[0]),*map(float,f[1:5])
        if c==16 or bw*w<6 or bh*h<6:continue
        for v in range(4):add(im,[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],v,(c,st,'own'))
P='/workspace/up/parts/'
for r in csv.DictReader(open(P+'list.csv')):
    if r['source']=='ai_breadboard':continue
    im=cv2.imread(P+r['file']);n=im.shape[0];a,b=float(r['part_w'])/2,float(r['part_h'])/2
    for v in(0,1):add(im,[n/2-a,n/2-b,n/2+a,n/2+b],v,(KINDS.index(r['kind']),r['picture'],r['source']))
flush();m=list(zip(*M));np.savez(sys.argv[2],x=np.concatenate(O),y=np.array(m[0]),p=np.array(m[1]),src=np.array(m[2]),v=np.array(m[3]));print('saved',len(M))
