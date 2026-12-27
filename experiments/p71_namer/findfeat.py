import sys,glob,os,json,time;sys.path.insert(0,'/workspace/work')
import numpy as np,cv2
from tiles import *
from ada.dino import Dino
W='/workspace/work/';net=Dino(np.load('runs/dino/dinov2_small_half.npz'));O=W+'ff/';os.makedirs(O,exist_ok=True)
TR={'0':lambda x,y,a,b:(x,y,a,b),'90':lambda x,y,a,b:(y,1-x,b,a),'270':lambda x,y,a,b:(1-y,x,b,a),'180':lambda x,y,a,b:(1-x,1-y,a,b)}
turn=json.load(open(W+'turn_final.json'));L=[(p,W+'t3all/all/labels/'+os.path.splitext(os.path.basename(p))[0]+'.txt','0','own') for p in sorted(glob.glob(W+'t3all/all/images/*'))]+[(f'/workspace/up/aib/{n}.jpg',f'/workspace/up/aib/{n}.txt',t,'aib') for n,t in turn.items()]
idx=[];t0=time.time()
for n,(p,l,t,src) in enumerate(L):
    if not os.path.exists(l):continue
    im=cv2.imread(p);h,w=im.shape[:2];B=[]
    for f in map(str.split,open(l)):
        x,y,a,b=TR[t](*map(float,f[1:5]));B.append([int(f[0]),(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h])
    for j,(c,q) in enumerate(tiles(im)):
        fn=f'{n:04d}_{j}.npy';np.save(O+fn,look(net,q).half().numpy());idx.append(dict(f=fn,st=os.path.splitext(os.path.basename(p))[0],src=src,crop=c,size=[h,w],tile=q.shape[:2],boxes=B,j=j))
    if n%40==0:print(n,round(time.time()-t0),flush=True)
json.dump(idx,open(W+'ff.json','w'));print('saved',len(idx))
