# features of the older parts: pfeat.py M640 M960 OUT COPIES
import sys,csv,cv2,numpy as np,collections
from tools.score_folder import load
from ada.pointer import cut
a640,a960,out,copies=sys.argv[1:5];src=open('/workspace/work/refine.py').read();ns={'np':np};import torch;ns['torch']=torch
exec(src[src.index('def feats'):src.index('D=collections')],ns);feats=ns['feats']
nets={'640':load(a640).model.float().eval().model,'960':load(a960).model.float().eval().model}
from tools.score_name_test import KINDS
P='/workspace/up/parts/';rng=np.random.default_rng(0);D=collections.defaultdict(list);Y=[];G=[];V=[];S=[];t=[];w=[]
def flush():
    for nm,n in nets.items():
        a=feats(n,t,(6,8,10));b=feats(n,w,(8,))
        for l,x in a.items():D[f'{nm}t{l}'].append(x)
        D[f'{nm}w8'].append(b[8])
    t.clear();w.clear()
for r in csv.DictReader(open(P+'list.csv')):
    im=cv2.imread(P+r['file']);n=im.shape[0];pw,ph=float(r['part_w']),float(r['part_h'])
    for v in range(int(copies)):
        dx=dy=0;kw={};mg=.15
        if v:
            q=max(pw,ph)*.08;dx,dy=rng.uniform(-q,q,2);kw=dict(angle=rng.uniform(-180,180),flip=bool(rng.integers(2)),gain=rng.uniform(.6,1.3));mg=rng.uniform(.05,.4)
            if v==2:                                    # as small and soft as in a video
                f=rng.uniform(.15,.5);im2=cv2.resize(cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),(n,n),interpolation=1)
            else:im2=im
        else:im2=im
        b=[n/2-pw/2+dx,n/2-ph/2+dy,n/2+pw/2+dx,n/2+ph/2+dy];t.append(cut(im2,b,mg,**kw));w.append(cut(im2,b,mg+.7,**kw));Y.append(KINDS.index(r['kind']));G.append(r['source']);V.append(v);S.append(r['picture'])
    if len(t)>=63:flush()
if t:flush()
np.savez(out,y=np.array(Y),src=np.array(G),v=np.array(V),pic=np.array(S),**{k:np.concatenate(v).astype('float32') for k,v in D.items()});print('saved',len(Y))
