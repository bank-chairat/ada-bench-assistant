import sys,json,collections;sys.path.insert(0,'/workspace/work')
import numpy as np
exec(open('/workspace/work/cv.py').read().split("if __name__")[0]);D=None
from fit17 import fit as fit17
from ada.zoom import iou,merge
from tools.score_detections import kinds_labels,score_frame,add
R=json.load(open(W+'live_boxes.json'));LX=np.load(W+'live_x.npz')['x'];K=[*KINDS[:16],'hidden']
fr=[];ly=[];lk=[];i0=0;KEY=[]
for n,r in enumerate(R):
    h,w=r['size'];key=kinds_labels(r['path'],K,w,h);KEY.append(key)
    for s,k,b in r['boxes']:
        o=[(iou(b,[q['box'][0],q['box'][1],q['box'][0]+q['box'][2],q['box'][1]+q['box'][3]]),q['kind']) for q in key];m=max(o,default=(0,''))
        ly.append(K.index(m[1]) if m[0]>=.5 and m[1] in K[:16] else 16 if m[0]<.3 else -1);fr.append(n)
ly=np.array(ly);fr=np.array(fr);print('boxes',len(ly),'on a part',(ly>=0).sum()-(ly==16).sum(),'not a part',(ly==16).sum(),'in between',(ly<0).sum())
N=np.load(W+'dino_feat.npz');o=N['src']=='own';A=np.concatenate([N['t'],N['w']],1).astype('float32');DX,DZ,yo=A[o],A[~o],N['y'][~o];del A
gf=np.array([grp(r['st']) for r in R])
def cv(neg=True,**kw):
    P=np.zeros((len(ly),17))
    for f in F:
        t=np.array([q in f for q in g]);tb=np.array([q in f for q in gf])[fr];u=~tb&(ly>=0)&((ly<16)|neg)
        P[tb]=name(fit17([DX[~t],DZ,LX[u]],[y[~t],yo,ly[u]],[2,1,3],**kw),LX[tb])
    return P
conf=np.array([s for r in R for s,_,_ in r['boxes']]);dk=np.array([k for r in R for _,k,_ in r['boxes']]);bx=[b for r in R for _,_,b in r['boxes']]
def evalrule(kind,score,cut,limit=.5):
    tot={}
    for n,r in enumerate(R):
        j=np.flatnonzero((fr==n)&(score>=cut)&(kind<16));M=merge([(float(score[i]),int(kind[i]),bx[i]) for i in j],limit)
        h,w=r['size'];add(tot,score_frame(KEY[n],[{'kind':K[k],'box':[b[0],b[1],b[2]-b[0],b[3]-b[1]]} for _,k,b in M],h*w))
    return tot
def line(n,t):
    print(f"{n:42s} named {100*t['named_right']/t['parts']:.1f}% ({t['named_right']}/{t['parts']}) right when shown {100*t['named_right']/max(1,t['ada_boxes']):.1f}% invented {t['invented']/len(R):.2f}",flush=True)
if __name__=='__main__':
    for c in(.3,.35,.4,.5):line(f'today: detector at {c}',evalrule(dk,conf,c))
    P=cv();np.save(W+'liveP.npy',P);P0=cv(neg=False);np.save(W+'liveP0.npy',P0)
    for nm,Q in(('DINOv2 names, no "not a part"',P0),('DINOv2 names, with "not a part"',P)):
        kd=Q[:,:16].argmax(1);sc=Q[:,:16].max(1)
        for c in(.3,.4,.5,.6,.7,.8):line(f'{nm} {c}',evalrule(kd,sc,c))
    kd=P[:,:16].argmax(1);sc=P[:,:16].max(1);dt=np.where(dk==kd,conf,0)
    for a in(.25,.5,1):
        m=sc+a*conf
        for c in(.4,.5,.6,.7,.8):line(f'DINOv2 + {a} x detector confidence {c}',evalrule(kd,m,c))
