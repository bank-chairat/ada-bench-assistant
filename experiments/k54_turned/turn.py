import cv2,glob,json,collections,numpy as np
from tools.score_folder import load
from tools.score_name_test import KINDS
D='/workspace/up/aib/';m=load('runs/p66/p66_640_state.pt')
TR={'0':lambda x,y,a,b:(x,y,a,b),'90':lambda x,y,a,b:(y,1-x,b,a),'270':lambda x,y,a,b:(1-y,x,b,a),'180':lambda x,y,a,b:(1-x,1-y,a,b)}
def iou(p,q):
    w=min(p[0]+p[2]/2,q[0]+q[2]/2)-max(p[0]-p[2]/2,q[0]-q[2]/2);h=min(p[1]+p[3]/2,q[1]+q[3]/2)-max(p[1]-p[3]/2,q[1]-q[3]/2)
    return 0 if w<=0 or h<=0 else w*h/(p[2]*p[3]+q[2]*q[3]-w*h)
out={};C=collections.Counter();K=collections.Counter()
for p in sorted(glob.glob(D+'*.jpg')):
    im=cv2.imread(p);L=[(int(f[0]),*map(float,f[1:5])) for f in map(str.split,open(p[:-3]+'txt')) if len(f)==5]
    r=m.predict([im],conf=.05,imgsz=1280,verbose=False)[0].boxes;P=list(zip(r.cls.tolist(),r.xywhn.tolist()))
    s={k:sum(max([iou(t(*l[1:]),q)*(1 if c==l[0] else .4) for c,q in P] or [0]) for l in L)/max(1,len(L)) for k,t in TR.items()}
    b=sorted(s,key=s.get,reverse=True);n=p.split('/')[-1][:-4];out[n]={'turn':b[0],'s':{k:round(v,2) for k,v in s.items()},'gap':round(s[b[0]]-s[b[1]],2),'n':len(L),'size':im.shape[1::-1]};C[(b[0],im.shape[1::-1])]+=1
    for l in L:K[KINDS[l[0]]]+=1
json.dump(out,open('/workspace/work/turn.json','w'),default=int);print(len(out),dict(C));print(dict(K));print('unsure',sum(v['gap']<.08 for v in out.values()),[(k,v['turn'],v['gap'],v['n']) for k,v in out.items() if v['gap']<.08][:60])
