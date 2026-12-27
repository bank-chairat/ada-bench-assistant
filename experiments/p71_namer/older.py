import numpy as np,time
exec(open('/workspace/work/cv.py').read().split("if __name__")[0])
Q=np.load(W+'pf_dev.npz');ok=Q['src']!='ai_breadboard';print('older parts',(ok&(Q['v']==0)).sum())
KY=['640t6','640t8','640t10','960t6','960t8','960t10','640w8','960w8'];X=np.concatenate([D[k] for k in KY],1);Z=np.concatenate([Q[k] for k in KY],1)
def go(sel,rep=1,seeds=2,**kw):
    R=np.zeros((len(y),16))
    for f in F:
        t=np.array([q in f for q in g]);te=t&te0
        A=np.concatenate([X[~t]]*rep+([Z[sel]] if sel.any() else []));B=np.concatenate([y[~t]]*rep+([Q['y'][sel]] if sel.any() else []));R[te]=name(fit(A,B,seeds=seeds,**kw),X[te])
    return R[te0]
def show(n,R):
    print(n,sc(R),flush=True)
t0=time.time();none=np.zeros(len(ok),bool);res={}
for n,s,r in(('without older parts',none,1),('with older parts',ok,1),('with older parts, only plain copy',ok&(Q['v']==0),1),('with, bench pictures counted 3 times',ok,3)):
    res[n]=go(s,r);show(n,res[n]);print(round(time.time()-t0))
for n in('without older parts','with older parts'):
    R=res[n].argmax(1);print(n,{KINDS[k]:(int((R[Y==k]==k).sum()),int((Y==k).sum())) for k in sorted(set(Y))})
np.savez(W+'cv2res.npz',**{str(i):v for i,v in enumerate(res.values())})
