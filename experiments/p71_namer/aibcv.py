import numpy as np,time
exec(open('/workspace/work/cv.py').read().split("if __name__")[0])
Q=np.load(W+'pf_dev.npz');ok=Q['src']!='ai_breadboard';print('older parts',(ok&(Q['v']==0)).sum())
KY=['640t6','640t8','640t10','960t6','960t8','960t10','640w8','960w8'];X=np.concatenate([D[k] for k in KY],1);Z=np.concatenate([Q[k] for k in KY],1)
U=np.load(W+'pf_aib.npz');Z2=np.concatenate([U[k] for k in KY],1);u=U['pic']!='021_train'
import sys,gc;sys.path.insert(0,W);from fitlow import fit as fitlow
Zo=Z[ok];Yo=Q['y'][ok];Z2=Z2[u];Yu=U['y'][u];del Z;D={k:0 for k in ()};gc.collect()
def go(use,seeds=2):
    R=np.zeros((len(y),16))
    for f in F:
        t=np.array([q in f for q in g]);te=t&te0;A=[X[~t],Zo];B=[y[~t],Yo];N=[3,1]
        if use:A.append(Z2);B.append(Yu);N.append(1)
        R[te]=name(fitlow(A,B,N,seeds=seeds),X[te])
    return R[te0]
def tab(R):
    a=R.argmax(1);return {KINDS[k]:(int((a[Y==k]==k).sum()),int((Y==k).sum())) for k in sorted(set(Y))}
o={}
for n in(0,1):
    o[n]=go(n);print(['before','with fixed breadboard parts'][n],sc(o[n]),tab(o[n]),flush=True)
np.savez(W+'aibres.npz',a=o[0],b=o[1])
