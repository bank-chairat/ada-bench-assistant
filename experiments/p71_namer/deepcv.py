import sys;sys.path.insert(0,'/workspace/work')
from deep import *
src=open(W+'cv.py').read().split("if __name__")[0];exec(src)
C=np.load(W+'dc_mx.npz');cx,cy,cp,cs,cv_=C['x'],C['y'].astype(int),C['p'],C['src'],C['v'];own=cs=='own';cg=np.array([grp(s) if o else '-' for s,o in zip(cp,own)])
L=load('runs/mx640/state_e12.pt').model.float().eval().model;tu=(cv_==0)&own&np.isin(cp,np.unique(p[un]))
assert (cy[tu]==Y).all()
seq=np.flatnonzero(tu)
def go(only_own=False,**kw):
    R=np.zeros((len(cy),16),'float32');t0=time.time()
    for f in F:
        te=np.isin(cg,list(f))&own;tr=~te&(own if only_own else True);net=train(L,cx[tr],cy[tr],own[tr],**kw);te&=tu;R[te]=pred(net,cx[te]);print('.',round(time.time()-t0),end=' ',flush=True)
    return R[seq]
def tab(R):
    a=R.argmax(1);return {KINDS[k]:(int((a[Y==k]==k).sum()),int((Y==k).sum())) for k in sorted(set(Y))}
O={}
old=np.load(W+'cv2res.npz')
for nm,kw in(('own+older 5ep',{}),('own only',dict(only_own=True)),('own+older 10ep',dict(epochs=10))):
    O[nm]=go(**kw);print(nm,sc(O[nm]),'| with the small model:',sc(O[nm]+old['3']),flush=True);print(tab(O[nm]),flush=True)
np.savez(W+'deepres.npz',**{str(i):v for i,v in enumerate(O.values())})
