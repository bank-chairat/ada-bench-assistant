import sys;sys.path.insert(0,'/workspace/work')
from deep import *
src=open(W+'cv.py').read().split("if __name__")[0];exec(src)
C=np.load(W+'dc_mx.npz');E=np.load(W+'dc_aib.npz');J=E['p']!='021_train';cx=np.concatenate([C['x'],E['x'][J]]);cy=np.concatenate([C['y'],E['y'][J]]).astype(int);cp=np.concatenate([C['p'],E['p'][J]]);cs=np.concatenate([C['src'],E['src'][J]]);cv_=np.concatenate([C['v'],E['v'][J]]);own=cs=='own';cg=np.array([grp(s) if o else '-' for s,o in zip(cp,own)])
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
old=np.load(W+'aibres.npz');D0=np.load(W+'deepres0.npy') if __import__('os').path.exists(W+'deepres0.npy') else None
R=go();np.save(W+'deep_aib.npy',R);print('deep with fixed parts',sc(R),tab(R));print('deep + small, both with',sc(R+old['b']),tab(R+old['b']))
