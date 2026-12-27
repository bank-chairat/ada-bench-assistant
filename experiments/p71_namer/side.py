# side by side on the 884 practice parts: same rounds, same small model, only the eyes differ
import sys,gc;sys.path.insert(0,'/workspace/work')
import numpy as np
exec(open('/workspace/work/cv.py').read().split("if __name__")[0])
from fitlow import fit as fitlow
Q=np.load(W+'pf_dev.npz');ok=(Q['src']!='ai_breadboard')&(Q['v']<2);KY=['640t6','640t8','640t10','960t6','960t8','960t10','640w8','960w8']
X=np.concatenate([D[k] for k in KY],1);Z=np.concatenate([Q[k][ok] for k in KY],1);yo=Q['y'][ok];N=np.load(W+'dino_feat.npz');o=N['src']=='own'
assert (N['y'][o]==y).all() and (N['v'][o]==v).all() and (N['y'][~o]==yo).all()
A=np.concatenate([N['t'],N['w']],1).astype('float32');DX,DZ=A[o],A[~o];D={};del A;gc.collect()
def go(a,b,own=True):
    R=np.zeros((len(y),16))
    for f in F:
        t=np.array([q in f for q in g]);te=t&te0;R[te]=name(fitlow([a[~t],b],[y[~t],yo],[3,1],seeds=3),a[te])
    return R[te0]
def tab(R):
    a=R.argmax(1);return {KINDS[k]:(int((a[Y==k]==k).sum()),int((Y==k).sum())) for k in sorted(set(Y))}
deep=np.load(W+'deep_aib.npy');out={}
def say(n,R):
    s=np.sort(R,1)[:,-1]/R.sum(1);u=s>=.7;print(n,sc(R),f'| sure {u.sum()} right {100*(R.argmax(1)==Y)[u].mean():.1f}',flush=True);print('   ',tab(R),flush=True);out[n]=R
say('A our eyes',go(X,Z));say('B DINOv2 eyes',go(DX,DZ))
say('C both, averaged',out['A our eyes']+out['B DINOv2 eyes'])
say('D app today (our eyes + deep)',out['A our eyes']+deep);say('E app today + DINOv2',(out['A our eyes']+deep)/2+out['B DINOv2 eyes'])
np.savez(W+'side.npz',**out)
