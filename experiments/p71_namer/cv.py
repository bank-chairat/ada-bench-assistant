import numpy as np,re,torch,collections,sys
from tools.part_namer import fit,name
from tools.score_name_test import KINDS
W='/workspace/work/';D=np.load(W+'refine.npz');y,p,v,un=D['y'],D['p'],D['v'],D['unseen']
def grp(s):
    s=s.replace('t3_','');s=re.sub(r'(maliet|lippens|heck|sica|ose|ryo|emf|hp).*',r'\1',s);return re.sub(r'[_\-]*\d+$','',s)
g=np.array([grp(s) for s in p]);G=sorted(set(g[un]));print('groups of unseen',len(G),G[:40]);rng=np.random.default_rng(1);rng.shuffle(G);F=[set(G[i::5]) for i in range(5)]
te0=un&(v==0);print('practice parts',te0.sum())
def run(keys,seeds=3,**kw):
    X=np.concatenate([D[k] for k in keys],1);R=np.zeros((len(y),16))
    for f in F:
        t=np.array([q in f for q in g]);te=t&te0;R[te]=name(fit(X[~t],y[~t],seeds=seeds,**kw),X[te])
    return R[te0]
Y=y[te0];pic=p[te0]
def sc(R):
    a=R.argmax(1)==Y;t=np.mean([Y[i] in R[i].argsort()[-2:] for i in range(len(Y))]);bal=np.mean([a[Y==k].mean() for k in set(Y)]);pm=np.mean([a[pic==q].mean() for q in set(pic)])
    return f'right {a.mean()*100:.1f}  per picture {pm*100:.1f}  per kind {bal*100:.1f}  two {t*100:.1f}'
if __name__=='__main__':
    A={}
    for nm,k in dict(now=['640t6','640t10'],l4=['640t4','640t6','640t10'],l8=['640t6','640t8','640t10'],l468=['640t4','640t6','640t8','640t10'],wide=['640t6','640t10','640w10'],only960=['960t6','960t10'],both=['640t6','640t10','960t6','960t10'],bothwide=['640t6','640t10','960t6','960t10','640w10','960w10'],all8wide=['640t6','640t8','640t10','960t6','960t8','960t10','640w8','960w8']).items():
        A[nm]=run(k);print(f'{nm:9s}',sc(A[nm]),flush=True)
    print('average of now+only960',sc(A['now']+A['only960']));print('average of now,960,wide',sc(A['now']+A['only960']+A['wide']))
    for kw in(dict(steps=1000),dict(balance=.25),dict(balance=.75),dict(decay=.5)):print(kw,sc(run(['640t6','640t10'],**kw)),flush=True)
    R=A['now'].argmax(1);print({KINDS[k]:(int((R[Y==k]==k).sum()),int((Y==k).sum())) for k in sorted(set(Y))})
