import numpy as np
exec(open('/workspace/work/cv.py').read().split("if __name__")[0])
R=(np.load(W+'deep_aib.npy')+np.load(W+'aibres.npz')['b'])/2
s=np.sort(R,1)[:,::-1];o=np.argsort(-R,1);ok=o[:,0]==Y
for k in(1,2,3,4):print('right name in best',k,round(100*np.mean([Y[i] in o[i,:k] for i in range(len(Y))]),1))
for th in(.5,.6,.7,.8,.9):
    u=s[:,0]<th;print('top guess under',th,':',u.sum(),'parts, right',round(100*ok[u].mean(),1),'| in best 3',round(100*np.mean([Y[i] in o[i,:3] for i in np.flatnonzero(u)]),1),'| in best 4',round(100*np.mean([Y[i] in o[i,:4] for i in np.flatnonzero(u)]),1),'| the sure ones right',round(100*ok[~u].mean(),1))
import collections
print(collections.Counter((KINDS[Y[i]],KINDS[o[i,0]]) for i in np.flatnonzero(~ok)).most_common(22))
