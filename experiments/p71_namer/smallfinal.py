import numpy as np,torch
from tools.part_namer import fit
W='/workspace/work/';KY=['640t6','640t8','640t10','960t6','960t8','960t10','640w8','960w8'];D=np.load(W+'refine66.npz');Q=np.load(W+'pf_66.npz');ok=Q['src']!='ai_breadboard'
X=np.concatenate([D[k] for k in KY],1);Z=np.concatenate([Q[k] for k in KY],1)[ok]
m=fit(np.concatenate([X]*3+[Z]),np.concatenate([D['y']]*3+[Q['y'][ok]]),seeds=5)
torch.save({'mean':torch.from_numpy(m['mean']),'std':torch.from_numpy(m['std']),'nets':[n.state_dict() for n in m['nets']]},W+'small66.pt');print('small saved')
