import sys;sys.path.insert(0,'/workspace/work')
from deep import *
C=np.load(W+'dc_66.npz');L=load('runs/p66/p66_640_state.pt').model.float().eval().model
n=train(L,C['x'],C['y'].astype(int),C['src']=='own');torch.save(n.state_dict(),W+'deep66.pt');print('deep saved')
