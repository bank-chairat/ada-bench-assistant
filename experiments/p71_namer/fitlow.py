# same as tools.part_namer.fit, but parts can count several times without copying them
import numpy as np,torch
from ada.pointer import small_net
def fit(parts,ys,times,decay=.05,steps=400,balance=.5,seeds=3):
    n=[len(p) for p in parts];X=np.empty((sum(n),parts[0].shape[1]),'float32');o=0
    for p in parts:X[o:o+len(p)]=p;o+=len(p)
    y=np.concatenate(ys).astype(int);ix=np.concatenate([np.tile(np.arange(a,a+k),t) for a,k,t in zip(np.cumsum([0]+n[:-1]),n,times)])
    q=np.bincount(ix,minlength=len(X)).astype('float64');q/=q.sum();mean=(q@X).astype('float32');var=np.zeros(X.shape[1])
    for i in range(0,len(X),1000):X[i:i+1000]-=mean;var+=q[i:i+1000]@(X[i:i+1000]**2)
    std=(np.sqrt(var)+1e-3).astype('float32');X/=std;Y=torch.from_numpy(y);XT=torch.from_numpy(X);IX=torch.from_numpy(ix)
    c=torch.bincount(Y[IX],minlength=16).float();w=torch.where(c>0,(c.clamp(min=1)/c.sum())**-balance,torch.zeros(16));w=w/w[Y[IX]].mean();nets=[]
    for s in range(seeds):
        torch.manual_seed(s);net=small_net(X.shape[1],16);opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=decay)
        for i in range(steps):
            j=IX[torch.randint(len(IX),(256,))];loss=torch.nn.functional.cross_entropy(net(XT[j]),Y[j],w,label_smoothing=.05);opt.zero_grad();loss.backward();opt.step();opt.param_groups[0]['lr']=2e-3*(1-i/steps)
        nets.append(net.eval())
    return {'mean':mean,'std':std,'nets':nets}
