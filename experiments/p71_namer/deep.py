import numpy as np,torch,time,copy,sys,re
from tools.score_folder import load
from tools.score_name_test import KINDS
W='/workspace/work/'
class Net(torch.nn.Module):
    def __init__(s,layers):
        super().__init__();s.up=copy.deepcopy(torch.nn.ModuleList([layers[i] for i in range(7,11)]));s.head=torch.nn.Sequential(torch.nn.Dropout(.3),torch.nn.Linear(1536,16))
    def forward(s,y):
        for l in s.up:y=l(y)
        n=y.shape[2];c=y[:,:,n//4:-(n//4) or None,n//4:-(n//4) or None]
        return s.head(torch.cat([y.mean((2,3)),c.mean((2,3)),c.amax((2,3))],1))
def train(layers,x,y,own,epochs=5,lr=3e-4,bal=.5,seed=0,n_ep=9000,ownshare=.7):
    torch.manual_seed(seed);np.random.seed(seed);net=Net(layers);n=np.bincount(y,minlength=16)
    for p in net.parameters():p.requires_grad_(True)
    q=np.where(n[y]>0,n[y]**-bal,0);q=np.where(own,q/q[own].sum()*ownshare,q/max(q[~own].sum(),1e-9)*(1-ownshare)) if (~own).any() else q;q=q/q.sum()
    opt=torch.optim.AdamW([{'params':net.up.parameters(),'lr':lr},{'params':net.head.parameters(),'lr':lr*5}],weight_decay=.05);base=[g['lr'] for g in opt.param_groups]
    steps=epochs*n_ep//64;net.train()
    for m in net.modules():
        if isinstance(m,torch.nn.BatchNorm2d):m.eval()
    for i in range(steps):
        j=np.random.choice(len(y),64,p=q);X=torch.from_numpy(x[np.sort(j)]).float();Y=torch.from_numpy(y[np.sort(j)]).long()
        loss=torch.nn.functional.cross_entropy(net(X),Y,label_smoothing=.05);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
        for g,b in zip(opt.param_groups,base):g['lr']=b*min(1,(i+1)/50)*(1-i/steps)
    return net.eval()
def pred(net,x):
    with torch.no_grad():return torch.cat([net(torch.from_numpy(x[i:i+128]).float()).softmax(1) for i in range(0,len(x),128)]).numpy()
