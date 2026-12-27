import numpy as np,torch,json,random
from torch import nn
from torch.nn import functional as F_
W='/workspace/work/';ST=7            # one cell = 7 tile pixels (half a patch)
class Head(nn.Module):
    def __init__(s,c=96):
        super().__init__();s.n=nn.BatchNorm2d(768);s.a=nn.Sequential(nn.Conv2d(768,192,1),nn.GroupNorm(16,192),nn.GELU(),nn.Conv2d(192,c*4,1),nn.PixelShuffle(2),nn.GELU())
        s.b=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.GELU(),nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.GELU())
        s.o=nn.Conv2d(c,5,1);nn.init.zeros_(s.o.weight);s.o.bias.data=torch.tensor([-4.,1.,1.,1.,1.])
    def forward(s,x):
        o=s.o(s.b(s.a(F_.dropout2d(s.n(x),.1,s.training))));return o[:,0],(o[:,1:].clamp(-3,5)).exp()*ST
def target(it):
    """per cell: 1 part, 0 nothing, -1 do not care; and distances to the box sides (tile pixels)"""
    H,Wd=[v//ST for v in it['tile']];x0,y0,x1,y1=it['crop'];s=it['tile'][1]/(x1-x0);cls=np.zeros((H,Wd),'float32');box=np.zeros((5,H,Wd),'float32')
    yy,xx=np.mgrid[0:H,0:Wd];cx,cy=(xx+.5)*ST,(yy+.5)*ST
    for k,a,b,c,d in sorted(it['boxes'],key=lambda q:-(q[3]-q[1])*(q[4]-q[2])):
        A,B,C,D=(a-x0)*s,(b-y0)*s,(c-x0)*s,(d-y0)*s;w,h=C-A,D-B
        ca,cb,cc,cd=max(A,0),max(B,0),min(C,Wd*ST),min(D,H*ST)
        if cc-ca<=2 or cd-cb<=2:continue
        full=(cc-ca)*(cd-cb)>=.9*w*h;m=(abs(cx-(A+C)/2)<=max(ST*.55,w*.2))&(abs(cy-(B+D)/2)<=max(ST*.55,h*.2));inn=(cx>A)&(cx<C)&(cy>B)&(cy<D)
        if k==16 or not full or min(w,h)<6:cls[inn&(cls<1)]=-1;continue
        if w*h<.3*H*Wd*ST*ST:cls[inn&(cls<1)]=-1            # around the middle of a small part: do not care
        cls[m]=1;box[4][m]=1/max(1,m.sum())
        for i,v in enumerate((cx-A,cy-B,C-cx,D-cy)):box[i][m]=v[m]
    return cls,box
def batch(items):
    n=len(items);X=torch.zeros(n,768,40,40);C=-torch.ones(n,80,80);B=torch.zeros(n,5,80,80)
    for i,it in enumerate(items):
        f=torch.from_numpy(np.load(W+'ff/'+it['f'])).float().permute(2,0,1);h,w=f.shape[1:];c,b=target(it);X[i,:,:h,:w]=f;C[i,:2*h,:2*w]=torch.from_numpy(c);B[i,:,:2*h,:2*w]=torch.from_numpy(b)
    return X,C,B
def loss(p,d,C,B):
    W_=B[:,4];n=max(1.,W_[C>0].sum().item());ok=C>=0;y=C[ok];z=p[ok];q=z.sigmoid();pt=torch.where(y>0,q,1-q)
    ce=F_.binary_cross_entropy_with_logits(z,y,reduction='none')*(1-pt)**2;l=(ce*torch.where(y>0,W_[ok].clamp(min=.02)*4,.25)).sum()
    m=C>0
    if not m.any():return l/n
    a=d.permute(0,2,3,1)[m];b=B[:,:4].permute(0,2,3,1)[m].clamp(min=.5);w=W_[m]
    I=(torch.min(a[:,0],b[:,0])+torch.min(a[:,2],b[:,2]))*(torch.min(a[:,1],b[:,1])+torch.min(a[:,3],b[:,3]));U=(a[:,0]+a[:,2])*(a[:,1]+a[:,3])+(b[:,0]+b[:,2])*(b[:,1]+b[:,3])-I
    g=1-I/U;e=(a.clamp(min=.5).log()-b.log()).abs().mean(1);return (l+((g*2+e*2)*w).sum())/n
def train(items,epochs=6,bs=4,seed=0,log=None,lr=2e-3):
    torch.manual_seed(seed);random.seed(seed);net=Head();opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.05);S=epochs*len(items)//bs;k=0;net.train()
    for e in range(epochs):
        L=items[:];random.shuffle(L);t=0
        for i in range(0,len(L)-bs+1,bs):
            for g in opt.param_groups:g['lr']=lr*min(1,(k+1)/100)*(1-k/(S+1))
            l=loss(*net(b[0]),*b[1:]) if (b:=batch(L[i:i+bs])) else 0;opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();k+=1;t+=l.item()
        if log:log(e,t/(len(L)//bs))
    return net.eval()
def find(net,f,it,least=.05):
    with torch.no_grad():p,d=net(torch.from_numpy(f).float().permute(2,0,1)[None])
    p=p[0].sigmoid();pk=(p==F_.max_pool2d(p[None],3,1,1)[0])&(p>=least);x0,y0,x1,y1=it['crop'];s=it['tile'][1]/(x1-x0);o=[]
    for y,x in pk.nonzero().tolist():
        l,t,r,b=d[0,:,y,x].tolist();cx,cy=(x+.5)*ST,(y+.5)*ST;o.append((p[y,x].item(),0,((cx-l)/s+x0,(cy-t)/s+y0,(cx+r)/s+x0,(cy+b)/s+y0)))
    return o
