import sys,io,contextlib;sys.path.insert(0,'/workspace/work')
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/workspace/work/livecv.py').read().rsplit("if __name__",1)[0])
import torch
P=np.load(W+'liveP.npy');P0=np.load(W+'liveP0.npy');M=(P+P0)/2
sizes=np.array([[ (b[2]-b[0])/r['size'][1],(b[3]-b[1])/r['size'][0]] for r in R for _,_,b in r['boxes']])
def lo(x):return np.log(np.clip(x,1e-4,1-1e-4)/(1-np.clip(x,1e-4,1-1e-4)))
def feat(P,P0,kd):
    p=P[:,:16];q=np.sort(p,1);i=np.arange(len(p))
    return np.stack([lo(p[i,kd]),lo(P0[i,kd]),lo(P[:,16]),lo(conf),(dk==kd)*1.,(dk==kd)*lo(conf),(dk==16)*1.,p[i,np.minimum(dk,15)]*(dk<16),q[:,-1]-q[:,-2],np.log(sizes.max(1)),np.log(sizes.min(1)+1e-3)],1)
def logit(X,y,l2):
    m,s=X.mean(0),X.std(0)+1e-6;A=torch.tensor(np.c_[(X-m)/s,np.ones(len(X))]);Y=torch.tensor(y*1.);w=torch.zeros(A.shape[1],dtype=torch.float64,requires_grad=True);opt=torch.optim.LBFGS([w],max_iter=200)
    def c():
        opt.zero_grad();l=torch.nn.functional.binary_cross_entropy_with_logits(A@w,Y)+l2*(w[:-1]**2).sum();l.backward();return l
    opt.step(c);w=w.detach().numpy();return lambda Z:1/(1+np.exp(-(np.c_[(Z-m)/s,np.ones(len(Z))]@w))),w
kd=M[:,:16].argmax(1);good=ly==kd;Xf=feat(P,P0,kd);S=np.zeros(len(ly))
for f in F:
    t=np.array([q in f for q in gf])[fr];S[t]=logit(Xf[~t],good[~t],.01)[0](Xf[t])
np.save(W+'judgeS.npy',S);np.save(W+'judgekd.npy',kd)
def curve(n,k,s):
    out=[]
    for c in np.unique(np.quantile(s,np.linspace(.02,.97,60))):
        t=evalrule(k,s,c);out.append((100*t['named_right']/max(1,t['ada_boxes']),100*t['named_right']/t['parts'],t['invented']/len(R),c))
    for goal in(70,75,80,85,90):
        z=[o for o in out if o[0]>=goal]
        print(n,f'right when shown >= {goal}:',('named %.1f%%  right %.1f%%  invented %.2f  cutoff %.2f'%(lambda b:(b[1],b[0],b[2],b[3]))(max(z,key=lambda o:o[1]))) if z else 'never',flush=True)
curve('today      ',dk,conf);curve('DINOv2 only',P[:,:16].argmax(1),P[:,:16].max(1));curve('judge      ',kd,S)
# a judge with the detector's own names only: is it the names or the judging that helps?
kd2=np.where(dk<16,dk,kd);X2=feat(P,P0,kd2);S2=np.zeros(len(ly))
for f in F:
    t=np.array([q in f for q in gf])[fr];S2[t]=logit(X2[~t],(ly==kd2)[~t],.01)[0](X2[t])
curve('judge, detector names',kd2,S2)
