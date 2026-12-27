import sys,io,contextlib;sys.path.insert(0,'/workspace/work')
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/workspace/work/judge.py').read().split("curve('today")[0])
u=(ly>=0);X0=[DX,DZ,LX[u&(ly<16)]];Y0=[y,yo,ly[u&(ly<16)]]
n1=fit17([DX,DZ,LX[u]],[y,yo,ly[u]],[2,1,3],seeds=5);n0=fit17(X0,Y0,[2,1,3],seeds=5)
A=np.concatenate([feat(P,P0,kd),good[:,None]],1);mu,sd=A[:,:-1].mean(0),A[:,:-1].std(0)+1e-6;_,w=logit(A[:,:-1],good,.01)
st=lambda n:{'mean':torch.from_numpy(n['mean']),'std':torch.from_numpy(n['std']),'nets':[q.state_dict() for q in n['nets']]}
import os;os.makedirs('runs/p74',exist_ok=True);torch.save({'with_none':st(n1),'no_none':st(n0),'mu':torch.from_numpy(mu),'sd':torch.from_numpy(sd),'w':torch.from_numpy(w)},'runs/p74/live.pt');print('saved',dict(zip(['p','p0','none','conf','same','same*conf','hidden','p(detector name)','gap','long','short','base'],w.round(2))))
