import json,sys,cv2,collections,time,numpy as np,torch
from ada.zoom import fuse,merge
from ada.dino import Dino,short
from ada.pointer import cut,small_net
from tools.score_detections import checked_images,kinds_labels,score_frame,add
W='/workspace/work/';CUT=float(sys.argv[1]);net=Dino(np.load('runs/dino/dinov2_small_half.npz'));ck=torch.load('runs/p74/live.pt',weights_only=True);mu,sd,w=[ck[k].numpy() for k in('mu','sd','w')]
def mk(c,n):
    o=[]
    for s in c['nets']:
        m=small_net(2304,n);m.load_state_dict(s);o.append(m.eval())
    return lambda X:np.mean([m((X-c['mean'])/c['std']).softmax(1).numpy() for m in o],0)
f1,f0=mk(ck['with_none'],17),mk(ck['no_none'],17)
def lo(x):x=np.clip(x,1e-4,1-1e-4);return np.log(x/(1-x))
out={}
for t,fo,js in(('v1','/workspace/up/bench_v1/data/bench_v1','fuse_b1_p66.json'),('v2','/workspace/up/bench_v2','fuse_v2_p66.json')):
    d=json.load(open(W+js));K=d['kinds'];T={'today':{},'judge':{}};C=collections.defaultdict(dict)
    for r in d['rows']:
        im=cv2.imread(r['path']);h,wd=im.shape[:2];B=[q for q in fuse(r['one'],r['two']) if q[0]>=.05 and min(q[2][2]-q[2][0],q[2][3]-q[2][1])>=6];key=kinds_labels(r['path'],K,wd,h)
        def sc(D):return score_frame(key,[{'kind':K[k],'box':[b[0],b[1],b[2]-b[0],b[3]-b[1]]} for _,k,b in D],h*wd)
        add(T['today'],sc([q for q in fuse(r['one'],r['two']) if q[0]>=.4 and q[1]!=16]));keep=[]
        if B:
            c=np.stack([cut(im,q[2],m) for q in B for m in(.15,.85)])[...,::-1].copy()
            with torch.no_grad():X=short(*net(torch.from_numpy(c).permute(0,3,1,2).float()/255)).reshape(len(B),-1);P,P0=f1(X),f0(X)
            M=(P+P0)/2;kd=M[:,:16].argmax(1);i=np.arange(len(B));p=P[:,:16];s=np.sort(p,1);cf=np.array([q[0] for q in B]);dk=np.array([q[1] for q in B]);z=np.array([[(q[2][2]-q[2][0])/wd,(q[2][3]-q[2][1])/h] for q in B])
            F=np.stack([lo(p[i,kd]),lo(P0[i,kd]),lo(P[:,16]),lo(cf),(dk==kd)*1.,(dk==kd)*lo(cf),(dk==16)*1.,p[i,np.minimum(dk,15)]*(dk<16),s[:,-1]-s[:,-2],np.log(z.max(1)),np.log(z.min(1)+1e-3)],1)
            J=1/(1+np.exp(-(np.c_[(F-mu)/sd,np.ones(len(B))]@w)));keep=merge([(J[j],int(kd[j]),B[j][2]) for j in range(len(B)) if J[j]>=CUT])
        q=sc(keep);add(T['judge'],q);add(C[r['path'].split('/')[-1][:3]],q)
    for n,q in T.items():print(t,n,f"named {q['named_right']}/{q['parts']} = {100*q['named_right']/q['parts']:.1f}%  right when shown {100*q['named_right']/q['ada_boxes']:.1f}%  invented {q['invented']/q['frames']:.2f}",{k:(v['named_right'],v['parts']) for k,v in q['per_kind'].items()})
    print({k:(v['named_right'],v['parts']) for k,v in C.items()});out[t]=dict(T['judge'],clips=C)
json.dump(out,open('experiments/part3_detector/p74_live.json','w'),indent=1,default=float)
