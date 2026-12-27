import numpy as np,cv2,glob,os,sys,collections,torch
from tools.score_folder import load
from ada.pointer import cut
W='/workspace/work/'
tr={os.path.splitext(f)[0] for f in os.listdir(W+'more/train/images')}
R=W+'t3all/all';rng=np.random.default_rng(0)
nets={'640':load('runs/p66/p66_640_state.pt').model.float().eval().model,'960':load('runs/p66/p66_960_state.pt').model.float().eval().model} if len(sys.argv)<2 else {}
def feats(layers,crops,L=(6,8,10)):
    y=torch.from_numpy(np.stack(crops)[...,::-1].copy()).permute(0,3,1,2).float()/255;o={}
    with torch.no_grad():
        for i in range(11):
            y=layers[i](y)
            if i in L:
                h=y.shape[2];c=y[:,:,h//4:h*3//4,h//4:h*3//4];o[i]=torch.cat([y.mean((2,3)),c.mean((2,3)),c.amax((2,3))],1).numpy()
    return o
D=collections.defaultdict(list);Y=[];P=[];V=[];S=[]
for p in sorted(glob.glob(R+'/images/*')):
    st=os.path.splitext(os.path.basename(p))[0];lab=R+'/labels/'+st+'.txt'
    if not os.path.exists(lab):continue
    im=cv2.imread(p);h,w=im.shape[:2];cr=[];wide=[]
    for f in map(str.split,open(lab)):
        c,cx,cy,bw,bh=int(f[0]),*map(float,f[1:5])
        if c==16 or bw*w<6 or bh*h<6:continue
        b=[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]
        for v in range(4):
            bb,kw,mg=b,{},.15
            if v:
                s=max(b[2]-b[0],b[3]-b[1])*.08;dx,dy=rng.uniform(-s,s,2);bb=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy];kw=dict(angle=rng.uniform(-180,180),flip=bool(rng.integers(2)),gain=rng.uniform(.7,1.3));mg=rng.uniform(.05,.4)
            cr.append(cut(im,bb,mg,**kw));wide.append(cut(im,bb,mg+.7,**kw));Y.append(c);P.append(st);V.append(v);S.append(min(bw*w,bh*h))
    for nm,n in nets.items():
        for tag,C in(('t',cr),('w',wide)):
            for i in range(0,len(C),64):
                for l,x in feats(n,C[i:i+64]).items():D[f'{nm}{tag}{l}'].append(x)
np.savez(W+'refine66.npz',y=np.array(Y),p=np.array(P),v=np.array(V),s=np.array(S),unseen=np.array([q not in tr for q in P]),**{k:np.concatenate(v).astype('float32') for k,v in D.items()})
print(len(Y),len({q for q in P if q not in tr}))
