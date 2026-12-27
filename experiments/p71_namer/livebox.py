# faint boxes of the pair that never saw the 91 practice pictures, and DINOv2's look at each: livebox.py
import numpy as np,cv2,glob,os,torch,json,time
from tools.score_folder import load
from ada.zoom import detect,fuse
from ada.dino import Dino,short
from ada.pointer import cut
W='/workspace/work/';D=np.load(W+'refine.npz');un=sorted(set(D['p'][D['unseen']]));A=load('runs/mx640/state_e12.pt');B=load('runs/fx960b/state_e12.pt');net=Dino(np.load('runs/dino/dinov2_small_half.npz'))
R=[];X=[];t0=time.time();base=W+'t3all/all/images/'
for n,st in enumerate(un):
    f=glob.glob(base+glob.escape(st)+'.*')[0];im=cv2.imread(f);h,w=im.shape[:2];r=B.predict([im],conf=.05,imgsz=960,verbose=False)[0].boxes
    F=[d for d in fuse(detect(A,im,.05,.05,640),[(float(c),int(k),b) for c,k,b in zip(r.conf,r.cls,r.xyxy.tolist())]) if d[0]>=.05 and min(d[2][2]-d[2][0],d[2][3]-d[2][1])>=6]
    for i in range(0,len(F),16):
        c=np.stack([cut(im,d[2],m) for d in F[i:i+16] for m in(.15,.85)])[...,::-1].copy()
        with torch.no_grad():X.append(short(*net(torch.from_numpy(c).permute(0,3,1,2).float()/255)).reshape(len(c)//2,-1).numpy())
    R.append(dict(st=st,path=f,size=[h,w],boxes=[[float(s),int(k),[float(v) for v in b]] for s,k,b in F]))
    if n%20==0:print(n,len(F),round(time.time()-t0),flush=True)
np.savez(W+'live_x.npz',x=np.concatenate(X).astype('float32'));json.dump(R,open(W+'live_boxes.json','w'));print('saved',sum(len(r['boxes']) for r in R))
