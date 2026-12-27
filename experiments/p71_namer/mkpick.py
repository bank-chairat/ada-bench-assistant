import numpy as np,cv2,glob,os,json,random,zipfile,sys
exec(open('/workspace/work/cv.py').read().split("if __name__")[0]);D=None
from ada.pointer import outlined,PartNamer
from tools.score_detections import checked_images,kinds_labels
W='/workspace/work/'
WORD={"resistor":("resistor","small tube with colored bands and a wire at each end"),"potentiometer":("potentiometer","round knob, or small square block with a screw slot, three legs"),
"capacitor":("capacitor","upright can with a stripe, or small colored disc or box with two legs"),"diode":("diode","small black or glass tube with one stripe at an end"),
"LED":("LED","small clear or colored plastic dome, a light"),"transistor":("transistor","small black half round or flat body with three legs in a row, maybe a metal tab"),
"chip":("chip","flat black rectangle with rows of metal legs on two or four sides"),"inductor":("inductor","coil of copper wire, or a ring wound with wire"),
"fuse":("fuse","glass tube with metal caps on both ends"),"switch":("switch","push button or lever, often a round button on a square metal body"),
"battery":("battery","cylinder or block cell that gives power"),"buzzer":("buzzer","black round can with a small hole on top"),"motor":("motor","metal can with a shaft, or a servo"),
"board/module":("circuit board","flat board, often green or blue, with parts on it"),"breadboard":("breadboard","white plastic board full of small holes"),"other":("something else","another part, such as a display, connector or crystal")}
rng=random.Random(0)
def ask(ks,more):
    ks=list(ks);rng.shuffle(ks)
    return "This photo is from an electronics workbench. Look only at the thing inside the red box. Which of these is it?\n"+"\n".join(f"- {WORD[k][0]}: {WORD[k][1]}" for k in ks)+more+"\nAnswer with only the name before the colon."
J=[];z=zipfile.ZipFile('/workspace/ada_pick.zip','w',zipfile.ZIP_STORED)
def add(part,im,box,p,truth,ref):
    o=[k for k,_ in sorted(p.items(),key=lambda q:-q[1])];i=f'{len(J):04d}';jpg=outlined(im,box)
    if jpg is None:return
    z.writestr(f'ada_pick/pics/{i}.jpg',jpg);J.append(dict(id=i,part=part,answer=WORD[truth][0],pick=ask(o[:4],''),open=ask([k for k in KINDS if k!='hidden'],"\n- not sure: too small or unclear to say"),ref=ref,own=p,truth=truth))
R=(np.load(W+'deep_aib.npy')+np.load(W+'aibres.npz')['b'])/2
n=0;base=W+'t3all/all';un=set(p[te0]);tot=0
for q in sorted(glob.glob(base+'/images/*')):
    st=os.path.splitext(os.path.basename(q))[0]
    if st not in un:continue
    im=cv2.imread(q);h,w=im.shape[:2]
    for f in map(str.split,open(f'{base}/labels/{st}.txt')):
        c,cx,cy,bw,bh=int(f[0]),*map(float,f[1:5])
        if c==16 or bw*w<6 or bh*h<6:continue
        assert pic[n]==st and Y[n]==c
        if R[n].max()<.7:add('practice',im,[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],dict(zip(KINDS,R[n].tolist())),KINDS[c],['practice',n])
        n+=1
assert n==len(Y);print('practice',len(J))
N=PartNamer('runs/p71/point.pt');T={}
for t,fo in(('v2','/workspace/up/bench_v2'),('v1','/workspace/up/bench_v1/data/bench_v1')):
    T[t]=[]
    for q in checked_images(fo):
        im=cv2.imread(q);h,w=im.shape[:2]
        for g in kinds_labels(q,KINDS,w,h):
            if g['kind']=='ignore':continue
            x,y_,a,b=g['box'];bx=[x,y_,x+a,y_+b];o=N.name(im,bx);T[t].append(dict(kind=g['kind'],own=o,frame=os.path.basename(q)))
            if max(o.values())<.7:add('test',im,bx,o,g['kind'],[t,len(T[t])-1])
    print(t,len(T[t]),'asked so far',len(J))
json.dump(T,open(W+'pick_test.json','w'));json.dump(J,open(W+'pick_jobs.json','w'))
rng.shuffle(J);z.writestr('ada_pick/jobs.json',json.dumps([{k:j[k] for k in('id','part','answer','pick','open')} if j['part']=='practice' else {**{k:j[k] for k in('id','part','pick','open')},'answer':'?'} for j in J]));z.write('tools/pick_run.py','ada_pick/run.py');z.close();print(len(J),os.path.getsize('/workspace/ada_pick.zip')//10**6,'MB');print(J[0]['pick']);print(J[0]['open'])
