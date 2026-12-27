import sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/workspace/work/cv.py').read().split("if __name__")[0])
import cv2,glob,os,json,random,zipfile
from ada.pointer import outlined,PartNamer,PROMPT,NAMES,WORDS
from ada.rag_writer import NUM_CTX
from tools.score_detections import checked_images,kinds_labels
D=None;rng=random.Random(0);J=[];z=zipfile.ZipFile('/workspace/ada_fast.zip','w',zipfile.ZIP_STORED)
names="\n".join("- "+n for n in NAMES.values())
CFG=dict(num_ctx=NUM_CTX,words=WORDS,prompt=PROMPT,system="You name electronic parts in photos from an electronics workbench. Look only at the thing inside the red box. Choose one:\n"+names+"\nAnswer with exactly one line from the list and nothing else.",short="What is inside the red box?")
def add(part,im,box,p,truth,ref):
    i=f'{len(J):04d}'
    for s in(448,280):z.writestr(f'ada_fast/{s}/{i}.jpg',outlined(im,box,s))
    o=sorted(p,key=p.get,reverse=True)[:4];rng.shuffle(o)
    J.append(dict(id=i,part=part,own=p,truth=truth,ref=ref,four="Look only at the thing inside the red box. Which of these is it?\n"+"\n".join('- '+NAMES[k] for k in o)+"\nAnswer with exactly one line from the list and nothing else."))
Rr=np.load(W+'side.npz')['B DINOv2 eyes'];base=W+'t3all/all';un=set(p[te0]);n=0
U=np.flatnonzero(Rr.max(1)<.7);keep=set(rng.sample(U.tolist(),200))
for q in sorted(glob.glob(base+'/images/*')):
    st=os.path.splitext(os.path.basename(q))[0]
    if st not in un:continue
    im=cv2.imread(q);h,w=im.shape[:2]
    for f in map(str.split,open(f'{base}/labels/{st}.txt')):
        c,cx,cy,bw,bh=int(f[0]),*map(float,f[1:5])
        if c==16 or bw*w<6 or bh*h<6:continue
        assert pic[n]==st and Y[n]==c
        if n in keep:add('practice',im,[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],dict(zip(KINDS,Rr[n].tolist())),KINDS[c],['practice',n])
        n+=1
print('unsure on practice',len(U),'taken',len(J))
N=PartNamer('runs/p73/point.pt');T={}
for t,fo in(('v1','/workspace/up/bench_v1/data/bench_v1'),('v2','/workspace/up/bench_v2')):
    T[t]=[]
    for q in checked_images(fo):
        im=cv2.imread(q);h,w=im.shape[:2]
        for g_ in kinds_labels(q,KINDS,w,h):
            if g_['kind']=='ignore':continue
            x,y_,a,b=g_['box'];o=N.name(im,[x,y_,x+a,y_+b]);T[t].append(dict(kind=g_['kind'],own=o))
            if max(o.values())<.7:add('test',im,[x,y_,x+a,y_+b],o,'?',[t,len(T[t])-1])
    print(t,len(T[t]),'own right',sum(max(r['own'],key=r['own'].get)==r['kind'] for r in T[t]),'jobs',len(J))
json.dump(dict(tests=T,jobs=J),open(W+'fast_all.json','w'));z.writestr('ada_fast/jobs.json',json.dumps(dict(CFG,jobs=J)));z.write('tools/fast_run.py','ada_fast/run.py');z.close();print(os.path.getsize('/workspace/ada_fast.zip')//10**6,'MB')
