import csv,cv2,json,collections,time
from ada.pointer import PartNamer,combine,kind_of
from tools.score_detections import checked_images,kinds_labels
from tools.score_name_test import KINDS
n=PartNamer('runs/p73/point.pt');A={r[0]:kind_of(r[2]) for r in csv.reader(open('experiments/p67_name/answers.csv')) if r[1]=='context'}
rows=collections.defaultdict(list)
for r in csv.DictReader(open('experiments/p67_name/list.csv')):
    if r['part']=='point':rows[r['frame']].append(r)
out={};S_=collections.defaultdict(lambda:[0,0])
for t,f in(('v1','/workspace/up/bench_v1/data/bench_v1'),('v2','/workspace/up/bench_v2')):
    C={w:[0,0,0,collections.defaultdict(lambda:[0,0]),collections.defaultdict(lambda:[0,0])] for w in(('own','qwen') if t=='v2' else ('own',))};tm=[]
    for p in checked_images(f):
        im=cv2.imread(p);h,w=im.shape[:2];fr=p.split('/')[-1]
        for g in kinds_labels(p,KINDS,w,h):
            if g['kind']=='ignore':continue
            x,y,a,b=g['box'];bx=[x,y,x+a,y+b];t0=time.time();o=n.name(im,bx);tm.append(time.time()-t0)
            for way in C:
                q=None
                if way=='qwen':q=A[min(rows[fr],key=lambda r:sum(abs(float(r[c])-v) for c,v in zip(('x0','y0','x1','y1'),bx)))['id']]
                best=combine(o,q);m_=max(o,key=o.get);su=o[m_]>=.7 and best[0]==m_;S_[(t,way,su)][0]+=best[0]==g['kind'];S_[(t,way,su)][1]+=1;z=C[way];z[0]+=1;ok=best[0]==g['kind'];z[1]+=ok;z[2]+=g['kind'] in best[:2]
                for d,k in((z[3],g['kind']),(z[4],fr[:3])):d[k][0]+=ok;d[k][1]+=1
    for way,z in C.items():
        print(t,way,z[0],z[1],round(100*z[1]/z[0],1),'two',z[2],round(100*z[2]/z[0],1),dict(z[3]),dict(z[4]));out[t+' '+way]={'parts':z[0],'right':z[1],'two':z[2],'kinds':z[3],'clips':z[4]}
    print('   sure / guess',{k[1:]:v for k,v in S_.items() if k[0]==t})
    if t=='v1' and C['own'][1]/C['own'][0]<=.678:print('v1 not better, v2 not opened');break
    print('ms per look',round(1000*sum(tm)/len(tm)))
json.dump(out,open('experiments/p67_name/p73.json','w'),indent=1)
