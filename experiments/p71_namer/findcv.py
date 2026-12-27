import sys,io,contextlib,time;sys.path.insert(0,'/workspace/work')
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/workspace/work/livecv.py').read().rsplit("if __name__",1)[0]);del DX,DZ,LX,N
import finder as fd
from ada.zoom import keep_from_crop
I=json.load(open(W+'ff.json'));un=set(r['st'] for r in R);rs=np.random.RandomState(0);aib=sorted({i['st'] for i in I if i['src']=='aib'});use=set(rs.choice(aib,70,replace=False));t0=time.time();OUT={}
def key(n):return [[q['box'][0],q['box'][1],q['box'][0]+q['box'][2],q['box'][1]+q['box'][3]] for q in KEY[n] if q['kind']!='ignore']
det=[[ (s,0,tuple(b)) for s,k,b in r['boxes']] for r in R]
def recall(B,ns,m):
    """m boxes per picture on average, best first over all pictures"""
    al=sorted((b[0] for n in ns for b in B[n]),reverse=True);c=al[min(len(al)-1,int(m*len(ns)))] if al else 0;h=t=0
    for n in ns:
        G=key(n);t+=len(G);h+=sum(any(b[0]>=c and iou(b[2],q)>=.5 for b in B[n]) for q in G)
    return h,t
fin=[[] for _ in R];done=[]
for fi,f in enumerate(F):
    tr=[i for i in I if (i['src']=='own' and not(i['st'] in un and grp(i['st']) in f) and not grp(i['st']) in f) or i['st'] in use]
    net=fd.train(tr,epochs=8,lr=1e-3,log=lambda e,l:print(fi,e,round(l,3),round(time.time()-t0),flush=True))
    ns=[n for n,r in enumerate(R) if grp(r['st']) in f]
    for n in ns:
        o=[]
        for it in (i for i in I if i['src']=='own' and i['st']==R[n]['st']):
            b=fd.find(net,np.load(W+'ff/'+it['f']),it);h,w=it['size'];o+=[q for q in b if it['j']==0 or keep_from_crop(q[2],it['crop'],w,h)]
        fin[n]=merge(o)
    done+=ns;json.dump(fin,open(W+'fin.json','w'))
    for m in(8,13,20,30):print('fold',fi,'boxes per picture',m,'detector %d/%d'%recall(det,done,m),'finder %d/%d'%recall(fin,done,m),flush=True)
print('ALLDONE')
