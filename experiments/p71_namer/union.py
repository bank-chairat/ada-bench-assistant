import sys,io,contextlib;sys.path.insert(0,'/workspace/work')
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/workspace/work/livecv.py').read().rsplit("if __name__",1)[0])
fin=json.load(open(W+'fin.json'));ns=[n for n in range(len(R)) if fin[n]];print('pictures',len(ns))
t=d=f=u=loose=0;nb=0;new=collections.Counter();allk=collections.Counter()
for n in ns:
    db=[b for _,_,b in R[n]['boxes']];fb=[b[2] for b in sorted(fin[n],reverse=True)[:25]];nb+=len(fb)
    for q in KEY[n]:
        if q['kind']=='ignore':continue
        x,y0,a,b=q['box'];Q=[x,y0,x+a,y0+b];i=max((iou(b,Q) for b in db),default=0)>=.5;v=max((iou(b,Q) for b in fb),default=0);j=v>=.5;t+=1;d+=i;f+=j;u+=i or j;loose+=v>=.3;allk[q['kind']]+=1;new[q['kind']]+=j and not i
print('parts',t,'detector',d,'finder',f,'either',u,'| finder overlap 0.3:',loose,'| finder boxes per picture',nb/len(ns));print({k:(v,allk[k]) for k,v in new.items() if v})
