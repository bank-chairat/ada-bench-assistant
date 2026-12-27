import cv2,json,numpy as np,sys
D='/workspace/up/aib/';T=json.load(open('turn.json'));TR={'0':lambda x,y,a,b:(x,y,a,b),'90':lambda x,y,a,b:(y,1-x,b,a),'270':lambda x,y,a,b:(1-y,x,b,a),'180':lambda x,y,a,b:(1-x,1-y,a,b)}
C=[(255,0,0),(0,128,255),(0,0,255),(255,0,255),(0,200,0),(0,255,255),(255,120,0)]
def draw(n,turn,S):
    im=cv2.imread(D+n+'.jpg');h,w=im.shape[:2];s=min(S/w,S*.75/h);v=cv2.resize(im,None,fx=s,fy=s,interpolation=3);H,W=v.shape[:2]
    for l in open(D+n+'.txt'):
        f=l.split();c=int(f[0]);x,y,a,b=TR[turn](*map(float,f[1:5]))
        cv2.rectangle(v,(int((x-a/2)*W),int((y-b/2)*H)),(int((x+a/2)*W),int((y+b/2)*H)),C[c] if c<7 else (60,60,60),1)
    t=np.full((int(S*.75),S,3),40,'uint8');t[:H,:W]=v;cv2.putText(t,n[:3]+' '+turn,(3,14),0,.5,(0,0,255),2);return t
def sheet(L,out,cols=6,S=320):
    R=[draw(n,t,S) for n,t in L]
    while len(R)%cols:R.append(R[0]*0)
    cv2.imwrite(out,np.vstack([np.hstack(R[i:i+cols]) for i in range(0,len(R),cols)]),[1,88])
if __name__=='__main__':
    A=[(n,v['turn']) for n,v in T.items() if v['turn']!='0'];print(len(A))
    for i in range(0,len(A),48):sheet(A[i:i+48],f'ts{i//48}.jpg')
    B=[(n,v['turn']) for n,v in T.items() if v['turn']=='0'];print(len(B))
    for i in range(0,len(B),48):sheet(B[i:i+48],f'tz{i//48}.jpg')
