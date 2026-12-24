# layflat.py: lays a tifxyz surface strip flat locally, so that an ink net sees letters at their true height and slant; and brings the maps back to the mesh's own grid.
#   layflat.py IN OUT [ROW0 ROW1]   IN/{x,y,z}.tif -> OUT/{x,y,z}.tif on the flat grid, OUT/flat.npz (y, x: the flat place of every mesh point), and what was left of the distortion before and after
#   layflat.py --test               a surface of known shape: spacing 1.3 and a slant up to 40 degrees must come out
# A mesh whose rows are one height each is drawn pressed and slanted where the sheet is buckled. From the mesh P(r, c), a point every STEP voxels: the wanted steps, smoothed (sy x sx points): along a row |du|, across the rows |du x dv| / |du|,
# slant along the row (du . dv) / |du|. The flat place (y, x) of a mesh point is the least-squares solution of dx/dc = |du|, dx/dr = slant, dy/dr = across, dy/dc = 0 (two Poisson equations by cosine transforms).
# Measured with Reader V5 on known letters (PHerc. 0332, 4.8 um), correlation with the undistorted map: rows 1.3 apart and slant to 40 degrees .871, the same laid flat .958, an undistorted mesh laid flat .967. It cannot mend a wrong sheet.
import numpy as np,cv2
from scipy.fft import dctn,idctn
from scipy.ndimage import map_coordinates as mc
def blur(a,sy,sx): return cv2.GaussianBlur(a.astype(np.float32),(0,0),sigmaX=sx,sigmaY=sy,borderType=cv2.BORDER_REPLICATE)
def steps(z,ok,s=5,sy=12,sx=25):
    H,W=ok.shape; w=blur(ok,2,2); Q=np.stack([blur(np.where(ok,z[...,i],0),2,2) for i in range(3)],-1)/np.maximum(w,1e-3)[...,None]; h=s//2; a=np.zeros((H,W),bool); dv=np.zeros((H,W,3),np.float32); du=dv.copy()
    dv[h:h+H-s]=(Q[s:]-Q[:-s])/s/20; du[:,h:h+W-s]=(Q[:,s:]-Q[:,:-s])/s/20; a[h:h+H-s,h:h+W-s]=True; a[h:h+H-s]&=ok[s:]&ok[:-s]; a[:,h:h+W-s]&=ok[:,s:]&ok[:,:-s]
    lu=np.linalg.norm(du,axis=-1); lv=np.linalg.norm(dv,axis=-1); a&=(lu>.3)&(lu<2)&(lv<4); d=(du*dv).sum(-1)/np.maximum(lu,1e-3); return a,lu,np.sqrt(np.maximum(lv**2-d**2,0)),d
def smooth(a,q,rest,sy,sx):   # unknown places fall back to the mean
    m=float(q[a].mean()) if a.any() else rest; n=blur(a,sy,sx); v=blur(np.where(a,q-m,0),sy,sx)/np.maximum(n,.15); return m+v
def poisson(gr,gc):   # f with df/dr ~ gr (between rows), df/dc ~ gc
    H,W=gr.shape; a=(gr[1:]+gr[:-1])/2; b=(gc[:,1:]+gc[:,:-1])/2; D=np.zeros((H,W)); D[:-1]+=a; D[1:]-=a; D[:,:-1]+=b; D[:,1:]-=b; t=dctn(D,type=2,norm='ortho'); k=2*np.cos(np.pi*np.arange(H)/H)[:,None]+2*np.cos(np.pi*np.arange(W)/W)[None]-4; k[0,0]=1; t/=k; t[0,0]=0; return idctn(t,type=2,norm='ortho')
def coords(z,ok,sy=12,sx=25):
    a,lu,ac,sl=steps(z,ok); lu,ac,sl=(smooth(a,q,r,sy,sx) for q,r in ((lu,1.),(ac,1.),(sl,0.))); x=poisson(sl,lu); y=poisson(ac,np.zeros_like(ac)); return (y-y.min()).astype(np.float32),(x-x.min()).astype(np.float32)
def invert(y,x):   # the mesh place (r, c) of every point of the flat grid, by Newton's steps
    H,W=y.shape; N,M=int(np.ceil(y.max()))+1,int(np.ceil(x.max()))+1; Y,X=np.meshgrid(np.arange(N,dtype=np.float32),np.arange(M,dtype=np.float32),indexing='ij'); yr,yc=np.gradient(y); xr,xc=np.gradient(x)
    my=y.mean(1); r=np.interp(Y,np.maximum.accumulate(my),np.arange(H)).astype(np.float32); c=(X-x.mean()+0)/max((x[:,-1]-x[:,0]).mean()/(W-1),1e-3)+(W-1)/2; c=c.astype(np.float32); rm=lambda f,r,c:cv2.remap(f.astype(np.float32),c,r,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    for i in range(25):
        cr,cc=np.clip(r,0,H-1),np.clip(c,0,W-1); a,b,d,e=(rm(f,cr,cc) for f in (yr,yc,xr,xc)); ey=Y-rm(y,cr,cc)-a*(r-cr)-b*(c-cc); ex=X-rm(x,cr,cc)-d*(r-cr)-e*(c-cc); D=a*e-b*d; D=np.where(np.abs(D)<.1,.1,D); dr=np.clip((e*ey-b*ex)/D,-20,20); dc=np.clip((a*ex-d*ey)/D,-20,20); r=r+dr; c=c+dc; q=(r>-3)&(r<H+2)&(c>-3)&(c<W+2)
        if i>2 and not ((np.abs(dr)+np.abs(dc)>.002)&q).any(): break
    bad=np.hypot(ey,ex)>.3; return r,c,bad,(yr*xc-yc*xr)
def flatten(z,ok,sy=12,sx=25):
    y,x=coords(z,ok,sy,sx); r,c,bad,J=invert(y,x); H,W=ok.shape; ins=(r>=0)&(r<=H-1)&(c>=0)&(c<=W-1)&~bad; rm=lambda f:cv2.remap(f.astype(np.float32),c.astype(np.float32),r.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    w=rm(ok); k=ins&(w>.999); q=np.stack([rm(np.where(ok,z[...,i],0)) for i in range(3)],-1); return np.where(k[...,None],q,-1).astype(np.float32),k,y,x,dict(newton_bad=float(bad[(r>=0)&(r<=H-1)&(c>=0)&(c<=W-1)].mean()),fold=float((J<=.05).mean()))
def back(v,y,x,up,H,W,mode=cv2.INTER_LINEAR):   # v on the flat grid (up pixels a step) -> the mesh's grid (up pixels a step)
    g=lambda f:cv2.remap(f,*np.meshgrid(((np.arange(W*up)+.5)/up-.5).astype(np.float32),((np.arange(H*up)+.5)/up-.5).astype(np.float32)),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); return cv2.remap(v,(g(x)+.5)*up-.5,(g(y)+.5)*up-.5,mode)
def measure(z,ok,sy=12,sx=25):   # what is left: the smoothed spacings and slant
    a,lu,ac,sl=steps(z,ok); n=blur(a,sy,sx); f=lambda q:blur(np.where(a,q,0),sy,sx)/np.maximum(n,1e-3); k=a&(n>.2); u,c,s=f(lu)[k],f(ac)[k],f(sl)[k]; t=np.degrees(np.arctan2(s,c)); p=lambda q:' '.join('%.2f'%v for v in np.percentile(q,[5,50,95])); return 'across rows mean %.3f (5 50 95 %%: %s) | along rows %.3f (%s) | slant degrees 5 50 95 %%: %s, beyond 10: %.2f, 20: %.2f'%(c.mean(),p(c),u.mean(),p(u),p(t),(np.abs(t)>10).mean(),(np.abs(t)>20).mean())
def selftest():   # a rolled, gently waving sheet (true lengths known), sampled on a pressed and slanted grid
    H,W=500,900; r,c=np.meshgrid(np.arange(H,dtype=np.float64),np.arange(W,dtype=np.float64),indexing='ij'); s=1.3*r; u=c+40*np.sin(2*np.pi*r/400); R=300.
    z=np.stack([s,R*np.cos(u/R),R*np.sin(u/R)],-1)*20+1e4; z=z.astype(np.float32); ok=np.ones((H,W),bool); ok[200:215,300:420]=False; z[~ok]=-1; f,k,y,x,i=flatten(z,ok); e=slice(40,-40)
    def left(z,ok): a,lu,ac,sl=steps(z,ok); a=a[e,e]; return [float(np.abs(q[e,e][a]-w).mean()) for q,w in ((lu,1),(ac,1),(sl,0))]
    b,a=left(z,ok),left(f,k); print('mean error along, across, slant: before %.3f %.3f %.3f, after %.3f %.3f %.3f'%(*b,*a),i)
    m=(np.sin(r/9)*np.sin(c/11)).astype(np.float32); up=5; yy,xx=np.meshgrid(np.arange(f.shape[0]*up),np.arange(f.shape[1]*up),indexing='ij'); rr,cc,_,_=invert(y,x); g=lambda q:cv2.remap(q.astype(np.float32),((xx+.5)/up-.5).astype(np.float32),((yy+.5)/up-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    v=cv2.remap(m,g(cc),g(rr),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); w=back(v,y,x,up,H,W)[2::up,2::up]; d=float(np.abs(w-m)[e,e].max()); print('a map to the flat grid and back: largest difference %.3f'%d); good=a[1]<.03 and a[2]<.05 and a[0]<.03 and i['fold']==0 and i['newton_bad']==0 and d<.05; print('ok' if good else 'FAILED'); return 0 if good else 1
if __name__=='__main__':
    import sys,os,tifffile
    if sys.argv[1:]==['--test']: sys.exit(selftest())
    if len(sys.argv) not in (3,5): sys.exit('layflat.py IN OUT [ROW0 ROW1] | --test')
    I,O=sys.argv[1:3]; q=slice(*map(int,sys.argv[3:5])) if len(sys.argv)==5 else slice(None); z=np.stack([tifffile.imread(f'{I}/{c}.tif')[q] for c in 'zyx'],-1).astype(np.float32); ok=(z>0).all(-1); f,k,y,x,i=flatten(z,ok); os.makedirs(O,exist_ok=True)
    for n,c in enumerate('zyx'): tifffile.imwrite(f'{O}/{c}.tif',f[...,n])
    np.savez(f'{O}/flat.npz',y=y,x=x,row0=q.start or 0,mesh_shape=ok.shape); print(z.shape[:2],'->',f.shape[:2],i); print('before',measure(z,ok)); print('after ',measure(f,k))
