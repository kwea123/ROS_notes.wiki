3 ways to project points to image with distortion
```
t = time.time()
pts_2d = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, D)[0].squeeze()
time.time()-t
```

```
t = time.time()
x_ = points[:,0]/points[:,2]
y_ = points[:,1]/points[:,2]
r2 = x_**2+y_**2
f1 = (1+k1*r2+k2*r2**2+k3*r2**3)
f2 = x_*y_
x__ = x_*f1+2*p1*f2+p2*(r2+2*x_**2)
y__ = y_*f1+p1*(r2+2*y_**2)+2*p2*f2
u = K[0,0]*x__+K[0,2]
v = K[1,1]*y__+K[1,2]
pts_2d = np.stack([u,v],axis=-1)
time.time()-t
```

```
@jit('f4[:,:](f4[:,:], f4[:,:], f4[:])', nopython=True, parallel=True)
def pp(points, K, D):
    x_ = points[:,0]/points[:,2]
    y_ = points[:,1]/points[:,2]
    r2 = x_**2+y_**2
    f1 = (1+D[0]*r2+D[1]*r2**2+D[4]*r2**3)
    f2 = x_*y_
    x__ = x_*f1+2*D[2]*f2+D[3]*(r2+2*x_**2)
    y__ = y_*f1+D[2]*(r2+2*y_**2)+2*D[3]*f2
    u = K[0,0]*x__+K[0,2]
    v = K[1,1]*y__+K[1,2]
    pts_2d = np.stack((u,v),axis=-1).astype(np.float32)
    return pts_2d
```