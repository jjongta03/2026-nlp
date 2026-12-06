"""Camera centre paint distinguished from boundary paint by metric road clearance."""
import math
import cv2
import numpy as np



def row_runs(mask):
    """Return the half-open foreground intervals in each image row."""
    values = np.asarray(mask, dtype=bool)
    padded = np.pad(values, ((0, 0), (1, 1)), constant_values=False)
    rows, columns = np.nonzero(padded[:, 1:] != padded[:, :-1])
    result = [[] for _ in range(len(values))]
    for row, start, end in zip(rows[::2], columns[::2], columns[1::2]):
        result[row].append((start, end))
    return result


def centre_paint(paint,free,xs,ys,expected=None):
    cell=float(np.median(np.diff(ys)))
    columns=round(float(xs[-1]-xs[0])/cell)+1
    uniform=cv2.resize(free.astype(np.uint8),(columns,len(ys)),interpolation=cv2.INTER_NEAREST)
    distance=cv2.distanceTransform(np.pad(uniform,1),cv2.DIST_L2,5)[1:-1,1:-1]*cell
    distance=cv2.resize(distance,(len(xs),len(ys)),interpolation=cv2.INTER_LINEAR)
    interior=paint&(distance>1.5)
    row_y=[];row_x=[];clearances=[]
    dx=float(np.median(np.diff(xs)))
    intervals = row_runs(interior)
    for i,y in enumerate(ys):
        if not 3.5<y<65.:continue
        runs=[(a,b) for a,b in intervals[i] if .10<=(b-a)*dx<.85]
        if not runs:continue
        if len(runs)>1:
            if expected is None:continue
            a,b=min(runs,key=lambda ab:abs(float((xs[ab[0]]+xs[ab[1]-1])/2)-float(expected[i])))
            if abs(float((xs[a]+xs[b-1])/2)-float(expected[i]))>2.:continue
        else:a,b=runs[0]
        row_y.append(float(y));row_x.append(float((xs[a]+xs[b-1])/2))
        clearances.append(float(np.max(distance[i,a:b])))
    if len(row_y)<5 or np.ptp(row_y)<4.:return None,None
    widths=[v for v,y in zip(clearances,row_y) if y<=15. and v>=3.2]
    width=float(np.clip(np.percentile(widths,90),3.6,5.)) if len(widths)>=3 else None
    return (np.array(row_y),np.array(row_x)),width


def near_circle(y,x,prior=None):
    """Fit an observable local arc, without extrapolating a distant return leg."""
    use=(y<=12.)
    if use.sum()<8 or float(y[use].min())>6. or np.ptp(y[use])<4.:return None
    xx=np.asarray(x)[use];yy=np.asarray(y)[use]
    line=np.polyfit(yy,xx,1)
    if np.sqrt(np.mean((np.polyval(line,yy)-xx)**2))<.10:return None
    matrix=np.column_stack((xx,yy,np.ones(len(xx))))
    if np.linalg.cond(matrix)>1e4:return None
    a,b,c=np.linalg.lstsq(matrix,xx*xx+yy*yy,rcond=None)[0]
    cx,cy=a/2,b/2;r2=c+cx*cx+cy*cy
    if r2<=0:return None
    radius=float(np.sqrt(r2))
    if not 7.2<radius<120. or abs(cy)>=radius*.9:return None
    error=np.sqrt(np.mean((np.hypot(xx-cx,yy-cy)-radius)**2))
    if error>.18:return None
    sign=1. if np.median(xx-cx)>0 else -1.
    root=cx+sign*np.sqrt(max(0.,radius*radius-(3.-cy)**2))
    if prior is not None:
        if abs(root-float(np.polyval(prior,3.)))>1.:return None
        tangent=-(3.-cy)/(root-cx)
        if abs(np.arctan(tangent)-np.arctan(6*prior[0]+prior[1]))>.2:return None
    return np.array([cx,cy,radius,sign],dtype=float)


def circle_profile(circle,minimum_horizon=7.5):
    cx,cy,radius,sign=map(float,circle)
    if abs(cy)>=radius:return None
    horizon=min(60.,cy+radius-.4)
    if horizon<minimum_horizon:return None
    yy=np.arange(3.,horizon+.001,.25)
    xx=cx+sign*np.sqrt(np.maximum(.01,radius*radius-(yy-cy)**2))
    dx=sign*np.sqrt(radius*radius-cy*cy)
    x0=cx+dx;slope=cy/dx
    second=-(1+slope*slope)/dx
    return np.array([second/2,slope,x0]),yy,xx


def marking_pose(y,x,points):
    """Signed normal position and tangent of the nearest observed centre segment."""
    a=np.column_stack((x[:-1],y[:-1]));v=np.diff(np.column_stack((x,y)),axis=0)
    length2=np.maximum(np.sum(v*v,axis=1),1e-9)
    w=np.asarray(points)[:,None,:]-a[None,:,:]
    u=np.clip(np.sum(w*v[None,:,:],axis=2)/length2[None,:],0,1)
    d=w-u[:,:,None]*v[None,:,:]
    j=np.argmin(np.sum(d*d,axis=2),axis=1);row=np.arange(len(j))
    normal=np.column_stack((v[:,1],-v[:,0]))/np.sqrt(length2[:,None])
    lateral=np.sum(d[row,j]*normal[j],axis=1)
    angle=np.arctan2(v[j,0],v[j,1])
    return lateral,angle,np.sqrt(np.sum(d[row,j]**2,axis=1))


def boundary_circle(free,valid,occluded,xs,ys,prior,half_width):
    """Fresh near grass edges support a bend when dashed centre paint is lost.

    Never use an occlusion-filled edge as a measurement. A paired fit shares
    the circle centre across both boundaries; a single long observed arc may
    use the already measured physical road width.
    """
    points=[]
    for i,y in enumerate(ys):
        if not 3.<=y<=14.:continue
        row=free[i]>0;edges=np.diff(np.r_[False,row,False].astype(np.int8))
        runs=list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))
        expected=float(np.polyval(prior,y))
        runs=[ab for ab in runs if xs[ab[0]]-1.<expected<xs[ab[1]-1]+1.]
        if not runs:continue
        a,b=min(runs,key=lambda ab:abs((xs[ab[0]]+xs[ab[1]-1])/2-expected))
        for j,side,seen in ((a,-1,a>0 and valid[i,a-1]),(b-1,1,b<len(xs) and valid[i,b])):
            if seen and not occluded[i,max(0,j-2):min(len(xs),j+3)].any():
                points.append((float(xs[j]),float(y),side))
    if len(points)<12:return None,None
    p=np.asarray(points);x,y,side=p.T
    candidates=[]
    if min(np.sum(side<0),np.sum(side>0))>=4 and np.ptp(y)>=4.:
        matrix=np.column_stack((2*x,2*y,np.ones(len(x)),side))
        if np.linalg.cond(matrix)<1e4:
            cx,cy,c,d=np.linalg.lstsq(matrix,x*x+y*y,rcond=None)[0]
            outer=c+cx*cx+cy*cy+abs(d);inner=outer-2*abs(d)
            if inner>0:
                radius=(np.sqrt(outer)+np.sqrt(inner))/2
                width=(np.sqrt(outer)-np.sqrt(inner))/2
                if 3.6<=width<=5. and abs(width-half_width)<.45:
                    candidates.append((cx,cy,radius,float(np.sign(d)),width,p,True))
    for label in (-1,1):
        use=side==label;px=x[use];py=y[use]
        if use.sum()<10 or np.ptp(py)<4.:continue
        matrix=np.column_stack((2*px,2*py,np.ones(len(px))))
        if np.linalg.cond(matrix)>1e4:continue
        cx,cy,c=np.linalg.lstsq(matrix,px*px+py*py,rcond=None)[0]
        r2=c+cx*cx+cy*cy
        if r2<=0:continue
        branch=float(np.sign(np.median(px-cx)))
        radius=np.sqrt(r2)-label*branch*half_width
        candidates.append((cx,cy,radius,branch,half_width,p[use],False))
    accepted=[]
    for cx,cy,radius,branch,width,observed,paired in candidates:
        if not 7.2<radius<35. or not branch or abs(3.-cy)>=radius:continue
        qx,qy,qs=observed.T
        residual=np.hypot(qx-cx,qy-cy)-(radius+qs*branch*width)
        rms=float(np.sqrt(np.mean(residual*residual)))
        if rms>.12:continue
        dx=branch*np.sqrt(radius*radius-(3.-cy)**2)
        root=cx+dx;slope=-(3.-cy)/dx
        if abs(root-float(np.polyval(prior,3.)))>.75:continue
        if abs(np.arctan(slope)-np.arctan(6*prior[0]+prior[1]))>.15:continue
        accepted.append((0 if paired else 1,rms,np.array([cx,cy,radius,branch]),width))
    if not accepted:return None,None
    _,_,circle,width=min(accepted,key=lambda a:(a[0],a[1]))
    return circle,float(width)
