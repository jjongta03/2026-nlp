"""Temporal road-pose fitting using camera measurements and ego odometry."""
import math
import numpy as np


class RoadMemory:
    """Previously seen centre paint, transported under the camera by odometry."""
    def __init__(self):
        self.points=np.empty((0,2))

    def predict(self,dx,dy,yaw):
        if not len(self.points):return
        x=self.points[:,0]-dx;y=self.points[:,1]+1.2-dy
        c,s=math.cos(yaw),math.sin(yaw)
        self.points=np.column_stack((x*c-y*s,x*s+y*c-1.2))
        use=(self.points[:,1]>-8.)&(self.points[:,1]<10.)&(abs(self.points[:,0])<14.)
        self.points=self.points[use]

    def observe(self,markings,confidence):
        if markings is None or confidence<.5:return
        y,x=map(np.asarray,markings);use=(y>=3.5)&(y<=7.)
        if use.sum()<3:return
        fresh=np.column_stack((x[use],y[use]))
        if len(self.points)>=8:
            old=self.points[(self.points[:,1]>=0.)&(self.points[:,1]<=7.)]
            if len(old)>=6 and np.ptp(old[:,1])>2.:
                p=np.polyfit(old[:,1],old[:,0],2)
                normal=np.hypot(1.,2*p[0]*fresh[:,1]+p[1])
                fresh=fresh[abs(fresh[:,0]-np.polyval(p,fresh[:,1]))/normal<.9]
        if not len(fresh):return
        if len(self.points):
            distance=np.min(np.sum((fresh[:,None,:]-self.points[None,:,:])**2,axis=2),axis=1)
            fresh=fresh[distance>.12**2]
        self.points=np.vstack((self.points,fresh))[-350:]

    def local(self):
        use=(self.points[:,1]>=-5.)&(self.points[:,1]<=3.)
        p=self.points[use]
        if len(p)<7 or np.ptp(p[:,1])<3.:return None
        coef=np.polyfit(p[:,1],p[:,0],2)
        error=float(np.sqrt(np.mean((np.polyval(coef,p[:,1])-p[:,0])**2)))
        if error>.18:return None
        y=-1.2
        for _ in range(5):
            x=float(np.polyval(coef,y));slope=float(2*coef[0]*y+coef[1])
            y-=float(np.clip((x*slope+y+1.2)/max(.3,1+slope*slope+2*coef[0]*x),-1.,1.))
            y=float(np.clip(y,-4.,2.))
        x=float(np.polyval(coef,y));slope=float(2*coef[0]*y+coef[1])
        lateral=(-x+slope*(y+1.2))/math.hypot(1.,slope)
        return lateral,math.atan(slope),coef,error


class CornerLine:
    """Position within the selected lane, without making a lane decision."""
    def __init__(self):
        self.bias=0.
        self.phase='centre'
        self.sign=0
        self.entry_sign=0
        self.entry_remaining=0.
        self.entry_peak=0.

    def update(self,curve,heading,width,lane,speed,dt,confidence,changing,body_half=1.24,near_observed=True):
        ys=np.arange(4.,32.,2.)
        ks=np.asarray(curve(ys))+np.zeros_like(ys)
        regions=[i for i in range(len(ks)-2) if (ks[i:i+3]>.025).all() or (ks[i:i+3]<-.025).all()]
        j=regions[0] if regions else int(np.argmax(abs(ks)))
        near=float(np.median(ks[:3]));dominant=int(np.argmax(abs(ks)))
        if ys[dominant]>=10. and abs(ks[dominant])>1.6*max(.015,abs(near)):j=dominant
        peak=float(ks[j]);near=float(np.median(ks[:3]))
        sign=int(np.sign(peak))
        turn=abs(float(heading(min(32.,ys[j]+10.)))-float(heading(3.)))
        eligible=confidence>=.55 and not changing and abs(peak)>.025 and turn>.25
        goal=0.;self.phase='centre'
        # Leave room for the yawed body, estimation error and the shared line.
        available=max(0.,width/2-body_half-.30)
        amplitude=min(.25,available)
        self.entry_remaining=max(0.,self.entry_remaining-speed*dt)
        arrived=near_observed and self.entry_sign*near>0 and abs(near)>=.75*self.entry_peak
        if changing or arrived:self.entry_remaining=0.
        if eligible and ys[j]>=10. and abs(near)<.7*abs(peak):
            self.entry_sign=sign;self.entry_peak=abs(peak)
            self.entry_remaining=max(4.,min(16.,float(ys[j])-2.))
        if self.entry_remaining>0. and not changing and confidence>=.2 and amplitude>.03:
            self.phase='entry';goal=-self.entry_sign*amplitude
        self.sign=self.entry_sign if self.entry_remaining>0 else (sign if eligible else 0)
        rate=.35 if not changing else .7
        self.bias+=float(np.clip(goal-self.bias,-rate*dt,rate*dt))
        if changing:self.phase='lane_change'
        return self.bias


def observed_bend(markings,fallback_curve,fallback_heading):
    if markings is None:return fallback_curve,fallback_heading
    my,mx=markings;ys=[];ks=[];hs=[]
    for y in np.arange(6.,39.,4.):
        use=abs(my-y)<=4.5
        if use.sum()<7 or np.ptp(my[use])<4.:continue
        p=np.polyfit(my[use],mx[use],2)
        if np.sqrt(np.mean((np.polyval(p,my[use])-mx[use])**2))>.18:continue
        slope=2*p[0]*y+p[1];k=2*p[0]/(1+slope*slope)**1.5
        if abs(k)>.14:continue
        ys.append(y);ks.append(k);hs.append(math.atan(slope))
    if len(ys)<3:return fallback_curve,fallback_heading
    return lambda y:np.interp(y,ys,ks),lambda y:np.interp(y,ys,hs)


def body_normal_motion(steering,road_angle):
    k=math.tan(float(steering)*.4/30)/3.24
    return 1.64*k*math.cos(road_angle)-math.sin(road_angle)


def anchored_curve(y,x,prior,half_width):
    y=np.asarray(y,float);x=np.asarray(x,float)
    use=(y>=3.)&(y<=12.)
    if use.sum()<7 or np.ptp(y[use])<3.:return prior.copy(),True,0.
    yy=y[use];xx=x[use].copy()
    normal=np.hypot(1.,2*prior[0]*yy+prior[1])
    residual=(xx-np.polyval(prior,yy))/normal
    median=float(np.median(residual));mad=float(np.median(abs(residual-median)))
    mode=round(median/half_width)
    correction=0.
    if mode and abs(median-mode*half_width)<.9 and mad<.8:
        correction=mode*half_width;xx-=correction*normal
    # Pose beneath the camera is unobserved. Anchor it to the last locally
    # observed curve transformed by measured speed and steering, not a far row.
    ay=np.array([0.,1.,2.]);ax=np.polyval(prior,ay)
    coef=np.polyfit(np.r_[ay,yy],np.r_[ax,xx],2,w=np.r_[2.,1.5,.7,1/(yy+3.)])
    bad=bool(abs(2*coef[0]/(1+coef[1]**2)**1.5)>.16 or np.median(abs(np.polyval(coef,yy)-xx))>1.)
    return (prior.copy() if bad else coef),bad,correction


def curve_lateral(y,x,points):
    """Project each camera ground point onto its closest road segment."""
    a=np.column_stack((x[:-1],y[:-1]));v=np.diff(np.column_stack((x,y)),axis=0)
    length2=np.maximum(np.sum(v*v,axis=1),1e-9)
    w=np.asarray(points)[:,None,:]-a[None,:,:]
    u=np.clip(np.sum(w*v[None,:,:],axis=2)/length2[None,:],0,1)
    d=w-u[:,:,None]*v[None,:,:]
    j=np.argmin(np.sum(d*d,axis=2),axis=1);row=np.arange(len(j))
    normal=np.column_stack((v[:,1],-v[:,0]))/np.sqrt(length2[:,None])
    return np.sum(d[row,j]*normal[j],axis=1)


def offset_target(y,x,offsets,distance):
    """Follow a normal-offset curve by travelled distance, including depth."""
    slope=np.gradient(x,y,edge_order=2);n=1/np.hypot(1.,slope)
    px=x+offsets*n;py=y-offsets*slope*n
    arc=np.r_[0.,np.cumsum(np.hypot(np.diff(px),np.diff(py)))]
    near=np.flatnonzero(y<=3.);anchor=int(near[np.argmin(px[near]**2+py[near]**2)])
    goal=min(float(arc[-1]),float(arc[anchor])+max(0.,float(distance)))
    return float(np.interp(goal,arc,px)),float(np.interp(goal,arc,py)),arc,anchor


def wheel_edge_feedback(lateral,angle,width):
    extent=1.10*abs(math.cos(angle))+1.64*abs(math.sin(angle))
    margin=width-abs(lateral)-extent-.20
    if margin>=.30 or abs(lateral)<=width/2+.15:return 0.
    return -float(np.sign(lateral))*min(3.,12.*(.30-margin))
