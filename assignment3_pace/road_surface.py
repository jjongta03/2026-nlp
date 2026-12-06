"""Camera-observed static terrain in a rolling, odometry-aligned metric map."""
import math
import cv2
import numpy as np


class RoadSurfaceMemory:
    def __init__(self,resolution=.2,size=320):
        self.res=resolution;self.size=size
        self.values=np.zeros((size,size),np.float32)
        self.stamps=np.full((size,size),-1e6,np.float32)
        self.origin=np.array([-size*resolution/2]*2,float)
        self.position=np.zeros(2);self.yaw=0.;self.travel=0.;self.field=None;self.width=None

    def predict(self,dx,dy,yaw):
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        self.position += [dx*c+dy*s,dy*c-dx*s]
        self.yaw+=yaw;self.travel+=math.hypot(dx,dy)
        index=(self.position-self.origin)/self.res
        shift=np.rint(index-self.size/2).astype(int)
        if max(abs(shift))>=48:
            for axis,amount in ((1,int(shift[0])),(0,int(shift[1]))):
                if not amount:continue
                self.values=np.roll(self.values,-amount,axis=axis)
                self.stamps=np.roll(self.stamps,-amount,axis=axis)
                part=[slice(None),slice(None)];part[axis]=slice(-amount,None) if amount>0 else slice(None,-amount)
                self.values[tuple(part)]=0.;self.stamps[tuple(part)]=-1e6
            self.origin+=shift*self.res
        self.field=None

    def world(self,x,y):
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        return self.position[0]+x*c+y*s,self.position[1]+y*c-x*s

    def observe(self,grass,valid,occluded,xs,ys):
        x=np.array([-18.,18.,18.,-18.]);y=np.array([4.2,4.2,36.2,36.2])
        wx,wy=self.world(x,y)
        lo=np.maximum(0,np.floor((np.array([wx.min(),wy.min()])-self.origin)/self.res).astype(int))
        hi=np.minimum(self.size,np.ceil((np.array([wx.max(),wy.max()])-self.origin)/self.res).astype(int)+1)
        if (hi<=lo).any():return
        xx=self.origin[0]+np.arange(lo[0],hi[0])*self.res-self.position[0]
        yy=self.origin[1]+np.arange(lo[1],hi[1])*self.res-self.position[1]
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        cx=xx[None,:]*c-yy[:,None]*s;cy=xx[None,:]*s+yy[:,None]*c-1.2
        mx=((cx-xs[0])/(xs[1]-xs[0])).astype(np.float32)
        my=((cy-ys[0])/(ys[1]-ys[0])).astype(np.float32)
        seen=cv2.remap(valid.astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
        blocked=cv2.remap(occluded.astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
        g=cv2.remap(grass.astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
        use=seen&~blocked&(cy>=3.)&(cy<=35.)
        tile=self.values[lo[1]:hi[1],lo[0]:hi[0]]
        age=self.stamps[lo[1]:hi[1],lo[0]:hi[0]]
        stale=age<self.travel-15.;tile[stale]=0.
        tile[use]=np.clip(tile[use]+np.where(g[use],-.4,.4),-1.,1.)
        age[use]=self.travel;self.field=None

    def sample(self,array,x,y,hull_frame=True):
        wx,wy=self.world(np.asarray(x),np.asarray(y)+(0. if hull_frame else 1.2))
        mx=((wx-self.origin[0])/self.res).astype(np.float32)
        my=((wy-self.origin[1])/self.res).astype(np.float32)
        return cv2.remap(array,mx.reshape(1,-1),my.reshape(1,-1),cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,borderValue=0).reshape(np.asarray(x).shape)

    def distance(self,x,y):
        if self.field is None:
            current=self.stamps>=self.travel-15.
            grass=current&(self.values<-.55);road=current&(self.values>.55)
            free=cv2.distanceTransform((~grass).astype(np.uint8),cv2.DIST_L2,5)*self.res
            outside=cv2.distanceTransform((~road).astype(np.uint8),cv2.DIST_L2,5)*self.res
            self.field=free-outside
        d=self.sample(self.field,x,y)
        stamp=self.sample(self.stamps,x,y)
        return d,stamp>=self.travel-15.

    def pose(self,half_width):
        xs=np.arange(-12.,12.01,.2);ys=np.arange(-3.,3.01,.4)
        xx,yy=np.meshgrid(xs,ys)
        values=self.sample(self.values,xx,yy,hull_frame=False)
        ages=self.sample(self.stamps,xx,yy,hull_frame=False)
        values=np.where(ages>=self.travel-15.,values,0.)
        centres=[];rows=[];widths=[]
        for i,y in enumerate(ys):
            edges=np.diff(np.r_[False,values[i]>.2,False].astype(np.int8))
            runs=list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))
            runs=[(a,b) for a,b in runs if (b-a)*.2>=2.5]
            if not runs:continue
            a,b=min(runs,key=lambda ab:max(0.,xs[ab[0]],-xs[ab[1]-1]))
            left=bool(a>0 and (values[i,max(0,a-3):a]<-.4).any())
            right=bool(b<len(xs) and (values[i,b:min(len(xs),b+3)]<-.4).any())
            l,r=xs[a]-.1,xs[b-1]+.1
            if left and right and 5.5<r-l<14.:
                centre=(l+r)/2;widths.append((r-l)/2)
            elif left:centre=l+(self.width or half_width)
            elif right:centre=r-(self.width or half_width)
            else:continue
            centres.append(centre);rows.append(float(y))
        if len(rows)<7 or np.ptp(rows)<2.5:return None
        p=np.polyfit(rows,centres,2)
        error=float(np.sqrt(np.mean((np.polyval(p,rows)-centres)**2)))
        if error>.25:return None
        y=-1.2
        for _ in range(5):
            x=float(np.polyval(p,y));slope=2*p[0]*y+p[1]
            y-=float(np.clip((x*slope+y+1.2)/max(.3,1+slope*slope+2*p[0]*x),-1.,1.))
            y=float(np.clip(y,-3.,2.))
        x=float(np.polyval(p,y));slope=float(2*p[0]*y+p[1])
        lateral=(-x+slope*(y+1.2))/math.hypot(1.,slope)
        if len(widths)>=5:
            width=float(np.median(widths))/math.hypot(1.,slope)
            if 3.4<width<5.4:self.width=width
        return lateral,math.atan(slope),p,error

    def _rollout(self,commands,speed,measured,margin=.60):
        count=len(commands);x=np.zeros(count);y=np.zeros(count);yaw=np.zeros(count)
        actuator=np.full(count,measured*.4/30)
        cost=np.zeros(count);worst=np.zeros(count);coverage=np.zeros(count)
        minimum=np.full(count,1e3);final=np.full(count,1e3);dt=.08;steps=10
        for step in range(steps):
            if step:actuator+=np.clip(commands*.4/30-actuator,-1.5*dt,1.5*dt)
            k=np.tan(actuator)/3.24;d=speed*dt;a=k*d;safe=np.where(abs(k)>1e-7,k,1.)
            dx=1.64*np.sin(a)+np.where(abs(k)>1e-7,(1-np.cos(a))/safe,0.)
            dy=np.where(abs(k)>1e-7,np.sin(a)/safe,d)+1.64*(np.cos(a)-1)
            x+=dx*np.cos(yaw)+dy*np.sin(yaw);y+=dy*np.cos(yaw)-dx*np.sin(yaw);yaw+=a
            points=[]
            for side,forward in [(0.,0.),(-1.1,1.6),(1.1,1.6),(-1.1,-1.64),(1.1,-1.64)]:
                points.append((x+side*np.cos(yaw)+forward*np.sin(yaw),y+forward*np.cos(yaw)-side*np.sin(yaw)))
            px=np.stack([p[0] for p in points]);py=np.stack([p[1] for p in points])
            clearance,known=self.distance(px,py)
            violation=np.where(known,np.maximum(0.,margin-clearance),0.)
            worst=np.maximum(worst,violation.max(axis=0));coverage+=known.mean(axis=0)/steps
            final=np.min(np.where(known,clearance,1e3),axis=0);minimum=np.minimum(minimum,final)
            cost+=1200.*np.sum(violation**2,axis=0)
        return cost,worst,coverage,minimum,final

    def guard(self,speed,measured,requested,target_speed,margin=.60):
        commands=np.unique(np.clip(np.r_[requested,requested+np.array([-12.,-6.,-3.,3.,6.,12.]),-30.,0.,30.],-30,30))
        cost,worst,coverage,minimum,final=self._rollout(commands,speed,measured,margin=margin)
        cost+=.02*(commands-requested)**2
        base=int(np.argmin(abs(commands-requested)));best=int(np.argmin(cost))
        active=bool(worst[base]>.025)
        steer=float(commands[best]) if active else float(requested)
        cap=float(target_speed);creep=False
        cx=np.array([0.,-1.1,1.1,-1.1,1.1]);cy=np.array([0.,1.6,1.6,-1.64,-1.64])
        now,known=self.distance(cx,cy)
        current=float(np.min(now[known])) if known.any() else None
        if active and worst[best]>.35:
            cap=min(cap,max(0.,speed*3.6*.5))
            if worst[best]>.60 or (current is not None and current<.25):cap=0.
        if active and speed<1.2 and current is not None and .05<current<margin and known.all() and target_speed>0.:
            _,creep_worst,cover,low,end=self._rollout(commands,1.,measured,margin=margin)
            safe=(cover>.85)&(low>=max(.10,current-.10))&(end>current+.01)
            if not safe.any() and current>.27:
                # A grid cell can remain at the same measured clearance for
                # the whole first metre. Permit slow progress only with all
                # tyre paths observed and a nondecreasing road margin.
                safe=(cover>.98)&(low>=current-.025)&(end>=current-.005)
            if not safe.any() and current >= .38 and target_speed > 0.:
                # At walking speed a wheel can first approach a cell boundary
                # before the rear wheels turn in. Check a longer, fully seen
                # escape and preserve a positive clearance for all four wheels.
                _, long_worst, observed, minimum, last = self._rollout(commands,2.,measured,margin=margin)
                safe = (observed > .98) & (minimum >= .27) & (last >= .32)
                if safe.any():
                    end, creep_worst = last, long_worst
                    target_speed = min(target_speed, 2.16)
            cap=0.
            if safe.any():
                choices=np.flatnonzero(safe)
                select=int(choices[np.argmax(end[choices]-.0002*(commands[choices]-requested)**2)])
                steer=float(commands[select]);cap=min(float(target_speed),3.6);creep=True
                worst[best]=creep_worst[select]
        return steer,cap,dict(active=active,requested_deg=float(requested),selected_deg=steer,
            original_violation_m=float(worst[base]),selected_violation_m=float(worst[best]),known_fraction=float(coverage[base]),
            current_clearance_m=current,creep_recovery=creep,margin_m=float(margin),horizon_s=.80)
