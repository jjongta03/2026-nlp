"""Fit public vehicle-part dimensions to a camera bounding rectangle.

The fit uses RGB-derived boxes only. No simulator state is read at runtime.
Coordinates are metres from the camera, x right / y forward, yaw rightwards.
"""
import math
from functools import lru_cache
import numpy as np


DIMENSIONS = {
    'glass':(1.95,4.6,1.8), 'car_tail':(1.95,4.6,1.8), 'delivery':(.75,1.9,1.35),
    'sport':(.8,2.1,1.15), 'tail':(.8,2.1,1.15), 'sedan':(1.8,4.4,1.45),
    'suv':(1.95,4.6,1.8), 'truck':(2.35,6.8,3.1),
    'bus':(2.5,9.,3.2), 'trailer':(2.5,12.,3.8),
    'full_sport':(.8,2.1,1.15), 'full_delivery':(.75,1.9,1.35),
}


@lru_cache(maxsize=2048)
def _fit_vehicle_cached(box, material, road_heading=0.):
    if material not in DIMENSIONS:
        return None
    x,y,w,h=box
    W,L,H=DIMENSIONS[material]
    if material=='car_tail':
        bw,bl,by,z0,z1=.82*W,.014*L,-.493*L,.30*H,.39*H
    elif material=='glass':
        bw,bl,by,z0,z1=.8*W,.5*L,-.04*L,.56*H,.88*H
    elif material=='delivery':
        bw,bl,by,z0,z1=.95*W,.8*L,0.,.23*H,H
    elif material=='tail':
        bw,bl,by,z0,z1=.3*W,.025*L,-.47*L,.27*H,.37*H
    elif material=='sport':
        bw,bl,by,z0,z1=.65*W,.7*L,0.,.23*H,.63*H
    else:
        bw,bl,by,z0,z1=W,L,0.,.18*H,H
    local=np.array([(a*bw/2,b*bl/2+by,z) for a in (-1,1) for b in (-1,1) for z in (z0,z1)],dtype=float)
    if material.startswith('full_'):
        # Public motorcycle mesh dimensions. A full detector box includes
        # tyres and handlebars as well as the coloured tank/cargo box.
        parts=[(0,0,.23,.38,.7,.18),(0,.12,.43,.65,.26,.2),
               (0,-.15,.45,.55,.3,.10),(0,.31,.62,.95,.035,.06),
               (0,.30,.52,.18,.05,.15),(0,.39,.46,.3,.04,.12),
               (0,-.47,.27,.3,.025,.10)]
        parts += ([(0,-.30,.55,.9,.32,.45),(0,-.30,.94,.94,.34,.06)]
                  if material=='full_delivery' else [(0,.30,.63,.6,.16,.37)])
        points=[]
        for px,py,pz,pw,pl,ph in parts:
            points.extend(((px+a*pw/2)*W,(py+b*pl/2)*L,(pz+c*ph)*H)
                          for a in (-1,1) for b in (-1,1) for c in (0,1))
        for axle in (-.33,.33):
            points.extend((side*.12*W,axle*L+math.sin(theta)*.23*H,
                           (.23+math.cos(theta)*.23)*H)
                          for side in (-1,1) for theta in np.linspace(0,2*math.pi,12,endpoint=False))
        local=np.asarray(points)
    focal=160/math.tan(math.radians(40))
    si,co=math.sin(math.radians(8)),math.cos(math.radians(8))
    target=np.array([x,y,x+w,y+h],float)
    right_clip=x+w>=319
    left_clip=x<=1

    def evaluate(depths,headings):
        depths,headings=np.broadcast_arrays(depths,headings)
        depth=depths.reshape(-1,1)
        heading=headings.reshape(-1,1)
        px=np.cos(heading)*local[:,0]+np.sin(heading)*local[:,1]
        py=depth-np.sin(heading)*local[:,0]+np.cos(heading)*local[:,1]
        pz=1.5-local[:,2]
        den=np.maximum(.12,py*co+pz*si)
        vv=90+focal*(pz*co-py*si)/den
        xx=np.zeros_like(depth)
        for _ in range(3):
            uu=160+focal*(px+xx)/den
            low=uu.argmin(axis=1);high=uu.argmax(axis=1);rows=np.arange(len(low))
            if right_clip and not left_clip:
                delta=target[0]-uu[rows,low]
                derivative=focal/den[rows,low]
            elif left_clip and not right_clip:
                delta=target[2]-uu[rows,high]
                derivative=focal/den[rows,high]
            else:
                delta=(target[0]+target[2]-uu[rows,low]-uu[rows,high])/2
                derivative=focal*(1/den[rows,low]+1/den[rows,high])/2
            xx+= (delta/derivative)[:,None]
        uu=160+focal*(px+xx)/den
        bounds=np.column_stack((np.clip(uu.min(1),0,320),np.clip(vv.min(1),0,180),
                                np.clip(uu.max(1),0,320),np.clip(vv.max(1),0,180)))
        norm=np.array([max(8,w),max(8,h),max(8,w),max(8,h)],float)
        errors=(((bounds-target)/norm)**2).sum(1)
        errors+=.025*(heading[:,0]-road_heading)**2
        errors+=.2*(np.any(py*co+pz*si<.1,axis=1))
        index=int(errors.argmin())
        return float(errors[index]),float(xx[index,0]),float(depth[index,0]),float(heading[index,0])

    initial=max(1.,focal*(H if material.startswith('full_') else z1-z0)/max(4,h)+L*.2)
    ys=np.linspace(max(.8,initial*.35),min(100.,initial*1.8+L/2),20)
    hs=np.linspace(road_heading-.8,road_heading+.8,17)
    dd,hh=np.meshgrid(ys,hs)
    best=evaluate(dd,hh)
    dy=(ys[-1]-ys[0])/19;dh=.1
    for _ in range(2):
        ys=np.linspace(max(.6,best[2]-dy),best[2]+dy,11)
        hs=np.linspace(best[3]-dh,best[3]+dh,11)
        dd,hh=np.meshgrid(ys,hs)
        candidate=evaluate(dd,hh)
        if candidate[0]<best[0]:
            best=candidate
        dy*=.22;dh*=.22
    error,cx,cy,yaw=best
    if error>.25:
        return None
    projected_length=L*abs(math.cos(yaw))+W*abs(math.sin(yaw))
    return dict(x=cx,center_y=cy,y=max(.35,cy-projected_length/2),projected_length=projected_length,
                width=W*abs(math.cos(yaw))+L*abs(math.sin(yaw)),
                physical_width=W,length=L,yaw=yaw,fit_error=error)


def fit_vehicle(box,material,road_heading=0.):
    result=_fit_vehicle_cached(tuple(box),material,float(road_heading))
    return result.copy() if result is not None else None
