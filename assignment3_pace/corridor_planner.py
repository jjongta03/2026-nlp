"""Short-horizon camera-based passing trajectories in road coordinates."""
import math
import numpy as np
from lane_planner import LanePlanner


class RoadCorridorPlanner(LanePlanner):
    whole_road=True
    BRAKING=9.

    def __init__(self):
        super().__init__(race_mode=True)
        self.path=None
        self.base_state=None
        self.last_goal=None

    def reference(self,future=0.):
        if self.path is None:return super().reference(future)
        return np.interp(np.asarray(future)*max(4.,self.speed),*self.path)

    def update(self,observations,speed,steering,dt,center,heading,curve,half_width,
               confidence,lane_visibility=None,visible_horizon=60.,pose_reliable=True,
               trusted_markings=None,ego_pose=None):
        self.path=None
        if self.base_state:
            self.target,self.offset,self.changing=self.base_state
        baseline=super().update(observations,speed,steering,dt,center,heading,curve,
            half_width,confidence,lane_visibility,visible_horizon,pose_reliable,trusted_markings,ego_pose)
        self.base_state=self.target,self.offset,self.changing
        if confidence<.5 or not pose_reliable:return baseline
        side={t['id']:t['road_lateral_m'] for t in self.info['tracks']}
        actors=[t for t in self.tracks if t['id'] in side and t['missed']<.65 and
                t['y']+t['length']>-4 and t['y']<min(65.,visible_horizon) and abs(side[t['id']])<half_width+1.]
        if not actors:
            self.last_goal=None
            return baseline
        bound=half_width-self.TYRE_HALF_WIDTH-.22
        s=np.arange(0.,min(60.,max(16.,visible_horizon))+.51,.75)
        y=np.arange(-5.,max(12.,visible_horizon)+.01,.6);x=np.asarray(center(y))
        arc=np.r_[0.,np.cumsum(np.hypot(np.diff(x),np.diff(y)))];arc-=arc[np.argmin(x*x+(y+1.2)**2)]
        k=np.asarray(curve(np.maximum(3.,np.interp(s,arc,y))))
        start=self.ego_lateral
        angle=ego_pose[1] if ego_pose is not None else float(heading(3.))
        slope=float(np.clip(-math.tan(angle),-.4,.4))
        ends=np.unique(np.clip([start,-bound,-bound*.65,-bound*.32,0.,bound*.32,bound*.65,bound,self.target],-bound,bound))
        ends,run=np.meshgrid(ends,[9.,14.,20.,28.]);ends=ends.ravel();run=run.ravel()
        u=np.minimum(1.,s[None,:]/run[:,None])
        # Cubic Hermite connects the measured lateral heading to an aligned
        # destination. Penalize steering demand and do not leave the road.
        shape=u*u*(3.-2.*u)
        offsets=start+(ends[:,None]-start)*shape+slope*run[:,None]*u*(1.-u)**2
        derivative=np.gradient(offsets,s,axis=1);second=np.gradient(derivative,s,axis=1)
        curvature=np.abs(k[None,:]/np.maximum(.5,1.-k[None,:]*offsets)+second/(1.+derivative**2)**1.5)
        edge=np.abs(offsets)+1.38/np.sqrt(1.+derivative**2)+2.45*np.abs(derivative)/np.sqrt(1.+derivative**2)
        feasible=(edge<=max(half_width-.10,abs(start)+1.45+2.45*abs(slope))+.03)
        # During the first few metres the actual heading is still measured;
        # budget steering authority before selecting a faster trajectory.
        feasible &= (curvature<=.148)|(s[None,:]<2.)
        cy=np.interp(s,arc,y);cx=np.interp(s,arc,x)
        tangent=np.unwrap(np.arctan2(np.gradient(cx),np.gradient(cy)))
        ex=cx+offsets*np.cos(tangent);ey=cy-offsets*np.sin(tangent)+1.2
        decay=np.maximum(0.,1.-s/6.)
        ex-=ex[:,:1]*decay;ey-=ey[:,:1]*decay
        yaw=np.arctan2(np.gradient(ex,axis=1),np.gradient(ey,axis=1))
        obstacles=[]
        for t in actors:
            posed=t.get('body_center_y') is not None and t.get('body_pose_age',1.)<.4
            dep=t['body_center_y'] if posed else t['y']
            i=np.argmin((x-t['x'])**2+(y-dep)**2)
            length=t['pose_length'] if posed else t['length']
            rear=arc[i]-(length/2 if posed else self.rear_overhang(t))
            if rear+length < -3.:continue
            obstacles.append((t,side[t['id']],rear,length))
        # Keep the last clear passing side while a long body overlaps our rear.
        # Front-camera tracks can jump outwards when only a clipped side is visible.
        for track, lateral, rear, length in obstacles:
            direction = int(np.sign(start - lateral))
            separation = direction * (start - lateral)
            if (length < 6.4 or track['hits'] < 4 or track['missed'] > .36
                    or separation < 1.9 or direction * track['x'] > -1.4
                    or not -length - 3. < track['y'] < 5.0):
                continue
            hold_offset = min(bound, max(0., direction * start - 0.32))
            closing = max(2., speed - track['velocity'])
            cover = max(0., (track['y'] + length + 3.3) / closing) * max(4., speed)
            clearance = direction * offsets >= hold_offset - .05
            feasible &= clearance | (s[None, :] > min(26., cover))
        bendcap=np.min(np.sqrt(12./np.maximum(.002,curvature)+2*8.*np.maximum(0.,s-2.)),axis=1)
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        best=None
        for pace in (100./3.6,22.,17.,12.,8.,5.):
            # Account for initial speed and bounded acceleration during entry.
            speeds=np.minimum(pace,np.sqrt(np.maximum(4.,speed**2+2*5.*s)))
            times=np.cumsum(np.r_[0.,np.diff(s)*2/np.maximum(.5,speeds[1:]+speeds[:-1])])
            free=feasible.copy()
            for t,lateral,rear,length in obstacles:
                advance=t['velocity']*times
                overlap=(s+2.7>=rear+advance)&(s-2.55<=rear+length+advance)
                vlat=t.get('lateral_velocity',0.) if t.get('lateral_hits',0)>=3 else 0.
                predicted=lateral+np.clip(vlat*np.minimum(times,1.0),-.8,.8)
                half=t.get('physical_width',t['width'])/2+.24+1.46+np.minimum(.68,2.4*abs(derivative))
                conflict=overlap[None,:]&(abs(offsets-predicted[None,:])<=half)
                if -2.<t['y']<18.:
                    posed=t.get('body_center_y') is not None and t.get('body_pose_age',1.)<.4
                    angle=t['body_yaw'] if posed else float(heading(max(3.,t['y'])))
                    hl=length/2;hw=t.get('physical_width',t['width'])/2
                    oy=t['body_center_y'] if posed else t['y']-self.rear_overhang(t)+hl*abs(math.cos(angle))
                    # Near a vehicle, compare the two footprints in the
                    # camera frame. A fitted road normal is unreliable when
                    # an adjacent body hides the paint under the ego chassis.
                    dx=t['x']+advance*math.sin(angle)+vlat*np.minimum(times,1.)-ex
                    dy=oy+1.2+advance*math.cos(angle)-ey
                    cc, ss = cos_yaw, sin_yaw
                    xx=dx*cc-dy*ss;yy=dx*ss+dy*cc
                    ca=np.abs(np.cos(angle-yaw));sa=np.abs(np.sin(angle-yaw))
                    reserve=.23 if posed else .38
                    intersect=(abs(xx)<1.48+reserve+hw*ca+hl*sa)&(abs(yy)<2.65+reserve+hl*ca+hw*sa)
                    intersect &= (abs(dx*math.cos(angle)-dy*math.sin(angle))<hw+reserve+1.48*ca+2.65*sa)
                    intersect &= (abs(dx*math.sin(angle)+dy*math.cos(angle))<hl+reserve+2.65*ca+1.48*sa)
                    conflict=np.where((s<16.)&(times<1.05),intersect,conflict)
                free &= ~conflict
            idx=np.argmax(~free,axis=1);distance=np.where(free.all(axis=1),s[-1]+2.,s[idx])
            cap=np.minimum(np.minimum(pace,bendcap),np.sqrt(2*self.BRAKING*np.maximum(0.,distance-2.5)))
            hold=0. if self.last_goal is None else np.minimum(2.,abs(ends-self.last_goal))*.45
            score=cap+.25*np.minimum(32.,distance)-.16*abs(ends-start)-hold
            j=int(np.argmax(score))
            if best is None or score[j]>best[0]:best=(score[j],j,cap[j],distance[j])
        _,j,cap,free=best
        if free<5. or cap<2.:
            # No constant-speed pass currently clears the lead. Begin the
            # lateral manoeuvre while matching the lead's speed, giving it
            # time to open a gap. Replan at the next camera frame.
            ahead=sorted((o for o in obstacles if .2<o[2]<16. and
                        abs(o[1]-start)<self.TYRE_HALF_WIDTH+o[0].get('physical_width',o[0]['width'])*.5+.35
                        and o[0]['hits']>=3 and o[0]['missed']<=.12),key=lambda o:o[2])
            if not ahead:return baseline
            lead,lead_lat,rear,length=ahead[0]
            clear=[]
            for dest in (-bound,bound):
                if abs(dest-lead_lat)<self.TYRE_HALF_WIDTH+lead.get('physical_width',lead['width'])*.5+.25:continue
                direction=1 if dest>0 else -1
                if lane_visibility is not None and lane_visibility.get(direction,0.)<.09:continue
                if any(t['id']!=lead['id'] and back+body_len>-3.5 and back<max(17.,rear+length+5.)
                       and min(start,dest)-t.get('physical_width',t['width'])*.5-1.5<lat<
                           max(start,dest)+t.get('physical_width',t['width'])*.5+1.5
                       for t,lat,back,body_len in obstacles):continue
                clear.append(dest)
            if not clear:return baseline
            goal=max(clear,key=lambda dest:abs(dest-lead_lat)-.12*abs(dest-start))
            change_distance=max(7.,abs(goal-start)*3.0)
            phase=np.clip(s/change_distance,0.,1.)
            path=start+(goal-start)*phase**2*(3.-2.*phase)
            self.path=s,path;self.offset=start;self.target=goal
            self.last_goal=goal;self.changing=True
            cap=self.following_cap(rear-2.65,lead['velocity'])
            # Search over creeping speeds using the swept outlines of the car
            # and the visible lead. Release the following cap only when the
            # requested turn clears both bodies during the acceleration.
            if speed < 2.0 and abs(lead['x']) > 2.75 and abs(goal-lead_lat) > abs(start-lead_lat):
                dt_roll = .08
                horizon = np.arange(dt_roll, 1.85, dt_roll)
                side_sign = float(np.sign(goal - start))
                for demand in (6., 4., 2.5):
                    if demand <= cap:
                        break
                    v = np.minimum(demand, speed + 3.8*horizon) if demand >= speed else np.maximum(demand, speed - 5.*horizon)
                    dist = np.cumsum(v*dt_roll)
                    xx = np.interp(dist, s, cx + path*np.cos(tangent))
                    yy = np.interp(dist, s, cy - path*np.sin(tangent))
                    xx -= (cx[0] + path[0]*np.cos(tangent[0]))
                    yy -= (cy[0] - path[0]*np.sin(tangent[0]))
                    # Allow steering lag on the way to the open side.
                    xx -= side_sign*np.minimum(.35, .10*dist)
                    yaw_ego = np.arctan2(np.gradient(xx),np.gradient(yy))
                    clear_sweep = True
                    for track, _, _, body in obstacles:
                        if track['y'] > 25.:
                            continue
                        posed = track.get('body_center_y') is not None and track.get('body_pose_age',1.) < .4
                        ha = track['body_yaw'] if posed else float(heading(max(3.,track['y'])))
                        hw = track.get('physical_width',track['width'])/2
                        hl = body/2
                        oy = track['body_center_y'] if posed else track['y']-self.rear_overhang(track)+hl*abs(math.cos(ha))
                        dx = track['x']+track['velocity']*horizon*math.sin(ha)-xx
                        dy = oy+1.2+track['velocity']*horizon*math.cos(ha)-yy
                        ca,sa = abs(np.cos(ha-yaw_ego)),abs(np.sin(ha-yaw_ego))
                        conflict = (abs(dx*np.cos(yaw_ego)-dy*np.sin(yaw_ego)) < 1.47+.32+hw*ca+hl*sa)
                        conflict &= (abs(dx*np.sin(yaw_ego)+dy*np.cos(yaw_ego)) < 2.65+.32+hw*sa+hl*ca)
                        conflict &= (abs(dx*math.cos(ha)-dy*math.sin(ha)) < hw+.32+1.47*ca+2.65*sa)
                        conflict &= (abs(dx*math.sin(ha)+dy*math.cos(ha)) < hl+.32+1.47*sa+2.65*ca)
                        if np.any(conflict):
                            clear_sweep = False
                            break
                    if clear_sweep:
                        cap = demand
                        break
            for limit in self.info['speed_limits']:
                if limit['reason']=='cut_in_braking':cap=min(cap,limit['speed_kmh']/3.6)
            self.info.update(reason='follow_while_passing',desired_offset=goal,
                lane_change=True,speed_cap_kmh=cap*3.6)
            return min(cap,100./3.6)
        self.path=s,offsets[j];self.offset=start;self.target=float(ends[j]);self.last_goal=self.target
        self.changing=abs(start-self.target)>.4
        for l in self.info['speed_limits']:
            if l['reason']=='cut_in_braking':cap=min(cap,l['speed_kmh']/3.6)
        self.info.update(reason='sampled_pass',desired_offset=self.target,free_path_m=float(free),
                         lane_change=self.changing,speed_cap_kmh=float(cap*3.6))
        return float(cap)


class LaneCentrePassingPlanner(LanePlanner):
    """Use lane-centred passing targets when each lane has tracking clearance."""
    whole_road = True
    BRAKING = 11.
    wide_lane = True


class LowLightPassingPlanner(LanePlanner):
    """Lane-centred passes with additional braking and steering reserves."""
    whole_road = True
    low_light = True
