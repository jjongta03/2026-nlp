"""Camera-observation tracking and time-budgeted lane selection, in metres/seconds."""
import math
import numpy as np


class MotionPlanner:
    def __init__(self):
        self.tracks = []
        self.next_id = 1
        self.active_id = None
        self.lane = 0
        self.cruise_offset = 0.
        self.target = 0.
        self.offset = 0.
        self.start_offset = 0.
        self.elapsed = 0.
        self.duration = 1.
        self.corner_sign = 0
        self.corner_vote = 0.
        self.corner_exit = 0.
        self.info = {}
        self.speed = 10.
        self.corrected_motion=True

    def duration_for(self, distance):
        # Quintic lane shift: peak acceleration=5.774*distance/T**2.
        acceleration=min(2.8,max(.6,self.speed*self.speed*.09))
        return max(1.1, math.sqrt(5.774*abs(distance)/acceleration), 1.875*abs(distance)/2.2)

    @staticmethod
    def shape(t):
        t = np.clip(t, 0., 1.)
        return t*t*t*(10.+t*(-15.+6.*t))

    def reference(self, future=0.):
        return self.start_offset+(self.target-self.start_offset)*self.shape((self.elapsed+future)/self.duration)

    def set_target(self, target):
        if abs(target-self.target) > .12:
            self.start_offset = float(self.reference())
            self.target = float(target)
            self.duration = self.duration_for(target-self.start_offset)
            self.elapsed = 0.
        elif abs(target-self.target)>.015:
            self.target=float(target)

    @staticmethod
    def ego_motion(speed,steering,dt):
        """Body-origin displacement from public FORWARD speed, not rear speed.

        The wheelbase is3.24m and the rear axle lies1.64m behind the hull
        origin. Rotating that hull also translates its origin sideways.
        Returned x/y use the initial body axes; yaw is positive to the right.
        """
        k=math.tan(float(steering)*.4/30)/3.24
        distance=float(speed)*float(dt);yaw=k*distance
        if abs(k)<1e-8:return 0.,distance,yaw
        return (1.64*math.sin(yaw)+(1-math.cos(yaw))/k,
                math.sin(yaw)/k+1.64*(math.cos(yaw)-1),yaw)

    @staticmethod
    def rear_circle_target(x,y,circle):
        """Convert a hull reference circle into its rear-axle reference.

        Pure pursuit needs a rear-axle origin AND a rear-axle path. Using
        hull points with a hull origin creates a steady inward corner bias.
        """
        cx,cy=circle[:2];radius=math.hypot(x-cx,y-cy)
        if radius<=1.64:return None
        scale=math.sqrt(1-(1.64/radius)**2)
        return float(cx+(x-cx)*scale),float(cy+(y-cy)*scale)

    def frame_motion(self,speed,steering,dt):
        if self.corrected_motion:return self.ego_motion(speed,steering,dt)
        return 0.,speed*dt,math.tan(steering*.4/30)/3.24*speed*dt

    def track(self, observations, speed, steering, dt, road_heading):
        ego_x,ego_y,yaw=self.frame_motion(speed,steering,dt)
        c,s = math.cos(yaw),math.sin(yaw)
        for t in self.tracks:
            body=t.get('body_center_y') is not None
            y0=t['body_center_y'] if body else t['y']
            heading = float(road_heading(max(3.,y0)))
            side_speed=t.get('lateral_velocity',0.)
            px = t['x']+(t['velocity']*math.sin(heading)+side_speed*math.cos(heading))*dt-ego_x
            py = y0+1.2+(t['velocity']*math.cos(heading)-side_speed*math.sin(heading)-speed)*dt+(speed*dt-ego_y)
            t['x'],moved_y = px*c-py*s,px*s+py*c-1.2
            if body:
                t['body_center_y']=moved_y
                turn=float(road_heading(max(3.,y0+t['velocity']*dt)))-heading
                t['body_yaw']=float(t.get('body_yaw',heading))+turn-yaw
                a=t['body_yaw'];length=t.get('pose_length') or t['length'];width=t.get('pose_width') or t.get('physical_width',t['width'])
                t['y']=moved_y-.5*(length*abs(math.cos(a))+width*abs(math.sin(a)))
                t['body_pose_age']=t.get('body_pose_age',0.)+dt
            else:t['y']=moved_y
            t['age'] += dt
            t['missed'] += dt
        pairs=[]
        for i,o in enumerate(observations):
            # Unfitted tiny "windows" are commonly illuminated road paint.
            if o.get('material') == 'glass' and o['width'] < 1.2:
                continue
            for j,t in enumerate(self.tracks):
                dx,dy=abs(o['x']-t['x']),abs(o['y']-t['y'])
                ox,oy,ow,oh=o['box'];tx,ty,tw,th=t['box']
                # Horizontal clipping cannot justify keeping a formerly near
                # range forever after the entire visible body has receded.
                # A contradictory, vertically resolved far box establishes a
                # new observation; the old near track retains its short hold.
                if (o.get('range_censored') and o['kind']=='car' and t['y']<4.
                    and o['y']-t['y']>4. and oy>2 and oy+oh<175
                    and ((ox<=1 and tx<=1) or (ox+ow>=318 and tx+tw>=318))):continue
                intersection=max(0,min(ox+ow,tx+tw)-max(ox,tx))*max(0,min(oy+oh,ty+th)-max(oy,ty))
                same_edge=(ox<=1 and tx<=1) or (ox+ow>=318 and tx+tw>=318)
                contained=intersection/max(1,min(ow*oh,tw*th))
                # A fitted pose can jump when only an edge fragment remains.
                # Recent containment at the SAME image edge is stronger
                # evidence of identity than that ambiguous metric estimate.
                if same_edge and contained>.6 and t['missed']<1.5 and dx<4.5 and dy<6:
                    dx=min(dx,.5);dy=min(dy,.5)
                if o.get('range_censored'):
                    ox,oy,ow,oh=o['box'];tx,ty,tw,th=t['box']
                    intersection=max(0,min(ox+ow,tx+tw)-max(ox,tx))*max(0,min(oy+oh,ty+th)-max(oy,ty))
                    overlap=intersection/max(1,ow*oh+tw*th-intersection)
                    lateral_gate=max(2.,o['width']/2+t.get('physical_width',t['width'])/2+1.)
                    if overlap>.15 and t['y']<o['y']+2 and dx<lateral_gate:
                        dy=0.
                        dx=min(dx,.5)
                if o['kind']==t['kind'] and dx < 1.7 and dy < 2.5+.07*max(0,t['y']):
                    pairs.append((dx+dy/(1+.08*max(0,t['y'])),i,j))
        used_o,used_t=set(),set()
        for _,i,j in sorted(pairs):
            if i in used_o or j in used_t: continue
            used_o.add(i);used_t.add(j)
            o,t=observations[i],self.tracks[j]
            innovation=o['y']-t['y']
            if o.get('body_center_y') is not None and t.get('body_center_y') is not None:
                innovation=o['body_center_y']-t['body_center_y']
            lateral_innovation=o['x']-t['x']
            bx,by,bw,bh=o['box'];clipped=bx<=1 or bx+bw>=319
            tx,ty,tw,th=t['box']
            intersection=max(0,min(bx+bw,tx+tw)-max(bx,tx))*max(0,min(by+bh,ty+th)-max(by,ty))
            continuous_box=intersection/max(1,bw*bh+tw*th-intersection)>.35
            if not continuous_box:t['credible_body_pose']=False
            if not continuous_box:t['large_body_observed']=False
            credible=t.get('credible_body_pose',False)
            outlier=bool(o['kind']=='bike' and o.get('body_range') and clipped and credible and t['hits']>=8
                and math.hypot(lateral_innovation,innovation)>max(.65,.05*max(0.,t['y']))+6.*dt)
            if outlier:
                o=dict(o,range_censored=True,body_range=False,fitted=False)
            t['pose_rejected']=outlier
            t['pose_outlier_age']=t.get('pose_outlier_age',0.)+dt if outlier else 0.

            if not o.get('range_censored') and abs(lateral_innovation)<.5 and abs(innovation)<1.3 and t['hits']>=2:
                measured=float(np.clip(t.get('lateral_velocity',0.)+lateral_innovation/max(.02,dt)*math.cos(float(road_heading(max(3.,t['y'])))),-2.5,2.5))
                gain=1-math.exp(-dt/.45)
                t['lateral_velocity']=t.get('lateral_velocity',0.)+gain*(measured-t.get('lateral_velocity',0.))
                t['lateral_hits']=t.get('lateral_hits',0)+1 if abs(measured)>.2 else 0
            else:
                t['lateral_velocity']=t.get('lateral_velocity',0.)*math.exp(-dt/.5)
                t['lateral_hits']=0
            if not o.get('range_censored') and abs(innovation)<.8 and dt >= .02:
                measured=t['velocity']+innovation/dt
                upper=6. if t['kind']=='bike' else 3.
                t['velocity']=float(np.clip(.94*t['velocity']+.06*measured,0.,upper))
            if outlier:
                pass  # The body still exists; retain its ego-motion prediction.
            elif not o.get('range_censored'):
                t['x']=.35*t['x']+.65*o['x']
            else:
                # A clipped box constrains an interval, not a precise centre.
                # Keep prediction inside that interval; never drag an old
                # off-screen identity across the road on box overlap alone.
                bound=o['width']/2+t.get('physical_width',t['width'])+1.
                t['x']=float(np.clip(t['x'],o['x']-bound,o['x']+bound))
                # A resolved ground contact at the inner edge of a close,
                # side-clipped car contradicts a track drifting farther away.
                # Keep censoring for ordinary fragments, but do not hide a
                # currently visible body behind that wide prediction interval.
                if (o['kind']=='car' and o.get('appearance_confirmed',False)
                    and o.get('score',0.)>=.8 and bh>=40 and 2<by+bh<177
                    and t.get('body_pose_age',1e6)>.5
                    and abs(o['x'])<3. and t['x']*o['x']>0
                    and abs(t['x'])>abs(o['x'])+.6):
                    t['x']=.35*t['x']+.65*o['x']
            old_y=t['y']
            if not outlier:t['y']=min(t['y'],o['y']) if o.get('range_censored') else .3*t['y']+.7*o['y']
            if not outlier and o.get('body_center_y') is not None and o.get('body_range'):
                predicted=t.get('body_center_y')
                t['body_center_y']=float(o['body_center_y']) if predicted is None else .3*predicted+.7*o['body_center_y']
                t['body_yaw']=float(o['body_yaw']);t['pose_length']=o['pose_length'];t['pose_width']=o['pose_width']
                a=t['body_yaw']
                t['y']=t['body_center_y']-.5*(t['pose_length']*abs(math.cos(a))+t['pose_width']*abs(math.sin(a)))
                t['body_pose_age']=0.
            elif not outlier and t.get('body_center_y') is not None:
                t['body_center_y']+=t['y']-old_y
            if not outlier:t['width']=.7*t['width']+.3*o['width']
            if not o.get('range_censored'):
                t['physical_width']=.7*t.get('physical_width',t['width'])+.3*o.get('physical_width',o['width'])
                t['length']=max(t['length'],o.get('length',t['length']))
            t['missed']=0.;t['hits']+=1
            t['box']=o['box']
            t['range_censored']=bool(o.get('range_censored',False))
            if (o['kind']=='car' and not o.get('range_censored') and bx>2 and bx+bw<318
                and by>2 and by+bh<177 and o.get('length',0.)>=6.8 and o.get('physical_width',0.)>=2.35):
                t['large_body_observed']=True
            if 'score' in o:t['score']=o['score']
            t['fitted']=o.get('fitted',False)
            t['position_margin']=o.get('position_margin',0.)
            t['appearance_confirmed']=t.get('appearance_confirmed',False) or o.get('appearance_confirmed',False)
            if outlier:t['body_range']=False
            elif not o.get('range_censored'):t['body_range']=o.get('body_range',False)
            if o.get('body_range') and not clipped:t['credible_body_pose']=True
        for i,o in enumerate(observations):
            if i in used_o: continue
            if o.get('material') == 'glass' and o['width'] < 1.2: continue
            t=dict(o,id=self.next_id,age=0.,missed=0.,hits=1,
                   velocity=4.2 if o['kind']=='bike' else 1.67,
                   length=float(o.get('length',2.2 if o['kind']=='bike' else 8.)))
            bx,by,bw,bh=o['box']
            t['credible_body_pose']=bool(o.get('body_range') and bx>1 and bx+bw<319)
            t['large_body_observed']=bool(o['kind']=='car' and not o.get('range_censored') and bx>2 and bx+bw<318
                and by>2 and by+bh<177 and o.get('length',0.)>=6.8 and o.get('physical_width',0.)>=2.35)
            self.next_id+=1;self.tracks.append(t)
        observed=[t for t in self.tracks if t['missed']<.15]
        def unexplained_disappearance(t):
            if t['missed']<=1.5 or t['y']<=3 or abs(t['x'])>=.65*t['y']:
                return False
            return not any(0<q['y']<t['y'] and
                abs(q['x']-t['x']*q['y']/t['y'])<q['width']/2+.7 for q in observed)
        self.tracks=[t for t in self.tracks if
            t['y']+t['length'] > -6 and t['y'] < (115 if getattr(self,'race_mode',False) else 95) and
            t['missed'] < (7. if t['id']==self.active_id or (t['hits']>=3 and t['y']<10) else .45) and
            not unexplained_disappearance(t)]
        return [t for t in self.tracks if t['hits']>=3 or t['y']<6 or
                (t['y']<20 and t['width']>1.5)]

    def update(self, observations, speed, steering, dt, center, heading, curve,
               half_width, confidence, lane_visibility=None):
        self.elapsed += dt
        self.speed=speed
        self.offset=float(self.reference())
        tracks=self.track(observations,speed,steering,dt,heading)
        limit=max(.7,min(half_width,5.)-1.65)
        lane_center=min(limit,half_width*.47)
        sample_y=np.arange(4.,30.,1.)
        curvatures=np.asarray(curve(sample_y))
        near=float(np.median(curvatures[:9]))
        upcoming=float(np.median(curvatures[6:20]))
        bend=near if abs(near)>.012 else upcoming
        heading_change=float(heading(23.)-heading(5.))
        sign=int(np.sign(bend)) if abs(bend)>.012 and abs(heading_change)>.15 else 0
        if sign and confidence>.5:
            self.corner_vote=self.corner_vote+sign*dt if sign==int(np.sign(self.corner_vote)) else sign*dt
            if abs(self.corner_vote)>.24: self.corner_sign=sign
            self.corner_exit=0.
        else:
            self.corner_vote=0.
            self.corner_exit+=dt
            if self.corner_exit>.7: self.corner_sign=0

        def clearance(t):
            return t.get('physical_width',t['width'])/2+1.55+.15+t.get('position_margin',0.)+( .12 if t['kind']=='bike' else 0.)

        def normal_scale(y):
            return 1/max(.35,math.cos(float(heading(max(3.,y)))))

        def road_lateral(t):
            return (t['x']-float(center(max(3.,t['y']))))/normal_scale(t['y'])

        def blocked(offset, horizon=35.):
            return [t for t in tracks if t['y']+t['length']>-3.5 and t['y']<horizon and
                    abs(road_lateral(t)-offset)<clearance(t)]

        reason='keep_lane'
        if self.corner_sign:
            inside=self.corner_sign*lane_center
            inside_visible=lane_visibility is None or lane_visibility.get(self.corner_sign,0.)>=.05
            if inside_visible and not blocked(inside):
                self.lane=self.corner_sign;reason='corner_inside_clear'
            else:
                self.lane=-self.corner_sign
                reason='corner_outside_inside_occupied' if inside_visible else 'corner_outside_inside_unseen'
        nominal=self.lane*lane_center if self.corner_sign else self.cruise_offset
        active=next((t for t in self.tracks if t['id']==self.active_id),None)
        if active is not None and active['y']+active['length'] < -3.5:
            self.cruise_offset=self.target
            self.active_id=None;active=None
            nominal=self.lane*lane_center if self.corner_sign else self.cruise_offset
        if self.active_id is not None and active is None:
            self.cruise_offset=self.target
            self.active_id=None
            nominal=self.lane*lane_center if self.corner_sign else self.cruise_offset

        threats=[]
        corridor=self.target if active else nominal
        for t in tracks:
            if not .3<t['y']<50 or t['missed']>.4: continue
            lateral=road_lateral(t)
            if abs(lateral-corridor) >= clearance(t): continue
            gap=max(0.,t['y']-2.8)
            closing=max(.1,speed-max(0.,t['velocity']-.6))
            ttc=gap/closing if speed>.5 else float('inf')
            threats.append((ttc,t,gap,lateral))
        threats.sort(key=lambda r:r[0])
        nearest=threats[0] if threats else None
        speed_cap=100./3.6
        arrival=ttc=None
        maneuver_time=0.
        desired=self.target if active else nominal
        if active and self.corner_sign and nominal*self.target>=0 and not blocked(nominal):
            desired=nominal
        if nearest:
            ttc,t,gap,lateral=nearest
            arrival=gap/max(speed,.1)
            candidates=np.linspace(-limit,limit,61)
            feasible=[]
            # Opposite-side vehicles well beyond this pass get their own
            # later manoeuvre; requiring one offset to clear the whole view
            # would falsely declare an otherwise passable road blocked.
            nearby=[q for q in tracks if q['y']+q['length']>-3.5 and
                    q['y']<t['y']+max(4.,t['length']*.7) and
                    q['y']+q['length']>t['y']-5.]
            for offset in candidates:
                if all(abs(road_lateral(q)-offset)>=clearance(q) for q in nearby):
                    feasible.append(float(offset))
            if feasible:
                target=min(feasible,key=lambda off:abs(off-self.offset)+(3. if self.corner_sign else .22)*abs(off-nominal))
                if active and not blocked(self.target,min(40,t['y']+12)):
                    target=desired
                maneuver_time=self.duration_for(target-self.offset)+.35
                if ttc <= maneuver_time+.45:
                    desired=target;self.active_id=t['id'];active=t
                    reason='obstacle_ttc'
                    # If first seen too late, create the missing manoeuvre time by braking.
                    speed_cap=min(speed_cap,t['velocity']+gap/max(1.,maneuver_time+.2))
            else:
                occupied_left=any(road_lateral(q)<-.5 for q in nearby)
                occupied_right=any(road_lateral(q)>.5 for q in nearby)
                if occupied_left and occupied_right:
                    desired=self.offset
                actual_x=.5*math.tan(steering*.4/30)/3.24*(t['y']+1.2)**2
                if abs(t['x']-actual_x)/normal_scale(t['y'])>clearance(t)+.15:
                    reason='hold_clear_side'
                else:
                    reason='blocked_follow'
                    speed_cap=min(speed_cap,max(0.,t['velocity']+.8*(gap-4.-.7*speed)))
            # Immediate collision envelope uses ACTUAL steering, not the target lane.
            actual=.5*math.tan(steering*.4/30)/3.24*(t['y']+1.2)**2
            if abs(t['x']-actual)/normal_scale(t['y'])<clearance(t) and gap<max(2.,speed*.5):
                speed_cap=min(speed_cap,math.sqrt(max(0.,2*4.5*(gap-.8))))
        # Rear corners swing out during a lane change. Let a tracked vehicle
        # alongside the rear clear before adding a lateral manoeuvre.
        if abs(desired-self.offset)>.25:
            rear=[q for q in tracks if q['y']<-.5 and q['y']+q['length']>-4.5 and
                  abs(q['x'])<q.get('physical_width',q['width'])/2+1.55+
                  (.75 if q['kind']=='bike' else .45)+min(2.5,2.5*q['missed'])]
            if rear:
                desired=self.offset
                reason='rear_clearance_wait'
        if active and reason=='keep_lane': reason='passing_until_clear'
        self.set_target(float(np.clip(desired,-limit,limit)))
        if self.corner_sign and self.active_id is None:
            self.cruise_offset=nominal
        self.offset=float(self.reference())
        if active:
            active_gap=max(0.,active['y']-2.8)
            active_closing=max(.1,speed-max(0.,active['velocity']-.6))
            if ttc is None:
                ttc=active_gap/active_closing if speed>.5 else float('inf')
                arrival=active_gap/max(speed,.1)
                maneuver_time=max(0.,self.duration-self.elapsed)+.35
            if self.elapsed<self.duration:
                speed_cap=min(speed_cap,active['velocity']+active_gap/max(.6,self.duration-self.elapsed+.35))
        # A safe TARGET lane does not instantly move the real chassis there.
        # Apply the current swept footprint to every close, observed vehicle.
        for t in tracks:
            if not 0<t['y']<22 or t.get('missed',0.)>.4: continue
            actual=.5*math.tan(steering*.4/30)/3.24*(t['y']+1.2)**2
            body_width=t['width'] if t.get('fitted') and t['y']<6 else t.get('physical_width',t['width'])
            collision_width=body_width/2+1.55+t.get('position_margin',0.)+(.3 if t.get('fitted') and t['y']<6 else .12)
            if t['y']<3:collision_width+=.15
            if abs(t['x']-actual)/normal_scale(t['y'])>=collision_width: continue
            gap=max(0.,t['y']-2.8)
            remaining=max(.6,self.duration-self.elapsed+.35)
            object_speed=t.get('velocity',0.)
            if self.elapsed<self.duration and gap/max(.1,speed-object_speed+.6)<remaining:
                speed_cap=min(speed_cap,object_speed+gap/remaining)
            if gap<max(2.,speed*.45):
                speed_cap=min(speed_cap,math.sqrt(max(0.,2*4.5*(gap-.8))))
        self.info=dict(reason=reason,offset=self.offset,desired_offset=self.target,
            lane=self.lane,corner_sign=self.corner_sign,arrival_s=arrival,ttc_s=ttc,
            maneuver_time_s=maneuver_time,active_track=self.active_id,
            speed_cap_kmh=speed_cap*3.6,
            tracks=[dict(id=t['id'],x=t['x'],y=t['y'],width=t['width'],kind=t['kind'],
                         object_speed_kmh=t['velocity']*3.6,hits=t['hits'],missed=t['missed']) for t in tracks])
        return speed_cap
