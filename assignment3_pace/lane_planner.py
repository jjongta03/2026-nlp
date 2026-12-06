"""Discrete lane-centre planning with manoeuvre/cut-in-specific speed limits.

Only camera-derived observations and public ego motion enter this module.
MotionPlanner supplies the observation tracker and quintic reference helpers.
"""
import math
import numpy as np
from motion_planner import MotionPlanner
from road_pose import curve_lateral
from road_markings import marking_pose


class LanePlanner(MotionPlanner):
    wide_lane = False
    low_light = False
    EGO_HALF_WIDTH = 1.24
    # Include the full-steer tyre and the joint solver's small angle tolerance.
    TYRE_HALF_WIDTH = 1.59
    REACTION = .25
    BRAKING = 3.8
    MIN_TIME_GAIN = .15
    LANE_CHANGE_COST = .10
    FRONT_RANGE = 85.
    EARLY_CHANGE_BUFFER = .60
    MARKED_CHANGE_BUFFER = 2.20

    def __init__(self, race_mode=False):
        super().__init__()
        self.race_mode=bool(race_mode)
        if self.race_mode:self.FRONT_RANGE=110.
        self.shift_acceleration=7.5
        self.initialized = False
        self.changing = False
        self.source_lane = 1
        self.lane_age = 10.
        self.ego_lateral = 0.
        self.transition_active=False
        self.settled_time=0.
        self.preferred_lane=None
        self.preference_age=0.
        self.recovery_age=0.
        self.last_lane_change_age=1e6
        self.escape_active=False
        self.marked_tracks={}
        self.straight_overtake=False
        self.predict_merging_front=False

    def duration_for(self, distance):
        if self.race_mode and self.speed>=7.:
            acceleration=min(self.shift_acceleration,max(.7,self.speed*self.speed*.085))
            if self.low_light:
                return max(1.25,math.sqrt(5.774*abs(distance)/acceleration),1.875*abs(distance)/4.6)
            return max(0.95,math.sqrt(5.774*abs(distance)/acceleration),1.875*abs(distance)/6.)
        if self.straight_overtake and self.speed>=7.:
            # Respect steering authority at low speed; spend the available
            # lateral acceleration on a short merge at normal straight speed.
            acceleration=min(7.5,max(.7,self.speed*self.speed*.085))
            return max(1.25,math.sqrt(5.774*abs(distance)/acceleration),1.875*abs(distance)/4.6)
        return max(1., math.sqrt(5.774*abs(distance)/2.8), 1.875*abs(distance)/3.)

    @staticmethod
    def rear_overhang(t):
        if t.get('fitted') or t.get('body_range'):return 0.
        return .13*t['length'] if t['kind']=='car' else .1

    @classmethod
    def front_gap(cls,t):
        # A raw detector's lowest wheel pixel is ahead of the rear bumper.
        # Correct the public rear-wheel/body overhang, then the camera-to-ego
        # front offset (1.4m) and a small near-range allowance (0.2m).
        return t['y']-cls.rear_overhang(t)-1.6

    @classmethod
    def following_cap(cls, gap, object_speed):
        # Exact relative stopping-distance solution, including reaction travel.
        if gap<=.5:return 0.
        distance=max(0.,gap-1.2)
        reaction=cls.BRAKING*cls.REACTION
        relative=max(0.,object_speed-.8)+max(0.,math.sqrt(reaction*reaction+2*cls.BRAKING*distance)-reaction)
        # At a short gap, even a falsely high lead speed must leave enough
        # space to stop before a0.5m buffer if that lead is actually static.
        stopped=math.sqrt(reaction*reaction+2*cls.BRAKING*(gap-.5))-reaction
        blend=float(np.clip((gap-1.2)/2.,0.,1.))
        return (1-blend)*min(relative,stopped)+blend*relative

    def update(self, observations, speed, steering, dt, center, heading, curve,
               half_width, confidence, lane_visibility=None, visible_horizon=60.,pose_reliable=True,trusted_markings=None,ego_pose=None):
        self.speed=speed
        self.elapsed+=dt
        self.lane_age+=dt
        self.last_lane_change_age+=dt
        tracks=self.track(observations,speed,steering,dt,heading)
        recent=[t for t in tracks if t['missed']<.45]
        lane_center=min(half_width*.5,half_width-1.5)
        slope=math.tan(float(heading(3.)))
        second=float(curve(3.))*(1+slope*slope)**1.5
        slope0=slope-3*second
        centre0=float(center(3.))-3*slope+4.5*second
        self.ego_lateral=float(np.clip(-centre0/math.sqrt(1+slope0*slope0),-half_width-2,half_width+2))

        if ego_pose is not None:
            self.ego_lateral=float(ego_pose[0]);slope0=math.tan(float(ego_pose[1]))
        if self.race_mode:
            k=float(curve(3.))
            road_demand=speed*speed*abs(k/max(.35,1-k*self.ego_lateral))
            budget = 21. if self.wide_lane else 20.
            self.shift_acceleration=max(1.8,min(budget,budget+6.-road_demand))
            if self.low_light:self.shift_acceleration=max(1.8,min(10.,18.-road_demand))

        whole = getattr(self, 'whole_road', False)
        def projection_y(t):
            if t.get('body_center_y') is not None and t.get('body_pose_age',0.)<.7:
                return t['body_center_y']
            return t['y']

        points=[[t['x'],projection_y(t)] for t in tracks]
        lateral_positions={}
        if tracks and max(abs(float(curve(v))) for v in (4.,6.,8.))>.015:
            grid=np.arange(-3.,max(4.,min(90.,visible_horizon))+.001,.25)
            xx=np.asarray(center(grid))
            values=curve_lateral(grid,xx,points)
            lateral_positions={id(t):float(value) for t,value in zip(tracks,values) if t['y']>=0}
        marking_positions={}
        if tracks and trusted_markings is not None:
            my,mx=trusted_markings;ml,_,md=marking_pose(my,mx,points)
            marking_positions={id(t):float(v) for t,v,d in zip(tracks,ml,md) if my[0]-2.<projection_y(t)<my[-1]+3. and d<half_width+1.}
        direct_markings=marking_positions.copy()
        memories={}
        for t in tracks:
            previous=self.marked_tracks.get(t['id'])
            measured=direct_markings.get(id(t))
            if previous is not None:
                m=dict(previous);m['age']+=dt
                m['lateral']+=float(np.clip(t.get('lateral_velocity',0.),-2.5,2.5))*dt
                if measured is not None:
                    jump=abs(measured-m['lateral'])>max(.65,2.5*dt)
                    if jump:
                        stable=abs(measured-m.get('candidate',measured))<.35
                        m['proof']=m.get('proof',0.)+dt if stable else dt
                        m['candidate']=measured
                        if m['proof']>=.45:m.update(lateral=measured,age=0.,proof=0.)
                    else:m.update(lateral=.35*m['lateral']+.65*measured,age=0.,proof=0.)
                if m['age'] <= (5. if whole and t.get('range_censored') else 1.2):
                    memories[t['id']]=m;marking_positions[id(t)]=m['lateral']
                else:marking_positions.pop(id(t),None)
            elif measured is not None:
                memories[t['id']]=dict(lateral=measured,age=0.,proof=0.)
        self.marked_tracks=memories
        def lateral(t):
            if id(t) in marking_positions:return marking_positions[id(t)]
            if id(t) in lateral_positions:return lateral_positions[id(t)]
            return (t['x']-float(center(max(3.,projection_y(t)))))*math.cos(float(heading(max(3.,projection_y(t)))))

        def extent(t,yaw_error=None):
            angle=math.atan(slope0) if yaw_error is None else yaw_error
            width=self.EGO_HALF_WIDTH if yaw_error is None else self.TYRE_HALF_WIDTH
            ego_half=width*abs(math.cos(angle))+2.6*abs(math.sin(angle))
            return ego_half+t.get('physical_width',t['width'])/2+.14

        far_straight=(max(abs(float(curve(y))) for y in (4.,10.,20.,35.))<.012 and abs(float(heading(40.)-heading(3.)))<.2)
        merge_straight=(max(abs(float(curve(y))) for y in (4.,6.,8.,12.))<.012
            and abs(float(heading(20.)-heading(3.)))<.18)
        self.straight_overtake=bool(merge_straight and confidence>.55 and pose_reliable)
        front_range=min(self.FRONT_RANGE if self.race_mode or far_straight else 60.,visible_horizon+3.)

        def front(lane):
            return sorted([t for t in recent if .2<t['y']<front_range and
                abs(lateral(t)-(self.target if whole and self.initialized and lane==self.lane else lane*lane_center))<extent(t)],key=lambda t:t['y'])

        def merge_endpoint(lane):
            if whole and nearest and not lock_sign:
                clearance=self.TYRE_HALF_WIDTH+nearest.get('physical_width',nearest['width'])/2+.5
                endpoint=lateral(nearest)+lane*(clearance+nearest.get('position_margin',0.))
                return lane*float(np.clip(lane*endpoint,0.,lane_center))
            return lane*lane_center

        def change_conflicts(lane):
            destination=merge_endpoint(lane)
            duration=self.duration_for(destination-self.ego_lateral)+self.REACTION
            conflicts=[]
            for t in tracks:
                if t['missed']>1. and t['y']>3:continue
                in_lane=abs(lateral(t)-destination)<extent(t)
                vlat=t.get('lateral_velocity',0.)
                entering=(self.predict_merging_front and t.get('lateral_hits',0)>=3
                    and abs(vlat)>.5
                    and abs(lateral(t))-t.get('physical_width',t['width'])/2<.4
                    and (destination-lateral(t))*vlat>0
                    and abs(lateral(t)+vlat*duration-destination)<extent(t)+abs(vlat)*duration)
                if not in_lane and not entering and (not whole or t is nearest):continue
                rear_now=t['y']-self.rear_overhang(t)
                # Do not start yawing alongside a body that is still beside
                # the car. A forecast that assumes we first pass it is not
                # permission for the present front tyre to enter its lane.
                if in_lane and rear_now<1.6+speed*self.REACTION and rear_now+t['length']>-3.8:
                    conflicts.append(t);continue
                if in_lane and not local_straight and rear_now<2.2 and rear_now+t['length']>-4.2:
                    conflicts.append(t);continue
                closing=speed-t['velocity']
                # Only a longitudinally overlapping body DURING the merge
                # blocks it. A slower car already behind can be cleared first.
                for future in np.linspace(.15,duration,16):
                    ego_lat=self.ego_lateral+(destination-self.ego_lateral)*self.shape(future/max(.1,duration-self.REACTION))
                    obj_lat=lateral(t)+t.get('lateral_velocity',0.)*future
                    rear=t['y']-self.rear_overhang(t)-closing*future
                    phase=float(np.clip(future/max(.1,duration-self.REACTION),0.,1.))
                    lateral_speed=(destination-self.ego_lateral)*30.*phase**2*(1-phase)**2/max(.1,duration-self.REACTION)
                    projected=max(extent(t),extent(t,math.atan(lateral_speed/max(2.,speed))))
                    if abs(obj_lat-ego_lat)<projected+.1 and rear<2.2 and rear+t['length']>-4.2:
                        conflicts.append(t);break
            return conflicts

        # When the corner reverses or a bike enters the selected path, reassess
        # before crossing the marking. Once across it, use the normal braking guard.
        if whole and self.transition_active and self.source_lane!=self.lane and self.ego_lateral*self.source_lane>.7:
            incoming=any(t['hits']>=3 and -1.<t['y']<max(12.,speed*1.5)
                and abs(lateral(t)-self.target)<extent(t)+.3 for t in recent)
            origin_free=not any(-1.<t['y']<max(12.,speed*1.5)
                and abs(lateral(t)-self.source_lane*lane_center)<extent(t)+.15 for t in recent)
            if incoming and origin_free:
                self.lane=self.source_lane
                self.start_offset=self.offset=self.ego_lateral
                self.target=self.lane*lane_center
                self.duration=self.duration_for(self.target-self.start_offset)
                self.elapsed=self.settled_time=0.
        if not self.initialized:
            self.lane=-1 if self.ego_lateral<-.35 else 1
            if abs(self.ego_lateral)<.35:
                left,right=front(-1),front(1)
                if right and right[0]['y']<22 and (not left or left[0]['y']>right[0]['y']+8):self.lane=-1
            self.source_lane=self.lane
            self.start_offset=self.offset=self.ego_lateral
            self.target=self.lane*lane_center
            self.duration=self.duration_for(self.target-self.start_offset)
            initial_obstruction=next((t for t in recent if .2<t['y']<22. and
                abs(lateral(t)-self.ego_lateral)<self.TYRE_HALF_WIDTH+t.get('physical_width',t['width'])/2+.2),None)
            hold_path=whole and initial_obstruction is None
            if hold_path:
                self.target=self.ego_lateral
            elif whole:
                side=-1 if lateral(initial_obstruction)>self.ego_lateral else 1
                if not front(side):
                    self.lane=side
                    self.target=side*lane_center
                    self.duration=self.duration_for(self.target-self.start_offset)
            self.elapsed=self.duration if hold_path else 0.
            self.initialized=True
            self.lane_age=10. if hold_path else 0.
            self.transition_active=not hold_path

        self.offset=float(self.reference())
        reference_moving=self.elapsed<self.duration and abs(self.target-self.start_offset)>.3
        def body_alignment():
            angle=math.atan(slope0)
            error=self.ego_lateral-self.target
            half=self.EGO_HALF_WIDTH*abs(math.cos(angle))+2.6*abs(math.sin(angle))
            margin=lane_center-half-abs(error)-.12
            outward=max(0.,-speed*math.sin(angle)*float(np.sign(error)))
            return margin,margin>.06 and abs(angle)<.18 and margin>outward*.25

        local_straight=max(abs(float(curve(v))) for v in (4.,6.,8.))<.015
        committed_front=bool(local_straight and speed<5. and any(t['id']==self.active_id
            and .2<t['y']<8. and t['velocity']>.15 and self.front_gap(t)<3.5
            and abs(lateral(t)-self.ego_lateral)<extent(t)
            and abs(lateral(t)-self.target)>extent(t)+.1 for t in recent))
        if self.transition_active and not reference_moving:
            _,aligned=body_alignment()
            self.settled_time=self.settled_time+dt if aligned else 0.
            if self.settled_time>.18 or (self.elapsed>self.duration+3. and not committed_front):
                self.transition_active=False
        self.changing=reference_moving or self.transition_active
        recovering=False
        suspected=(not committed_front and not reference_moving and confidence>.7 and pose_reliable
            and self.last_lane_change_age<self.duration+1. and abs(self.ego_lateral)>1.2
            and abs(self.ego_lateral-self.target)>lane_center+.45)
        self.recovery_age=self.recovery_age+dt if suspected else 0.
        if self.recovery_age>=.36:
            nearest_lane=1 if self.ego_lateral>0 else -1
            if nearest_lane!=self.lane:
                self.lane=self.source_lane=nearest_lane
                self.start_offset=self.offset=self.ego_lateral
                self.target=self.lane*lane_center
                self.duration=self.duration_for(self.target-self.start_offset)
                self.elapsed=self.lane_age=0.
                self.transition_active=self.changing=True
                self.settled_time=0.
                recovering=True
        preferred_center=lane_center
        near_k=float(curve(3.))
        if not self.changing and self.lane*near_k>0 and abs(near_k)>.02:
            maximum_inside=1./abs(near_k)-8.05
            if maximum_inside>=self.EGO_HALF_WIDTH+.15:preferred_center=min(lane_center,maximum_inside)
        if not whole and abs(self.target-self.lane*preferred_center)>.015:
            # Road width changes adjust a centre, never select an arbitrary
            # collision-avoidance offset along the centre marking.
            self.target=self.lane*preferred_center

        preview_y=np.arange(5.,max(7.,min(self.FRONT_RANGE if self.race_mode else 90.,visible_horizon))+1.)
        ks=np.asarray(curve(preview_y))
        local_bend=float(np.median(curve(np.array([4.,6.,8.,10.]))))
        local_corner_sign=int(np.sign(local_bend)) if abs(local_bend)>.008 else 0
        sign=0
        for i in range(max(0,len(ks)-3)):
            region=ks[i:i+4]
            if ((region>.012).all() or (region<-.012).all()) and (np.abs(region)<.14).all():
                y=float(preview_y[i])
                if abs(float(heading(min(preview_y[-1],y+25.))-heading(max(3.,y-5.))))>.15:
                    sign=int(np.sign(np.median(region)));break
        if sign and confidence>.5:
            self.corner_vote=self.corner_vote+sign*dt if sign==int(np.sign(self.corner_vote)) else sign*dt
            if abs(self.corner_vote)>.24:self.corner_sign=sign
            self.corner_exit=0.
        else:
            self.corner_vote=0.;self.corner_exit+=dt
            if self.corner_exit>.7:self.corner_sign=0

        reason='nearest_lane_recovery' if recovering else 'lane_centre'
        if whole and not self.changing and abs(self.target)<1.2:
            physical=sorted((t for t in recent if .2<t['y']<front_range and
                abs(lateral(t)-self.target)<extent(t)),key=lambda t:t['y'])
            if physical:
                self.lane=1 if lateral(physical[0])>=0 else -1
        desired_lane=self.lane
        blockers=front(self.lane)
        nearest=blockers[0] if blockers else None
        ttc=arrival=None
        maneuver_time=self.duration_for(2*lane_center)+self.REACTION
        if nearest:
            gap=max(0.,self.front_gap(nearest))
            closing=max(.1,speed-nearest['velocity']+.3)
            ttc=gap/closing if speed>.5 else float('inf')
            arrival=gap/max(.1,speed)
        # A manoeuvre timeout does not mean the chassis has recovered. Do not
        # stack a new lane change onto a large tracking/heading error or an
        # uncertain road estimate; continue current-lane front protection.
        body_margin,_=body_alignment()
        aligned=abs(self.ego_lateral-self.target)<.6 and abs(math.atan(slope0))<.25
        can_select=not self.changing and self.lane_age>=(1. if self.low_light else .65) and aligned and confidence>.5 and pose_reliable
        tight=preview_y[np.abs(ks)>.015]
        turn_distance=float(tight[0]) if len(tight) else float('inf')
        corner_merge_time=self.duration_for(2*lane_center)+.4
        before_corner=abs(float(curve(6.)))<.012 and turn_distance/max(speed,1.)>corner_merge_time

        # Both choices end at the SAME road cross-section. Compare estimated
        # traversal time, including offset radius, braking/acceleration and
        # moving lead vehicles. A clear target lane alone is not a benefit.
        end_y=max(7.,min(self.FRONT_RANGE if self.race_mode else 90.,visible_horizon))
        route_y=np.unique(np.r_[0.,np.arange(3.,end_y,2.),end_y])
        route_k=np.asarray(curve(np.maximum(3.,route_y)))
        route_h=np.asarray(heading(np.maximum(3.,route_y)))
        road_steps=np.diff(route_y)*.5*(1/np.maximum(.35,np.cos(route_h[:-1]))+
                                      1/np.maximum(.35,np.cos(route_h[1:])))
        choice_fronts={lane:front(lane) for lane in (-1,1)}
        # Keep every still-ahead target vehicle in the ETA comparison.
        # Speculative passing before entry fails if a corner forces braking.
        cleared_side=[]

        def lane_forecast(lane):
            offset=lane*lane_center
            scale=np.maximum(.35,1-route_k*offset)
            steps=road_steps*.5*(scale[:-1]+scale[1:])
            lengths=np.r_[0.,np.cumsum(steps)]
            k_lane=np.abs(route_k/scale)
            speeds=np.minimum(100./3.6,np.sqrt((14. if self.race_mode else 3.2)/np.maximum(.002,k_lane)))
            for i in range(len(steps)-1,-1,-1):
                speeds[i]=min(speeds[i],math.sqrt(speeds[i+1]**2+2*3.8*steps[i]))
            v=max(0.,speed);free_time=0.
            for i,distance in enumerate(steps):
                following=min(speeds[i+1],math.sqrt(v*v+2*2.8*distance))
                free_time+=2*distance/max(.5,v+following)
                v=following
            leads=choice_fronts[lane]
            eta=free_time;limiting=None
            for lead in leads:
                gap=float(np.interp(lead['y'],route_y,lengths))-self.rear_overhang(lead)-1.6
                # Without another lane change we cannot reach the end before
                # this rear bumper has moved beyond our destination.
                following_time=max(0.,lengths[-1]-gap+.7)/max(.5,lead['velocity'])
                if following_time>eta:eta=following_time;limiting=lead['id']
            change_cost=0. if lane==self.lane else self.LANE_CHANGE_COST
            return dict(eta_s=eta+change_cost,free_eta_s=free_time,
                route_metres=float(lengths[-1]),change_cost_s=change_cost,
                front_gap_metres=self.front_gap(leads[0]) if leads else None,
                front_speed_kmh=leads[0]['velocity']*3.6 if leads else None,
                front_track=leads[0]['id'] if leads else None,limiting_track=limiting,
                cleared_side_tracks=cleared_side if lane!=self.lane else [])

        forecasts={lane:lane_forecast(lane) for lane in (-1,1)}
        decision_source=self.lane
        other=-self.lane
        gain=forecasts[self.lane]['eta_s']-forecasts[other]['eta_s']
        front_fresh=bool(nearest and nearest['hits']>=3 and nearest['missed']<=max(.08,min(.18,dt*1.5)))
        early_buffer=self.MARKED_CHANGE_BUFFER if local_straight and nearest and id(nearest) in marking_positions else self.EARLY_CHANGE_BUFFER
        trigger_time=max(maneuver_time+early_buffer,
            (5.6 if nearest and id(nearest) in marking_positions else 4.4) if self.straight_overtake else 0.)
        if self.race_mode:trigger_time=max(trigger_time,8.)
        front_relevant=front_fresh and ttc<=trigger_time
        tight_now=max(abs(float(curve(v))) for v in (4.,6.,8.))>.02
        actual_k=math.tan(steering*.4/30)/3.24
        corridor_front=bool(nearest and nearest['y']<14. and abs(actual_k*(nearest['y']+1.2))<.8 and
            abs(nearest['x']-.5*actual_k*(nearest['y']+1.2)**2)<extent(nearest)+.1)
        marked_front=bool(nearest and id(nearest) in marking_positions and abs(lateral(nearest))>1.4)
        if nearest and id(nearest) in marking_positions and not marked_front:front_relevant=False
        near_escape=bool(local_straight and nearest and 1.2<self.front_gap(nearest)<8.
            and speed<5. and nearest['velocity']>.15 and corridor_front)
        if near_escape:front_relevant=front_fresh
        painted_front=bool(nearest and id(nearest) in direct_markings and marked_front
            and direct_markings[id(nearest)]*self.lane>1.4 and nearest['y']<30.)
        if tight_now and not corridor_front and not painted_front:front_relevant=False
        lock_sign=local_corner_sign or self.corner_sign
        clear_inside_lock=bool(lock_sign and self.lane==lock_sign and not front_relevant)
        geometry_gain=forecasts[self.lane]['free_eta_s']-forecasts[other]['free_eta_s']-self.LANE_CHANGE_COST
        # A remembered turn or a far-away slow car must not bypass the front
        # trigger. Before that trigger, only a freshly observed bend with a
        # geometric time benefit can justify a discretionary move.
        corner_opportunity=bool(self.corner_sign and sign==self.corner_sign and len(tight)
                                and other==self.corner_sign and not clear_inside_lock
                                and before_corner and geometry_gain>self.MIN_TIME_GAIN)
        outer_lane=None;outer_clear=False;corner_choice=None
        race_corner=bool(self.race_mode and lock_sign and (local_corner_sign or sign==self.corner_sign)
                         and confidence>.6 and pose_reliable)
        # With little tyre clearance to the road edge, commit only once the
        # bend is close and its direction persists across observations.
        # Row width grows with viewing angle in a bend. Use the normal width
        # measured from unobstructed paint for this persistent road property.
        observed_width=getattr(self,'observed_lane_width',None)
        corner_side_margin=(lane_center if observed_width is None else observed_width*.5)-self.TYRE_HALF_WIDTH
        if whole and race_corner and corner_side_margin<.5:
            # Time an outside move to the observed bend. A distant bend or a
            # momentary steering correction must not switch the target side.
            approach=turn_distance/max(2.,speed)
            direction_confirmed=(lock_sign==self.corner_sign and sign==lock_sign)
            race_corner=direction_confirmed and approach<corner_merge_time+1.5
            if not race_corner:corner_opportunity=False
        if race_corner:
            outer_lane=-lock_sign
            outer_visible=lane_visibility is None or lane_visibility.get(outer_lane,0.)>=.25
            outer_side=any(t['missed']<1. and t['y']<2.2 and t['y']+t['length']>-4.2
                and abs(lateral(t)-outer_lane*lane_center)<extent(t) for t in tracks)
            entry_time=self.duration_for(outer_lane*lane_center-self.ego_lateral)+self.REACTION+1.
            outer_blocking=any(self.front_gap(t)<max(25.,max(0.,speed-t['velocity'])*entry_time)
                               for t in choice_fronts[outer_lane])
            # A distant car beyond the merge corridor is not a side obstacle.
            # The usual target-front comparison still rejects a nearer lead.
            outer_clear=bool(outer_visible and not outer_blocking and not outer_side)
            inner_clear=not choice_fronts[lock_sign]
            corner_choice=outer_lane if outer_clear else (lock_sign if inner_clear else self.lane)
            corner_opportunity=bool(corner_choice==other)
            clear_inside_lock=False
        corner_priority=bool(race_corner and corner_choice==other)
        opportunity=front_relevant or corner_opportunity
        visible=lane_visibility is None or lane_visibility.get(other,0.)>=.05
        other_front=choice_fronts[other]
        target_pose_conflict=bool(nearest and id(nearest) in direct_markings and abs(direct_markings[id(nearest)]-lateral(nearest))>1. and abs(direct_markings[id(nearest)]-other*lane_center)<extent(nearest))
        shared_front=bool((nearest and other_front and nearest['id']==other_front[0]['id']) or target_pose_conflict)
        dominated=bool(nearest and other_front and self.front_gap(other_front[0])<self.front_gap(nearest)+2.)
        profitable=gain>self.MIN_TIME_GAIN or corner_priority
        conflicts=change_conflicts(other) if can_select and opportunity and profitable and visible and not dominated and not shared_front else []
        worthwhile=can_select and opportunity and visible and profitable and not conflicts and not dominated and not shared_front
        if race_corner and other==outer_lane and not outer_clear:worthwhile=False
        if worthwhile:
            self.preference_age=self.preference_age+dt if self.preferred_lane==other else dt
            self.preferred_lane=other
            confirmed_front=front_relevant and nearest['hits']>=3
            if confirmed_front or self.preference_age>=(.12 if corner_priority else .3):
                desired_lane=other
                reason=('outer_corner_clear' if desired_lane==outer_lane else 'inner_corner_outer_occupied') if corner_priority else ('faster_front_lane' if front_relevant else 'faster_corner_lane')
                self.active_id=nearest['id'] if nearest else None
        else:
            self.preferred_lane=None;self.preference_age=0.
            if can_select:
                if not opportunity:reason='clear_inside_corner' if clear_inside_lock else ('current_lane_clear' if nearest is None else 'front_outside_change_horizon')
                elif not visible:reason='other_lane_not_visible'
                elif shared_front:reason='shared_front_blocker'
                elif dominated:reason='nearer_slower_target_front'
                elif not profitable:reason='current_lane_faster_or_equal'
                elif conflicts:reason='front_follow_merge_blocked'
                elif race_corner:reason='outer_corner_waiting_clearance'
        if (whole and can_select and desired_lane==self.lane==outer_lane and outer_clear
                and abs(self.target-self.lane*preferred_center)>.3):
            self.start_offset=self.offset=self.ego_lateral
            self.target=self.lane*preferred_center
            self.duration=self.duration_for(self.target-self.start_offset)
            self.elapsed=0.
            self.changing=self.transition_active=True
            self.settled_time=0.
        if desired_lane!=self.lane:
            self.last_lane_change_age=0.
            self.source_lane=self.lane
            self.lane=desired_lane
            # Match the path used by the merge forecast: begin at the actual
            # chassis pose, rather than jumping back to its old nominal centre.
            self.start_offset=self.offset=self.ego_lateral
            self.target=merge_endpoint(self.lane)
            self.duration=self.duration_for(self.target-self.start_offset)
            self.elapsed=0.
            self.lane_age=0.
            self.changing=True
            self.transition_active=True;self.settled_time=0.
        self.offset=float(self.reference())

        escape_threat=next((t for t in recent if local_straight and .2<t['y']<8.
            and self.front_gap(t)<3.5 and t['velocity']>.15
            and abs(lateral(t)-self.ego_lateral)<extent(t)
            and abs(lateral(t)-self.target)>extent(t)+.1),None)
        self.escape_active=bool(self.changing and speed<5. and escape_threat is not None)
        cap=100./3.6
        limits=[]
        def limit(value,why,track):
            nonlocal cap
            value=max(0.,float(value))
            if value<cap:cap=value
            limits.append(dict(reason=why,track=track['id'],speed_kmh=value*3.6))

        # Actual current-lane vehicles, not arbitrary neighbouring detections.
        # During a lane change, find when the chassis will clear the old lane.
        for t in recent:
            if not -.5<t['y']<self.FRONT_RANGE:continue
            obj_lat=lateral(t)
            overlaps_now=abs(obj_lat-self.ego_lateral)<extent(t)
            in_target=abs(obj_lat-self.target)<extent(t)
            if self.straight_overtake and not in_target and t['y']<8.:
                # A road-normal estimate may overlap during final settling,
                # although the near body is visibly beside the straight sweep.
                # Target occupancy and the swept-body guard remain independent.
                swept=.5*math.tan(steering*.4/30)/3.24*(max(0.,t['y'])+1.2)**2
                clear=abs(t['x']-swept)>self.TYRE_HALF_WIDTH+t.get('physical_width',t['width'])/2+.25
                moving_in=t['x']*t.get('lateral_velocity',0.)<-.25
                if clear and not moving_in:overlaps_now=False
            if not overlaps_now and not in_target:continue
            gap=self.front_gap(t)
            if overlaps_now and ttc is None:
                closing=max(.1,speed-t['velocity']+.3)
                ttc=max(0.,gap)/closing if speed>.5 else float('inf')
                arrival=max(0.,gap)/max(.1,speed)
            if self.changing and overlaps_now and not in_target:
                clear_time=None
                for future in np.arange(.05,max(.1,self.duration-self.elapsed)+.4,.05):
                    ref=self.ego_lateral+float(self.reference(future)-self.reference())
                    phase=float(np.clip((self.elapsed+future)/max(.1,self.duration),0.,1.))
                    lateral_speed=(self.target-self.start_offset)*30.*phase**2*(1-phase)**2/max(.1,self.duration)
                    projected=max(extent(t),extent(t,math.atan(lateral_speed/max(2.,speed))))
                    if abs(ref-(obj_lat+t.get('lateral_velocity',0.)*future))>projected+.12:
                        clear_time=future+self.REACTION;break
                if clear_time is not None:
                    limit(max(0.,t['velocity']-.8)+max(0.,gap-1.2)/max(.3,clear_time),'lane_change_clearance',t)
                else:limit(self.following_cap(gap,t['velocity']),'front_braking',t)
            elif in_target:
                limit(self.following_cap(gap,t['velocity']),'front_braking',t)

        if self.escape_active:limit(10./3.6,'close_front_escape',escape_threat)

        # A side car affects keep-lane speed ONLY when it is actually moving
        # across the shared marking and its longitudinal body will overlap us.
        cutins=[];cutin_actions=[]
        for t in recent:
            obj_lat=lateral(t)
            delta=obj_lat-self.ego_lateral
            already_intruding=abs(delta)<extent(t)
            if already_intruding and t['y']>0:continue
            vlat=t.get('lateral_velocity',0.)
            if delta*vlat>=0 or abs(vlat)<.25 or t.get('lateral_hits',0)<3:continue
            shared_edge=abs(obj_lat)-t.get('physical_width',t['width'])/2
            if not already_intruding and (abs(delta)>extent(t)+1. if whole else (obj_lat*self.lane>=0 or shared_edge>.4)):continue
            lateral_time=max(0.,(abs(delta)-extent(t)))/abs(vlat)
            closing=speed-t['velocity']
            if closing>.1:
                rear=t['y']-self.rear_overhang(t)
                end=(rear+t['length']+3.8)/closing
                start=max(0.,(rear-1.6)/closing)
                if end<lateral_time+.1 or max(start,lateral_time)>2.:continue
            elif not -t['length']-3.8<t['y']<15:continue
            cutins.append(t['id'])
            if t['y']-self.rear_overhang(t)+t['length']<0:
                # Braking beside a vehicle cutting in from the rear prolongs
                # overlap. Keep the maximum otherwise-allowed speed to clear.
                cutin_actions.append(dict(track=t['id'],action='accelerate_clear'))
                continue
            cutin_actions.append(dict(track=t['id'],action='brake_behind'))
            limit(self.following_cap(self.front_gap(t),t['velocity']),'cut_in_braking',t)

        # Last-resort guard against a body already in the actual steering
        # corridor. Steady, separated adjacent-lane traffic is excluded.
        actual_k=math.tan(steering*.4/30)/3.24
        for t in recent:
            if not 0<t['y']<18:continue
            obj_lat=lateral(t)
            fitted_near=(t.get('fitted',False) or (t['kind']=='bike' and t.get('body_range',False))) and t['y']<6
            if not self.changing and abs(obj_lat-self.ego_lateral)>=extent(t)+.1 and not (t['kind']=='bike' and fitted_near):continue
            actual=.5*actual_k*(t['y']+1.2)**2
            body_width=max(t['width'],t.get('physical_width',t['width'])) if fitted_near else t.get('physical_width',t['width'])
            width=body_width/2+self.EGO_HALF_WIDTH+.2
            if fitted_near and t["kind"]=="bike" and t.get("position_margin",0.)>.5:
                width+=t["position_margin"]
            if fitted_near:
                full_pose=t.get('body_center_y') is not None and t.get('body_pose_age',0.)<.25
                if full_pose and whole:
                    # Compare the fitted footprint with the steering path at
                    # the same longitudinal station as its measured centre.
                    theta=t['body_yaw']
                    half=.5*(t['pose_width']*abs(math.cos(theta))+t['pose_length']*abs(math.sin(theta)))
                    depth=max(0.,t['body_center_y']+1.2)
                    actual=.5*actual_k*depth**2
                    width=self.TYRE_HALF_WIDTH+half+t.get('position_margin',.25)
                else:width+=.8
            if abs(t['x']-actual)>=width:continue
            gap=self.front_gap(t)
            # The time-to-clear limit above already protects the old lead.
            # Reapplying a full following stop discards that planned escape.
            if (self.straight_overtake and self.changing and gap>max(3.,speed*.3)
                and self.active_id==t['id'] and self.source_lane!=self.lane
                and abs(obj_lat-self.target)>extent(t)+.12
                and any(q['track']==t['id'] and q['reason']=='lane_change_clearance' for q in limits)):
                continue
            limit(self.following_cap(gap,t['velocity']),'immediate_path_braking',t)

        self.cruise_offset=self.target if whole else self.lane*lane_center
        self.info=dict(reason=reason,offset=self.offset,desired_offset=self.target,
            race_mode=self.race_mode,outer_corner_lane=outer_lane,outer_corner_clear=outer_clear,
            corner_target_lane=corner_choice,shift_acceleration_budget=self.shift_acceleration,
            close_front_escape=self.escape_active,front_lane_ambiguous=bool(nearest and id(nearest) in marking_positions and not marked_front),
            retained_marking_tracks=list(self.marked_tracks),
            recovery_evidence_s=self.recovery_age,actual_corridor_front=corridor_front,
            lane=self.lane,corner_sign=self.corner_sign,ego_lateral=self.ego_lateral,
            local_corner_sign=local_corner_sign,inside_lane_lock=clear_inside_lock,front_fresh=front_fresh,
            front_range_m=front_range,early_change_buffer_s=early_buffer,
            lane_error=self.ego_lateral-self.target,lane_change=self.changing,
            lane_body_margin_m=body_margin,settling=self.changing and self.elapsed>=self.duration,
            lane_forecasts=forecasts,time_gain_s=gain,comparison_lane=other,
            decision_source_lane=decision_source,nearer_slower_target_front=dominated,
            nearer_target_front=dominated,
            shared_front_blocker=shared_front,target_pose_conflict=target_pose_conflict,
            corner_geometric_gain_s=geometry_gain,
            straight_overtake=self.straight_overtake,lane_change_duration_s=self.duration,
            change_trigger_metres=max(.1,speed-nearest['velocity']+.3)*trigger_time if nearest else None,
            arrival_s=arrival,ttc_s=ttc,maneuver_time_s=maneuver_time,
            active_track=self.active_id,speed_cap_kmh=cap*3.6,speed_limits=limits,cutin_tracks=cutins,cutin_actions=cutin_actions,
            tracks=[dict(id=t['id'],x=t['x'],y=t['y'],width=t['width'],kind=t['kind'],
                road_lateral_m=lateral(t),object_speed_kmh=t['velocity']*3.6,lateral_speed_mps=t.get('lateral_velocity',0.),
                hits=t['hits'],missed=t['missed']) for t in tracks])
        return cap

    def near_body_cap(self,speed,steering,heading):
        cap=100./3.6;events=[]
        joint=float(steering)*.4/30
        ego_width=max(self.EGO_HALF_WIDTH,1.10+.28*abs(math.cos(joint))+.54*abs(math.sin(joint)))+.01
        for t in self.tracks:
            credible=t.get('credible_body_pose',False) or (t['kind']=='car' and t.get('appearance_confirmed',False) and t['hits']>=6
                and t.get('box',(0,180,0,0))[1]<75 and t.get('box',(0,0,0,0))[2]>12
                and t.get('box',(0,0,0,0))[3]>25)
            if (not 1.2<t['y']<8. or abs(t['x'])>=3.1 or t['hits']<3 or t.get('missed',0.)>.4
                or not credible or not t.get('appearance_confirmed',False)):continue
            posed=t.get('body_center_y') is not None and t.get('body_pose_age',0.)<.7
            angle=float(t['body_yaw']) if posed else float(heading(max(3.,t['y'])))
            length=(t.get('pose_length') or t.get('length',8.)) if posed else t.get('length',8.)
            half_width=t.get('physical_width',t['width'])/2
            rear=t['y']-self.rear_overhang(t)
            conflict=False
            for future in (.2,.4,.6):
                dx,dy,yaw=self.ego_motion(speed,steering,future)
                distance=t['velocity']*future+(0. if posed else length/2)
                ox=t['x']+distance*math.sin(angle)-dx
                oy=(t['body_center_y'] if posed else rear)+1.2+distance*math.cos(angle)-dy
                x=ox*math.cos(yaw)-oy*math.sin(yaw)
                y=ox*math.sin(yaw)+oy*math.cos(yaw)
                a=angle-yaw;c=abs(math.cos(a));s=abs(math.sin(a))
                if (abs(x)<ego_width+half_width*c+length/2*s+.15 and
                    abs(y)<2.6+length/2*c+half_width*s+.15 and
                    abs(x*math.cos(a)-y*math.sin(a))<half_width+ego_width*c+2.6*s+.15 and
                    abs(x*math.sin(a)+y*math.cos(a))<length/2+2.6*c+ego_width*s+.15):
                    conflict=True;break
            if conflict:
                value=self.following_cap(self.front_gap(t),t['velocity']);cap=min(cap,value)
                events.append(dict(reason='near_body_braking',track=t['id'],speed_kmh=value*3.6))
        return cap,events
