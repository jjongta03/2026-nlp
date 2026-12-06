"""Camera-only ground perception and local control. No simulator/map imports.

Coordinates: x right, y forward from the public 1.5m / -8deg / 80deg camera.
"""
import math
import os
import cv2
import numpy as np
from vehicle_geometry import fit_vehicle
from lane_planner import LanePlanner
from corridor_planner import LaneCentrePassingPlanner, LowLightPassingPlanner, RoadCorridorPlanner
from road_pose import anchored_curve,offset_target,CornerLine,observed_bend,RoadMemory,wheel_edge_feedback
from road_surface import RoadSurfaceMemory
from road_markings import row_runs,centre_paint,near_circle,circle_profile,boundary_circle

cv2.setNumThreads(1)


class FrameScheduledDriver:
    """Reply to every frame; run perception at a stable simulation-time rate."""
    def __init__(self,driver,period=.04):
        self.driver=driver;self.period=period;self.phase=0.;self.elapsed=0.;self.command=None

    def __getattr__(self,name):return getattr(self.driver,name)

    def control(self,rgb,speed_kmh,steering_deg,dt=.02):
        dt=float(np.clip(dt,.001,.25))
        if self.command is None:
            self.command=self.driver.control(rgb,speed_kmh,steering_deg,dt=dt)
            return list(self.command)
        self.phase+=dt;self.elapsed+=dt
        if self.phase+1e-9<self.period:return list(self.command)
        self.phase=self.phase%self.period
        if self.phase<1e-9 or self.period-self.phase<1e-9:self.phase=0.
        elapsed=self.elapsed;self.elapsed=0.
        self.command=self.driver.control(rgb,speed_kmh,steering_deg,dt=elapsed)
        return list(self.command)


class CameraDriver:
    def __init__(self, use_detector=None, detector_mode=None, race_mode=True):
        enabled = os.environ.get('ASSIGNMENT3_USE_DETECTOR', '1') == '1' if use_detector is None else use_detector
        self.detector_mode = detector_mode or os.environ.get('ASSIGNMENT3_DETECTOR_MODE', 'confirmed')
        if self.detector_mode not in ('full', 'fusion', 'night', 'confirmed'):
            raise ValueError('detector mode must be full, fusion, night, or confirmed')
        self.detector = None
        if enabled:
            from detector import VehicleDetector
            self.detector = VehicleDetector(confidence=.25 if self.detector_mode in ('confirmed','full') else .55)
        self.planner = RoadCorridorPlanner() if race_mode else LanePlanner()
        self.planner.corrected_motion=False
        self.corner_lane_width=None
        self.corner_line=CornerLine()
        self.road_memory=RoadMemory()
        self.surface=RoadSurfaceMemory()
        self.body_brake_hold=0.;self.body_brake_cap=100.
        self.bright_scene=None
        self._detections = None
        self.lane_visibility = {-1:1.,1:1.}
        self.road_age = 0.
        self.road_initialized=False
        self.road_ambiguous=False
        self.road_mode_shift=0.
        self.circle_active=False
        self.circle_half_width=None
        self.circle_pose=None
        self.circle_travel=1e6
        self.trusted_markings=None
        self.observed_road=None
        self.pose_anchored=False
        self.pose_reliable=True
        self.step_dt = .02
        self.frame_lag = 0.
        self.light_distance = None
        self.light_lateral = None
        self.light_state = None
        self.light_hits = 0
        self.light_trigger_age = None
        self.focal = 160 / math.tan(math.radians(40))
        self.sin, self.cos = math.sin(math.radians(8)), math.cos(math.radians(8))
        self.xs = np.arange(-18., 18.01, .12)
        self.ys = np.arange(3., 90.01, .5)
        xx, yy = np.meshgrid(self.xs, self.ys)
        depth = yy*self.cos + 1.5*self.sin
        self.map_x = (160 + self.focal*xx/depth).astype(np.float32)
        self.map_y = (90 + self.focal*(1.5*self.cos-yy*self.sin)/depth).astype(np.float32)
        self.valid = (self.map_x >= 1) & (self.map_x < 319)
        self.half_width = 4.3
        self.road = np.array([0., 0., 0.])
        self.offset = 0.
        self.signal_red = False
        self.green_frames = 0
        self.stop_distance = None
        self.stop_candidate = None
        self.signal_distance = None
        self.diagnostics = {}
        self.obstacles = []
        self.base = None
        self.materials = None
        self.pass_kind = "car"
        self.pass_speed = 1.67
        self.is_night = False
        self.pass_offset = 0.
        self.pass_remaining = 0.
        self.path_y = np.array([3., 35.])
        self.path_x = np.array([0., 0.])
        yy, uu = np.indices((180, 320))
        self.gx, self.gy = self.ground(uu, np.maximum(yy, 66))
        self.pixel_y = yy

    def ground(self, u, v):
        q = (np.asarray(v)-90)/self.focal
        y = 1.5*(self.cos-q*self.sin)/(q*self.cos+self.sin)
        x = (np.asarray(u)-160)*(y*self.cos+1.5*self.sin)/self.focal
        return x, y

    @staticmethod
    def runs(mask):
        edges = np.diff(np.r_[False, mask, False].astype(np.int8))
        return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))

    def center(self, y):
        if np.isscalar(y):
            if y < self.path_y[0]:
                return (self.road[0] * y + self.road[1]) * y + self.road[2]
            return np.interp(y, self.path_y, self.path_x)
        y=np.asarray(y)
        return np.where(y<self.path_y[0],np.polyval(self.road,y),np.interp(y,self.path_y,self.path_x))

    @staticmethod
    def fit_road_curve(ys,cs):
        use=(ys>=3)&(ys<16)
        if use.sum()<8:use=(ys>=3)&(ys<32)
        if use.sum()<8 or np.ptp(ys[use])<3.:return None,False
        coeff=np.polyfit(ys[use],cs[use],2,w=1/(ys[use]+3))
        good=use&(np.abs(np.polyval(coeff,ys)-cs)<.65)
        if good.sum()>=7:
            coeff=np.polyfit(ys[good],cs[good],2,w=1/(ys[good]+3))
        near=np.linspace(max(3.,float(ys[use].min())),min(12.,float(ys[use].max())),15)
        slope=2*coeff[0]*near+coeff[1]
        invalid=bool(np.max(np.abs(2*coeff[0]/(1+slope*slope)**1.5))>.14)
        if invalid:
            # A short visible edge can fit an impossible hairpin vertex.
            # Use the observed near tangent while confidence limits speed.
            nearest=use&(ys<=float(ys[use].min())+5.)
            coeff=np.r_[0.,np.polyfit(ys[nearest],cs[nearest],1)]
        return coeff,invalid

    def material(self,color):
        color=color/(sum(color)+.1)
        scores=[]
        for name,points,bottom,width in self.materials:
            distance=1.
            for a,z in zip(points[:-1],points[1:]):
                direction=z-a
                t=float(np.clip((color-a)@direction/max(1e-8,direction@direction),0,1))
                distance=min(distance,float(np.linalg.norm(color-a-t*direction)))
            scores.append((distance,name,bottom,width))
        return min(scores)

    @staticmethod
    def night_material(im, material, tolerance):
        """Chromaticity distance to a material under blue/warm clipped light."""
        total = im[:, :, 0]+im[:, :, 1]+im[:, :, 2]+.1
        cr, cg, cb = (im[:, :, i]/total for i in range(3))
        ambient = np.array([.11, .13, .20], dtype=np.float32)
        lamp = np.array([1.30, 1.12, .82], dtype=np.float32)
        gains = [0., (1.35-.11)/1.30, (1.35-.13)/1.12, (1.35-.20)/.82]
        points = np.array([np.minimum(ambient+gain*lamp, 1.35)*material for gain in gains])
        points /= points.sum(axis=1, keepdims=True)
        residual = np.full(im.shape[:2], 1., dtype=np.float32)
        for a, z in zip(points[:-1], points[1:]):
            direction = z-a
            dr, dg, db = cr-a[0], cg-a[1], cb-a[2]
            t = np.clip((dr*direction[0]+dg*direction[1]+db*direction[2])/(direction@direction), 0, 1)
            distance = (dr-t*direction[0])**2+(dg-t*direction[1])**2+(db-t*direction[2])**2
            residual = np.minimum(residual, distance)
        return residual < tolerance**2

    def select_passing_planner(self):
        if not self.planner.race_mode or self.planner.initialized or self.corner_lane_width is None:
            return
        # A lane-centred path must fit the full-steer tyre envelope, with
        # 55 cm of tracking margin on both sides, before using lane centres.
        half_lane = self.corner_lane_width / 2
        planner = None
        if self.is_night:
            planner = LowLightPassingPlanner(race_mode=True)
        elif half_lane >= self.planner.TYRE_HALF_WIDTH + .55:
            planner = LaneCentrePassingPlanner(race_mode=True)
        if planner is not None:
            planner.corrected_motion = self.planner.corrected_motion
            planner.predict_merging_front = self.planner.predict_merging_front
            self.planner = planner

    def perceive(self, rgb):
        prior=self.road.copy();was_initialized=self.road_initialized
        known_circle=None if self.circle_pose is None else self.circle_pose.copy()
        known_travel=self.circle_travel
        self.pose_anchored=False;self.pose_reliable=True
        im = rgb.astype(np.float32)
        if self.base is None:
            self.base = np.maximum(np.median(im[133:175, 70:250], axis=(0, 1)), 5.)
            self.is_night = float(np.median(im[5:35, ::8].mean(axis=2))) < 35.
        base = self.base
        night = self.is_night
        self._detections = None
        if self.detector is not None and (self.detector_mode != 'night' or night):
            self._detections = self.confirm_edge_vehicles(rgb,self.detector.detect(rgb))
        if self.materials is None:
            saturation=.6 if night else (.9 if base[0]/base[1]>1.15 else (.55 if base.mean()<95 else 1.))
            palette=[('glass',(45,75,95),.9,2.1),('delivery',(65,180,120),.70,.85),
                     ('sport',(220,60,45),.30,.9),('tail',(220,40,35),.30,.9),('sedan',(65,125,195),.40,1.95),
                     ('suv',(205,210,220),.50,2.1),('truck',(225,160,55),.90,2.5),
                     ('bus',(60,155,185),.85,2.65),('trailer',(185,85,55),1.08,2.65)]
            self.materials=[]
            for name,rgb_color,bottom,width in palette:
                c=np.array(rgb_color,dtype=float)
                grey=c@np.array([.299,.587,.114])
                c=grey+(c-grey)*saturation
                if night:
                    ambient=np.array([.11,.13,.20]); lamp=np.array([1.30,1.12,.82])
                    gains=[0.,(1.35-.11)/1.30,(1.35-.13)/1.12,(1.35-.20)/.82]
                    points=np.array([np.minimum(ambient+gain*lamp,1.35)*c for gain in gains])
                else:
                    points=np.array([c,c])
                points/=points.sum(axis=1,keepdims=True)
                self.materials.append((name,points,bottom,width))
        normalized = im/base
        r, g, b = normalized.transpose(2, 0, 1)
        grass = (g > 1.22*r) & (g > 1.12*b)
        if night:
            # A bright lamp can make the initial asphalt much warmer than
            # grass in a shadow. Use vegetation ratios across that lighting
            # range rather than dividing both by one initial illuminant.
            grass = (im[:, :, 0] < .80*im[:, :, 1]) & (im[:, :, 2] < 1.13*im[:, :, 1])
        else:
            grass &= b < r*1.23
        bev = cv2.remap(rgb, self.map_x, self.map_y, cv2.INTER_LINEAR)
        grass_bev = cv2.remap(grass.astype(np.uint8), self.map_x, self.map_y, cv2.INTER_NEAREST)
        object_mask = np.zeros((180,320),np.uint8)
        if self._detections is not None:
            for detected in self._detections:
                x1,y1,x2,y2=[int(v) for v in detected['box']]
                object_mask[max(0,y1):min(180,y2),max(0,x1):min(320,x2)] = 1
        object_bev = cv2.remap(object_mask,self.map_x,self.map_y,cv2.INTER_NEAREST)
        self.surface.observe(grass_bev,self.valid,object_bev,self.xs,self.ys)
        # Carry the last observed, ego-motion-updated boundary only through
        # occluded pixels. Visible grass still supplies fresh measurements.
        predicted_center=self.center(self.ys)
        normal_scale=np.clip(np.sqrt(1+(2*self.road[0]*self.ys+self.road[1])**2),1.,1.5)
        predicted_grass=np.abs(self.xs[None,:]-predicted_center[:,None])>self.half_width*normal_scale[:,None]
        grass_bev[object_bev>0]=predicted_grass[object_bev>0].astype(np.uint8)
        free = ((grass_bev == 0) & self.valid).astype(np.uint8)
        free = cv2.morphologyEx(free, cv2.MORPH_CLOSE, np.ones((1, 9 if night else 23), np.uint8))
        free[object_bev>0]=(~predicted_grass[object_bev>0]).astype(np.uint8)
        free &= self.valid.astype(np.uint8)
        centers, widths, rows = [], [], []
        previous = float(np.polyval(self.road, 4.))
        free_runs = row_runs(free)
        for i, y in enumerate(self.ys):
            candidates = []
            for a, z in free_runs[i]:
                left, right = self.xs[a], self.xs[z-1]
                width = right-left
                lc = a == 0 or not self.valid[i, a-1]
                rc = z == len(self.xs) or not self.valid[i, z]
                if lc and rc:
                    continue
                if lc or rc:
                    center = right-self.half_width if lc else left+self.half_width
                    candidates.append((abs(center-previous)+.1, center, None))
                elif 5.7 < width < 15.:
                    center = (left+right)/2
                    candidates.append((abs(center-previous), center, width))
            if candidates:
                _, center, width = min(candidates)
                if abs(center-previous) < 3.0 or not rows:
                    centers.append(center)
                    widths.append(width)
                    rows.append(y)
                    previous = center
        brightness = (bev.astype(np.float32)/base).mean(axis=2)
        luminance = bev.astype(np.float32).mean(axis=2)
        local_ground = cv2.morphologyEx(luminance, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
        # Track thin neutral road paint separately from tall objects that can
        # hide the grass boundary. Temporal prediction associates all 3 lines.
        paint = (luminance > local_ground*1.65+2) & (grass_bev == 0) & (object_bev == 0)
        self.trusted_markings,marked_half_width=centre_paint(paint,free,self.xs,self.ys,expected=self.center(self.ys) if self.road_initialized else None)
        if marked_half_width is not None and self.corner_lane_width is None:
            # Calibrate constant track width once; oblique bend paint must not
            # switch steering geometry while the car is already turning.
            self.corner_lane_width=marked_half_width
        self.observed_road=(np.asarray(rows),np.asarray(centers)) if len(rows)>2 else None
        paint_rows, paint_centers = [], []
        paint_runs = row_runs(paint & self.valid)
        for i, y in enumerate(self.ys):
            if not 3.5 < y < 25:
                continue
            grass_prediction = np.interp(y, rows, centers) if rows else np.polyval(self.road, y)
            expected = float(grass_prediction)
            candidates = []
            for a, z in paint_runs[i]:
                width = (z-a)*.12
                if .10 <= width < .85:
                    x = (self.xs[a]+self.xs[z-1])/2
                    for side in (-1, 0, 1):
                        center = x-side*(self.half_width-.15)
                        if abs(center-expected) < 1.1:
                            candidates.append(center)
            if candidates:
                paint_rows.append(y)
                paint_centers.append(float(np.median(candidates)))
        near_width = [w for y, w in zip(rows, widths) if y < 13 and w is not None]
        if near_width:
            self.half_width = .98*self.half_width+.02*float(np.clip(np.median(near_width)/2, 3.6, 5.))
        if len(paint_rows) >= 10:
            farther=[(y,c) for y,c in zip(rows,centers) if y>max(paint_rows)+.5]
            rows=paint_rows+[y for y,c in farther]
            centers=paint_centers+[c for y,c in farther]
        if len(rows) >= 8:
            ys, cs = np.asarray(rows), np.asarray(centers)
            cs=self.associate_road_centres(ys,cs,max(paint_rows) if len(paint_rows)>=10 else None)
            coeff,invalid=self.fit_road_curve(ys,cs)
            if coeff is not None:
                occluded=float(ys.min())>3.5 or len(near_width)<6
                abrupt=abs(coeff[2]-prior[2])>.7 or abs(math.atan(coeff[1])-math.atan(prior[1]))>.2
                turning=abs(prior[0])>.006 or abs(prior[1])>.15
                if was_initialized and (abrupt or (occluded and turning)):
                    coeff,bad,shift=anchored_curve(ys,cs,prior,float(np.clip(self.half_width,3.6,5.)))
                    self.pose_anchored=True;self.pose_reliable=not bad
                    if shift:cs=cs-shift*np.hypot(1.,2*prior[0]*ys+prior[1])
                    self.road_ambiguous=self.road_ambiguous or bad
                self.road=coeff
                self.road_ambiguous=self.road_ambiguous or invalid
                self.path_y=ys
                padded=np.pad(cs,(1,1),mode='edge')
                self.path_x=np.median(np.stack((padded[:-2],padded[1:-1],padded[2:])),axis=0)
                # Pose and steering must agree on the nearby road. Rowwise
                # paint/occlusion jitter otherwise steers at a different
                # centre from the one used to decide which lane we occupy.
                near_weight=np.clip((20.-ys)/8.,0,1)
                self.path_x=near_weight*np.polyval(coeff,ys)+(1-near_weight)*self.path_x
                self.road_initialized=True
        circle_observed=False
        self.circle_source='prediction'
        observed=None
        strong_straight=False
        # On a bend a passing vehicle can hide the near paint for several
        # metres. Carry the last observed arc using measured ego motion until
        # fresh paint/boundaries replace it or the short distance budget ends.
        nearby_body=any(t.get('hits',0)>=3 and t.get('missed',1.)<.4 and
                        -3.<t['y']<12. and abs(t['x'])<6. for t in self.planner.tracks)
        occluded_bend=(self.planner.race_mode and self.planner.corrected_motion and
                       known_circle is not None and nearby_body)
        arc_memory_m=8. if occluded_bend else 3.
        if self.trusted_markings is not None:
            ty,tx=self.trusted_markings
            observed=near_circle(ty,tx,prior if was_initialized else None)
            if observed is not None:
                self.circle_source='paint'
                self.circle_pose=observed;self.circle_travel=0.;circle_observed=True
                if marked_half_width is not None:self.circle_half_width=marked_half_width if self.circle_half_width is None else .95*self.circle_half_width+.05*marked_half_width
            else:
                use=ty<=12.
                if use.sum()>=8 and np.ptp(ty[use])>=4.:
                    line=np.polyfit(ty[use],tx[use],1)
                    line_error=float(np.sqrt(np.mean((np.polyval(line,ty[use])-tx[use])**2)))
                    strong_straight=bool(use.sum()>=12 and np.ptp(ty[use])>=6. and line_error<.08)
                    if strong_straight or (not occluded_bend and line_error<.10):self.circle_pose=None
        supported=bool(self.planner.corrected_motion and not self.planner.changing and known_circle is not None and known_travel<arc_memory_m and known_circle[2]<15.
                       and (occluded_bend or self.planner.lane*(-known_circle[3])>0))
        if observed is None and was_initialized and supported and not strong_straight:
            normal_width=marked_half_width if marked_half_width is not None else (self.circle_half_width if self.circle_half_width is not None else self.half_width)
            edge_circle,edge_width=boundary_circle(free,self.valid,object_bev,self.xs,self.ys,prior,normal_width)
            agrees=edge_circle is not None and edge_circle[3]==known_circle[3] and abs(edge_circle[2]-known_circle[2])<.15*known_circle[2] and np.linalg.norm(edge_circle[:2]-known_circle[:2])<.75
            if agrees:
                self.circle_pose=edge_circle;self.circle_travel=0.;circle_observed=True
                self.circle_source='boundary'
                self.circle_half_width=edge_width if self.circle_half_width is None else .95*self.circle_half_width+.05*edge_width
        circle_active=self.circle_pose is not None and self.circle_travel<arc_memory_m
        if circle_active:
            profile=circle_profile(self.circle_pose,5. if self.planner.corrected_motion else 7.5)
            if profile is not None:
                self.road,self.path_y,self.path_x=profile
                self.pose_anchored=True;self.pose_reliable=True;self.road_ambiguous=False
                self.road_initialized=True
            else:circle_active=False
        self.circle_active=circle_active
        confidence=min(1.,sum(y<25 for y in rows)/32)
        if circle_active:confidence=max(confidence,.7 if circle_observed else .55)
        if self.road_ambiguous:confidence=min(confidence,.2)
        for side in (-1,1):
            lane=self.center(self.ys)+side*self.half_width*.47
            region=(np.abs(self.xs[None,:]-lane[:,None])<.65)&((self.ys>=5)&(self.ys<=22))[:,None]
            self.lane_visibility[side]=float(((object_bev==0)&self.valid)[region].mean()) if region.any() else 0.
        if self.detector is None or self.detector_mode != 'full':
            high, low = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
            chroma = (high-low)/(high+low+.03)
            neutral = chroma < .23
            if night:
                # Grey asphalt under ambient blue and warm streetlights lies on
                # a line in chromaticity space. Distance from it rejects vehicles
                # without treating a pool of illumination as an obstacle.
                neutral = self.night_material(im, np.ones(3, dtype=np.float32), .035)
            foreground = (~neutral & ~grass).astype(np.uint8)
            # Vertical vehicle faces project well outside the *ground* road ROI.
            # Filter their estimated contact points only after forming components.
            sky_reference = np.median(im[:67, ::8], axis=1)
            sky_difference = np.max(np.abs(im[:67]-sky_reference[:, None]), axis=2)
            foreground[:67] &= (sky_difference > np.maximum(7., sky_reference.mean(axis=1)[:, None]*.16)).astype(np.uint8)
            foreground[:16] = 0
            foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            _, components, stats, _ = cv2.connectedComponentsWithStats(foreground, 8)
            obstacles = []
            for component,(x,y,w,h,area) in enumerate(stats[1:],1):
                if area < 12 or h < 4 or y+h < 64 or w > h*5:
                    continue
                # A nearby motorcycle can extend beyond the lower image border.
                # Retain it as a near-field obstacle rather than dropping the box.
                bottom = min(176, y+h+max(3, int(w*.25)))
                left, distance = self.ground(x, bottom)
                right, _ = self.ground(x+w, bottom)
                # Window pixels are above the ground. Refine only sufficiently
                # resolved glass features; keep the proven detector for other
                # vehicle parts, and when a physical fit cannot be established.
                pixels=im[y:y+h,x:x+w][components[y:y+h,x:x+w]==component]
                color=np.median(pixels,axis=0)
                error,material,_,_=self.material(color if night else color/base)
                pose=None
                if material=='glass' and error<.055 and h>=12 and w/h>.65:
                    initial_y=float(np.clip(distance,3,30))
                    heading=math.atan(float(self.center(initial_y+.5)-self.center(initial_y-.5)))
                    pose=fit_vehicle((x,y,w,h),'glass',heading)
                if pose is not None:
                    distance=pose['y']
                    left,right=pose['x']-pose['width']/2,pose['x']+pose['width']/2
                lateral = (left+right)/2-float(self.center(distance))
                if (.3 if pose is not None else 2.) < distance < 55 and .12 < right-left < 7. and abs(lateral) < self.half_width+1.:
                    obstacles.append(dict(x=float((left+right)/2), y=float(distance), width=float(max(.65, right-left)),
                                          material=material,material_error=float(error),component_fill=float(area/max(1,w*h)),kind="bike" if material in ("delivery","sport","tail") else "car",
                                          body_center_y=pose['center_y'] if pose else None,
                                          body_yaw=pose['yaw'] if pose else None,
                                          pose_length=pose['length'] if pose else None,
                                          pose_width=pose['physical_width'] if pose else None,
                                          fitted=pose is not None,score=.85 if pose is not None else .5,
                                          physical_width=float(pose['physical_width']) if pose is not None else float(max(.65,right-left)),
                                          range_censored=bool(y+h>=177 and pose is None),
                                          box=(int(x), int(y), int(w), int(h))))
        if self.detector is not None and (self.detector_mode != 'night' or self.is_night):
            learned = self.learned_obstacles(rgb)
            if self.detector_mode == 'confirmed':
                # Neural full-body boxes establish object existence. Use a
                # matched, resolved window fit for clipped nearby SUVs only.
                for detected in learned:
                    if detected['kind'] != 'car': continue
                    bx,by,bw,bh=detected['box']
                    fits=[]
                    for part in obstacles:
                        px,py,pw,ph=part['box']
                        area=max(0,min(px+pw,bx+bw)-max(px,bx))*max(0,min(py+ph,by+bh)-max(py,by))
                        if part.get('fitted') and area/max(1,pw*ph)>.6 and part['y']<12:
                            fits.append(part)
                    if fits and detected.get('length',9.5)<5.5 and (bx<=2 or bx+bw>=318):
                        fitted=min(fits,key=lambda o:o['y'])
                        detected.update(x=fitted['x'],y=fitted['y'],width=fitted['width'],length=4.8,
                                        fitted=True,physical_width=fitted['physical_width'],range_censored=False,
                                        body_range=True,body_center_y=fitted['body_center_y'],
                                        body_yaw=fitted['body_yaw'],pose_length=fitted['pose_length'],
                                        pose_width=fitted['pose_width'])
                for part in obstacles:
                    bx,by,bw,bh=part['box']
                    if (part['kind']!='bike' or part['material'] not in ('sport','delivery')
                            or part['material_error']>.025 or part['component_fill']<.3
                            or bh<6 or bw<4 or by+bh>=176 or part['y']>24):continue
                    if any(o['kind']=='bike' and
                        max(0,min(bx+bw,o['box'][0]+o['box'][2])-max(bx,o['box'][0]))*
                        max(0,min(by+bh,o['box'][1]+o['box'][3])-max(by,o['box'][1]))/max(1,bw*bh)>.25
                        for o in learned):continue
                    heading=math.atan(2*self.road[0]*max(3.,part['y'])+self.road[1])
                    pose=fit_vehicle(part['box'],part['material'],heading)
                    if pose is None or pose['fit_error']>.04 or not .3<pose['y']<14:continue
                    # A well-resolved public body part supplies a near
                    # motorcycle safeguard when the neural box is absent.
                    backup=dict(part,x=float(pose['x']),y=float(pose['y']),width=float(pose['width']),
                        physical_width=float(pose['physical_width']),length=float(pose['length']),
                        body_center_y=pose['center_y'],body_yaw=pose['yaw'],
                        pose_length=pose['length'],pose_width=pose['physical_width'],
                        fitted=True,body_range=True,appearance_confirmed=True,
                        range_censored=False,colour_fallback=True,score=.8)
                    learned.append(backup)
                obstacles=learned
            else:
                obstacles = self.fuse_obstacles(obstacles, learned) if self.detector_mode != 'full' else learned
        self.obstacles = obstacles
        rr, gg, bb = im.transpose(2, 0, 1)
        upper = self.pixel_y < 62
        red_pixels = (rr > 145) & (gg < rr*.28) & (bb < rr*.25) & upper
        green_pixels=(gg > 130) & (rr < gg*.28) & (bb < gg*.35) & upper
        red,green=self.observe_lights(red_pixels,green_pixels)
        self.signal_distance=self.light_distance
        transverse = []
        ground_along = cv2.morphologyEx(luminance, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
        stop_paint = luminance > ground_along*1.6+2
        for i, y in enumerate(self.ys):
            region = np.abs(self.xs-self.center(y)) < self.half_width-.5
            if region.sum() and stop_paint[i, region].mean() > .65:
                transverse.append(float(y))
        stop_distance = min(transverse) if transverse else None
        return confidence, red, green, stop_distance

    def associate_road_centres(self,ys,centres,paint_limit=None):
        """Resolve marker-identity jumps only where a prior road was observed."""
        self.road_mode_shift=0.;self.road_ambiguous=False
        if not self.road_initialized:return centres.copy()
        expected=self.center(ys)
        covered=(ys>=max(3.,self.path_y[0]))&(ys<=self.path_y[-1]-1.)
        near=covered&(ys<=12.)
        result=centres.copy()
        if near.sum()>=6:
            residual=result[near]-expected[near]
            median=float(np.median(residual));mad=float(np.median(np.abs(residual-median)))
            mode=round(median/self.half_width)
            if paint_limit is not None and mode and abs(median-mode*self.half_width)<.8 and mad<.5:
                region=covered&(ys<=(paint_limit if paint_limit is not None else 18.))
                result[region]-=mode*self.half_width
                self.road_mode_shift=mode*self.half_width
            self.road_ambiguous=bool(np.mean(np.abs(result[near]-expected[near])>2.)>.4)
        gain=1-math.exp(-self.step_dt/.12)
        weight=(1-gain)*np.clip((18.-ys)/6.,0,1)*covered
        return result*(1-weight)+expected*weight

    def observe_lights(self, red_pixels, green_pixels):
        """Associate the nearest light; a distant red must not mask a near green."""
        candidates=[]
        for state,mask in (('red',red_pixels),('green',green_pixels)):
            _,_,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
            for stat,(u,v) in zip(stats[1:],centers[1:]):
                x,y,w,h,area=stat
                if area<2 or w>25 or h>25:continue
                q=(v-90)/self.focal
                # The luminous panel centre is below the 3.6m pole top.
                height=2.97
                depth=(1.5-height)*(self.cos-q*self.sin)/(q*self.cos+self.sin)
                if 3<depth<80:
                    lateral=(u-160)*(depth*self.cos+(1.5-height)*self.sin)/self.focal
                    road_x=float(self.center(depth))
                    road_slope=float(2*self.road[0]*depth+self.road[1])
                    side=(lateral-road_x)/math.sqrt(1+road_slope*road_slope)
                    # Across a hairpin the same panel may be visible long
                    # before its approach road. It must adjoin observed road.
                    if depth>self.path_y[-1]+3 or abs(side-(self.half_width+1.))>2.5:
                        continue
                    candidates.append((float(depth),state,float(lateral)))
        selected=None
        if self.light_distance is not None:
            matching=[c for c in candidates if abs(c[0]-self.light_distance)<12
                      and (self.light_lateral is None or abs(c[2]-self.light_lateral)<6)]
            if matching:selected=min(matching,key=lambda c:abs(c[0]-self.light_distance))
        elif candidates:selected=min(candidates)
        if selected is None:return False,False
        self.light_distance,self.light_state,self.light_lateral=selected
        self.light_hits+=1
        return selected[1]=='red',selected[1]=='green'

    @staticmethod
    def fuse_obstacles(colour_obstacles, learned):
        """Retain proven car geometry; replace bike parts with learned bodies."""
        bikes = [o for o in learned if o['kind'] == 'bike']
        retained = []
        for old in colour_obstacles:
            x,y,w,h = old['box']
            duplicated = False
            for bike in bikes if old['kind'] == 'bike' else ():
                bx,by,bw,bh = bike['box']
                overlap = max(0,min(x+w,bx+bw)-max(x,bx))*max(0,min(y+h,by+bh)-max(y,by))
                if overlap/max(1,w*h) > .5:
                    duplicated = True
                    break
            if not duplicated:
                retained.append(old)
        return retained+bikes

    def confirm_edge_vehicles(self,rgb,detections):
        """Reject road-edge fragments before they can mask lane markings."""
        confirmed=[]
        for detection in detections:
            x1,y1,x2,y2=detection['box']
            side_clip=x1<2 or x2>318
            bike=detection['class_id']==1
            if not bike and x2-x1>=260:
                # At night a wide grass patch can be labelled as a near car.
                # Check the same blue/warm illumination range used by road
                # perception, while preserving supported public car colours.
                start=max(70,int(y1)) if y2>=176 else max(70,int((y1+y2)/2))
                end=176 if y2>=176 else int(y2)
                lower=rgb[start:end,max(8,int(x1)):min(312,int(x2))].astype(float)
                if lower.size:
                    r,g,b=lower.transpose(2,0,1)
                    night=float(np.median(rgb[5:35,::8].mean(axis=2)))<35.
                    grass=((r<.8*g)&(b<1.13*g)) if night else ((g>1.25*r)&(g>1.25*b))
                    if grass.mean()>(.95 if y2>=176 else .8):
                        supported=False
                        if night:
                            sample=lower[::4,::4]
                            for colour in ((65,125,195),(205,210,220),(225,160,55),(60,155,185),(185,85,55)):
                                material=np.array(colour,dtype=float)
                                grey=material@np.array([.299,.587,.114])
                                material=grey+.6*(material-grey)
                                if (self.night_material(sample,material,.02)&grass[::4,::4]).mean()>.02:
                                    supported=True;break
                        if not supported:continue
            low_car_fragment=not bike and y1>=85 and x2-x1<80
            if side_clip and (bike or low_car_fragment):
                established=False
                for track in self.planner.tracks:
                    if track['kind']!=('bike' if bike else 'car') or track['hits']<3 or track['missed']>.5 or not track.get('appearance_confirmed'):continue
                    tx,ty,tw,th=track['box']
                    overlap=max(0,min(x2,tx+tw)-max(x1,tx))*max(0,min(y2,ty+th)-max(y1,ty))
                    if overlap/max(1,(x2-x1)*(y2-y1))>.3:established=True;break
                if not established:
                    # All public car bodies are at least 1.45m high. A first
                    # box entirely below row85 at the side cannot establish
                    # their front range from this 1.5m camera. It is usually
                    # paint/curb, or an unlocalisable lower body fragment.
                    if low_car_fragment:continue
                    patch=rgb[max(0,int(y1)):min(180,int(y2)),max(0,int(x1)):min(320,int(x2))].astype(np.float32)
                    support=np.zeros(patch.shape[:2],bool)
                    # Public bike body colours under the range of blue ambient
                    # and warm street lighting. Paint and grass alone must not
                    # establish a motorcycle from a clipped neural box.
                    for colour in ((220,60,45),(60,170,110),(65,180,120)):
                        support |= self.night_material(patch,np.array(colour),.04)
                    if support.sum()<max(3,support.size*.003):continue
            confirmed.append(detection)
        return confirmed

    def learned_obstacles(self, rgb):
        """Full visible boxes to ground contacts; no training labels at runtime."""
        obstacles = []
        for detection in self._detections if self._detections is not None else self.confirm_edge_vehicles(rgb,self.detector.detect(rgb)):
            x1, y1, x2, y2 = detection['box']
            if y2 < 65:
                continue
            bottom = min(179., y2-1.)
            left, distance = self.ground(x1, bottom)
            right, _ = self.ground(x2, bottom)
            center_x = (left+right)/2
            lateral = center_x-float(self.center(distance))
            width = right-left
            far_reliable=distance<=55 or (detection['score']>=.5 and y2-y1>=5 and x1>=2 and x2<=318)
            detection_range=110. if self.planner.race_mode else 85.
            if .3 < distance < detection_range and far_reliable and width > .12 and abs(lateral) < self.half_width+1.:
                bike = detection['class_id'] == 1
                # A full box includes near and far corners at different depths.
                # Projecting both at its bottom exaggerates the width of a
                # long vehicle beside us. Bound it by the public dimensions,
                # allowing the observed road heading to include corner sweep.
                heading = math.atan(2*self.road[0]*distance+self.road[1])
                q=(y1-90)/self.focal
                height=1.5-distance*(self.sin+q*self.cos)/max(.2,self.cos-q*self.sin)
                length=2.2 if bike else (5. if height<2.4 else (9.5 if height<3.6 else 13.))
                body_width=1.15 if bike else (2.1 if height<2.4 else 2.7)
                physical_bound=body_width*abs(math.cos(heading))+length*abs(math.sin(heading))
                if width > physical_bound:
                    width = physical_bound
                    # For a vehicle entirely to one side, the outer edge is
                    # the near corner; the inner edge can be at its far end.
                    # Keep that near edge when removing perspective widening.
                    if right < 0:
                        center_x = left+width/2
                    elif left > 0:
                        center_x = right-width/2
                pose=None
                fit_x1=0 if x1<2 else int(x1)
                fit_x2=320 if x2>318 else int(x2)
                fit_y1=0 if y1<2 else int(y1)
                fit_y2=180 if y2>178 else int(y2)
                fit_box=(fit_x1,fit_y1,fit_x2-fit_x1,fit_y2-fit_y1)
                known_large=False
                for tracked in self.planner.tracks:
                    if not tracked.get('large_body_observed') or tracked.get('missed',0.)>.2:continue
                    tx,ty,tw,th=tracked['box']
                    overlap=max(0.,min(x2,tx+tw)-max(x1,tx))*max(0.,min(y2,ty+th)-max(y1,ty))
                    union=(x2-x1)*(y2-y1)+tw*th-overlap
                    if overlap/max(1.,union)>.15:known_large=True;break
                if bike and distance<14 and y2-y1>=15:
                    box=fit_box
                    poses=[fit_vehicle(box,model,heading) for model in ('full_sport','full_delivery')]
                    poses=[p for p in poses if p is not None and p['fit_error']<.08]
                    if poses:
                        pose=min(poses,key=lambda p:p['fit_error'])
                        center_x,distance,width=pose['x'],pose['y'],pose['width']
                elif (not bike and known_large and distance<14 and height>=2.4 and detection['score']>=.8
                      and (x1<2 or x2>318) and y2<177 and y2-y1>=40):
                    # A tall cropped body's inner image edge is often its
                    # FAR corner. Ground-projecting the entire box at its
                    # bottom invents a car intruding into our path.
                    box=fit_box
                    poses=[fit_vehicle(box,model,heading) for model in ('truck','bus')]
                    poses=[p for p in poses if p is not None and p['fit_error']<.015 and abs(p['yaw']-heading)<.25]
                    if poses:
                        # Retain the closest plausible body, rather than
                        # treating the more distant long-body fit as certain.
                        pose=min(poses,key=lambda p:abs(p['x']))
                        center_x,distance,width=pose['x'],pose['y'],max(body_width,pose['width'])
                obstacles.append(dict(x=float(center_x), y=float(distance), width=float(max(.65,width)),
                    material='learned_motorcycle' if bike else 'learned_vehicle', kind='bike' if bike else 'car',
                    length=length,physical_width=body_width,
                    body_range=pose is not None,
                    body_center_y=pose['center_y'] if pose is not None else None,
                    body_yaw=pose['yaw'] if pose is not None else None,
                    pose_length=pose['length'] if pose is not None else None,
                    pose_width=pose['physical_width'] if pose is not None else None,
                    appearance_confirmed=bool(bike or (x1>=2 and x2<=318 and y1<85) or
                                              (y1<75 and x2-x1>25 and y2-y1>25)),
                    range_censored=bool(pose is None and (y2>=176 or x1<2 or x2>318)),
                    position_margin=(.65 if x1<2 or x2>318 else .25) if bike else .15,
                    score=detection['score'], box=(int(x1),int(y1),int(x2-x1),int(y2-y1))))
        return obstacles

    def control(self, rgb, speed_kmh, steering_deg, dt=.02):
        dt = float(np.clip(dt, .001, .25))
        if self.bright_scene is None:
            # Sky pixels avoid headlamps/vehicle paint. The simulator holds
            # illumination constant for the lap; latch it to prevent flicker.
            self.bright_scene=bool(float(np.median(rgb[5:35,::8].mean(axis=2)))>=35.)
        self.planner.predict_merging_front=self.bright_scene
        self.step_dt=dt
        # Budget the extra distance travelled between irregular camera updates.
        overrun = max(0., dt - .045)
        self.frame_lag = max(self.frame_lag * math.exp(-dt/.45), min(.16, overrun))
        speed = max(0., float(speed_kmh))/3.6
        # Keep the established narrow-road controller; enable the corner
        # calibration only after camera-measured normal width leaves room.
        if self.corner_lane_width is not None:
            if self.corner_lane_width>=4.05:self.planner.corrected_motion=True
            elif self.corner_lane_width<=3.95:self.planner.corrected_motion=False
        ego_x,ego_y,yaw=self.planner.frame_motion(speed,steering_deg,dt)
        self.road_memory.predict(*self.planner.ego_motion(speed,steering_deg,dt))
        self.surface.predict(*self.planner.ego_motion(speed,steering_deg,dt))
        if self.light_distance is not None:
            if self.light_lateral is None:self.light_distance-=ego_y
            else:
                px=self.light_lateral-ego_x;py=self.light_distance+1.2-ego_y
                self.light_lateral=px*math.cos(yaw)-py*math.sin(yaw)
                self.light_distance=px*math.sin(yaw)+py*math.cos(yaw)-1.2
            if self.light_distance < -4:
                self.light_distance=self.light_state=None
                self.light_lateral=None
                self.light_hits=0
                self.signal_red=False
                self.light_trigger_age=None
        # Predict the last observed path into the current camera frame. During
        # an occlusion a stale body-frame path would keep turning indefinitely.
        px, py = self.path_x-ego_x, self.path_y+1.2-ego_y
        nx = px*math.cos(yaw)-py*math.sin(yaw)
        ny = px*math.sin(yaw)+py*math.cos(yaw)-1.2
        order = np.argsort(ny)
        self.path_y, self.path_x = ny[order], nx[order]
        if self.pose_anchored:
            ly=np.arange(-2.,7.1,.5);lx=np.polyval(self.road,ly)-ego_x
            py=ly+1.2-ego_y
            rx=lx*math.cos(yaw)-py*math.sin(yaw);ry=lx*math.sin(yaw)+py*math.cos(yaw)-1.2
            predicted=np.polyfit(ry,rx,2)
        else:
            predicted,_=self.fit_road_curve(self.path_y,self.path_x)
        if predicted is not None:self.road=predicted
        if self.circle_pose is not None:
            cx,cy,radius,sign=self.circle_pose;cx-=ego_x;py=cy+1.2-ego_y
            self.circle_pose=np.array([cx*math.cos(yaw)-py*math.sin(yaw),cx*math.sin(yaw)+py*math.cos(yaw)-1.2,radius,sign])
            self.circle_travel+=speed*dt
        confidence, red, green, stop_line = self.perceive(rgb)
        self.road_memory.observe(self.trusted_markings,confidence)
        memory_pose=self.road_memory.local()
        remembered_pose=memory_pose if self.planner.corrected_motion else None
        # The accumulated paint map is primarily needed through sharp turns.
        # On visible straights use fresh camera geometry, avoiding old lateral
        # map errors that turn an adjacent car into a fictitious lead vehicle.
        memory_bend=0. if memory_pose is None else abs(2*memory_pose[2][0]/(1+memory_pose[2][1]**2)**1.5)
        fresh_bend=abs(2*self.road[0]/(1+self.road[1]**2)**1.5)
        if not self.circle_active and memory_bend<.006 and fresh_bend<.006:
            remembered_pose=None
        if remembered_pose is not None and self.planner.corrected_motion:
            _,_,local_road,_=remembered_pose
            correction=float(np.clip(np.polyval(local_road,3.)-float(self.center(3.)),-1.2,1.2))
            if not self.circle_active:
                self.path_x+=correction*np.clip((10.-self.path_y)/7.,0.,1.)
                self.road=local_road
        if self.light_lateral is not None and self.light_distance is not None:
            y=self.light_distance;slope=float(2*self.road[0]*y+self.road[1])
            side=(self.light_lateral-float(self.center(y)))/math.sqrt(1+slope*slope)
            if y>self.path_y[-1]+5 or abs(side-(self.half_width+1.))>4.:
                self.signal_red=False
                self.light_distance=self.light_lateral=self.light_state=None
                self.light_hits=0;self.light_trigger_age=None
                self.stop_distance=self.stop_candidate=None
                red=green=False
        if red:
            self.signal_red = True
        self.green_frames = self.green_frames+1 if green and not red else 0
        if self.green_frames >= 2:
            self.signal_red = False
            self.light_trigger_age=None
        if self.signal_red:
            if self.stop_distance is not None:
                self.stop_distance = max(0., self.stop_distance-speed*dt)
            straight = abs(self.road[0]) < .008
            signal_near = self.signal_distance is not None and 5 < self.signal_distance-stop_line < 27 if stop_line is not None else False
            if stop_line is not None and stop_line < 26 and straight and signal_near:
                if self.stop_distance is not None or (self.stop_candidate is not None and abs(stop_line-self.stop_candidate) < 2):
                    self.stop_distance = stop_line if self.stop_distance is None else min(self.stop_distance, stop_line)
                self.stop_candidate = stop_line
            stop_line = self.stop_distance
            if self.light_distance is not None and self.light_hits>=3 and self.light_distance<45:
                virtual_line=max(0.,self.light_distance-18.)
                stop_line=virtual_line if stop_line is None else min(stop_line,virtual_line)
            trigger_near=(stop_line is not None and stop_line<10) or (
                self.light_distance is not None and self.light_hits>=3 and self.light_distance<24)
            if trigger_near:
                self.light_trigger_age=(self.light_trigger_age or 0.)+dt
            # Elapsed time cannot prove a hidden signal is green. Allow
            # only visibility creep, still behind the estimated stop line.
        else:
            self.stop_distance = self.stop_candidate = None
        sample_y=np.arange(3.,33.,.5)
        sample_x=np.asarray(self.center(sample_y))
        slopes=2*self.road[0]*sample_y+self.road[1]
        curvatures=2*self.road[0]/(1+slopes*slopes)**1.5
        preview_y=[];preview_h=[];preview_k=[]
        for py in (12.,18.,24.,32.,42.,55.,70.):
            use=np.abs(self.path_y-py)<6.
            if use.sum()<6 or np.ptp(self.path_y[use])<4.:continue
            poly=np.polyfit(self.path_y[use],self.path_x[use],2)
            error=np.sqrt(np.mean((np.polyval(poly,self.path_y[use])-self.path_x[use])**2))
            ps=2*poly[0]*py+poly[1];pk=2*poly[0]/(1+ps*ps)**1.5
            if error<.65 and abs(pk)<.14:
                preview_y.append(py);preview_h.append(math.atan(ps));preview_k.append(pk)
        def heading(y):
            if self.circle_active:
                cx,cy,radius,sign=self.circle_pose
                yy=np.clip(np.asarray(y),cy-.98*radius,cy+.98*radius)
                dx=sign*np.sqrt(np.maximum(.01,radius*radius-(yy-cy)**2))
                return np.arctan(-(yy-cy)/dx)
            y=np.asarray(y);near=np.arctan(2*self.road[0]*y+self.road[1])
            far=np.interp(y,preview_y,preview_h) if preview_y else near
            mix=np.clip((y-12.)/8.,0,1)
            return near*(1-mix)+far*mix
        def curve(y):
            if self.circle_active:return np.asarray(y)*0-self.circle_pose[3]/self.circle_pose[2]
            y=np.asarray(y);near=2*self.road[0]/(1+(2*self.road[0]*y+self.road[1])**2)**1.5
            far=np.interp(y,preview_y,preview_k) if preview_y else near
            mix=np.clip((y-12.)/8.,0,1)
            return near*(1-mix)+far*mix
        # Camera-row widths expand with heading; constrain the physical lane.
        physical_half=float(np.clip(self.half_width/math.sqrt(1+float(slopes[2])**2),3.6,5.))
        ego_pose=None
        if self.circle_active:
            cx,cy,radius,sign=self.circle_pose;rx,ry=-cx,-1.2-cy
            ego_pose=(sign*(math.hypot(rx,ry)-radius),math.atan2(-sign*ry,sign*rx))
            if self.circle_half_width is not None:physical_half=self.circle_half_width
        if remembered_pose is not None:
            ego_pose=remembered_pose[:2]
        self.select_passing_planner()
        wide_lane = self.planner.wide_lane
        self.planner.observed_lane_width=self.corner_lane_width
        cap=self.planner.update(self.obstacles,speed,float(steering_deg),dt,
            self.center,heading,curve,physical_half,confidence,self.lane_visibility,
            visible_horizon=float(self.path_y[-1]),pose_reliable=self.pose_reliable and not self.road_ambiguous,
            trusted_markings=self.trusted_markings,ego_pose=ego_pose)
        self.offset=self.planner.offset
        self.pass_offset=self.planner.target
        self.pass_remaining=0.
        if self.planner.active_id is not None:
            active=next((t for t in self.planner.tracks if t['id']==self.planner.active_id),None)
            if active:
                self.pass_remaining=max(0.,active['y']+active['length']+3.5)
                self.pass_kind,self.pass_speed=active['kind'],active['velocity']
        cruise=100.
        target_speed=min(cruise,cap*3.6)
        # Unknown road beyond the observed horizon must still leave braking
        # distance for a sharp turn. This reaches the API ceiling on a long
        # visible straight, rather than imposing a fixed day/night cruise.
        horizon=float(self.path_y[-1])
        available=max(0.,horizon-5.)
        visibility_cap=3.6*(math.sqrt((4.5*.2)**2+7.*7.+9.*available)-4.5*.2)
        target_speed=min(target_speed,visibility_cap)
        lane_error=self.planner.ego_lateral-self.planner.target
        road_angle=ego_pose[1] if ego_pose is not None else math.atan(float(self.road[1]))
        body_half=self.planner.EGO_HALF_WIDTH*abs(math.cos(road_angle))+2.6*abs(math.sin(road_angle))
        lane_margin=physical_half*.5-body_half-abs(lane_error)-.12
        corner_ready=bool(not self.planner.changing and confidence>=.55 and
                      lane_margin>.35 and abs(lane_error)<.45 and abs(road_angle)<.15)
        previous=getattr(self,'corner_budget',3.2)
        racing=self.planner.race_mode
        if racing:
            turn_sign=self.planner.info.get('local_corner_sign') or self.planner.corner_sign
            outer=bool(turn_sign and self.planner.target*(-turn_sign)>.4)
            reliable=confidence>.6 and self.pose_reliable and not self.road_ambiguous
            sharp=max(abs(float(curve(v))) for v in (4.,6.,8.))>.04
            desired_budget=(15.0 if outer and corner_ready else 13.0) if sharp else (21.0 if outer and corner_ready else 17.0)
            if wide_lane:desired_budget+=3.
            if self.planner.low_light:
                desired_budget=(5. if outer and corner_ready else 3.2) if sharp else (12. if outer and corner_ready else 8.)
            if not reliable:desired_budget=3.2
            self.corner_budget=min(desired_budget,previous+(desired_budget-previous)*(1-math.exp(-dt/.15)))
        else:
            self.corner_budget=(previous+(3.6-previous)*(1-math.exp(-dt/.5))) if corner_ready else 3.2
        braking_budget = 11. if wide_lane else 9.
        if self.planner.low_light:braking_budget=3.8
        for y,k in zip(sample_y,curvatures):
            # An inner lane has a smaller radius than the road centreline.
            adjusted=abs(k/max(.35,1-k*self.planner.target))
            corner_speed=math.sqrt(self.corner_budget/max(adjusted,.002))
            available=max(0.,y-4.-speed*(.2+self.frame_lag))
            target_speed=min(target_speed,3.6*math.sqrt(corner_speed**2+2*braking_budget*available))
        # Look farther ahead for braking, without using a global extrapolated
        # curve to steer or invent a corner behind an occluding vehicle.
        previews=[]
        for y in (12.,15.,18.,21.,24.,28.,32.,38.,44.,50.):
            use=np.abs(self.path_y-y)<(6. if y>25 else 5.)
            if use.sum()<6 or np.ptp(self.path_y[use])<5:continue
            poly=np.polyfit(self.path_y[use],self.path_x[use],2)
            error=float(np.sqrt(np.mean((np.polyval(poly,self.path_y[use])-self.path_x[use])**2)))
            slope=2*poly[0]*y+poly[1]
            k=2*poly[0]/(1+slope*slope)**1.5
            if error<.45 and abs(k)<.14:previews.append((y,float(k)))
        for (y,k),(ny,nk) in zip(previews,previews[1:]):
            if k*nk<=0 or abs(k)<.008 or abs(k-nk)>max(.03,.7*abs(k)):continue
            adjusted=abs(k/max(.35,1-k*self.planner.target))
            corner_speed=math.sqrt((self.corner_budget-.4)/max(adjusted,.002))
            available=max(0.,y-7.-speed*.25)
            target_speed=min(target_speed,3.6*math.sqrt(corner_speed**2+2*braking_budget*available))
        local_curve=max(abs(float(curve(6.))),abs(float(curve(12.))))
        fresh_curve,fresh_heading=observed_bend(self.trusted_markings,curve,heading)
        corner_bias=self.corner_line.update(fresh_curve,fresh_heading,physical_half,self.planner.lane,
            speed,dt,confidence,self.planner.changing,body_half,
            self.trusted_markings is not None and np.count_nonzero(self.trusted_markings[0]<=8.)>=7)
        if racing:corner_bias=0.  # use the larger-radius outer lane centre
        def driving_reference(future=0.):
            # Lead the moving lateral reference by the measured steering lag.
            # Decay this term as the tyres approach the selected path.
            lead=(0. if self.planner.low_light else .38 if wide_lane else .2)*min(1.,abs(lane_error)/.9) if racing and self.planner.changing else 0.
            return self.planner.reference(future+lead)+(0. if self.planner.changing else corner_bias)
        lookahead=float(np.clip(4.+.35*speed,5.,14.))
        if racing and not self.planner.low_light and self.planner.changing:lookahead=min(lookahead,7.5)
        lookahead=max(4.2,min(lookahead,math.sqrt(2.4/max(.002,local_curve))))
        # Predict the pose at the steering actuator/transport delay.
        delay=.18 + self.frame_lag
        advance=speed*delay
        actual_k=math.tan(float(steering_deg)*.4/30)/3.24
        future_y=lookahead+advance
        future_offset=float(driving_reference(delay+lookahead/max(4.,speed)))
        target_x=float(self.center(future_y))+future_offset*math.sqrt(1+float(np.interp(future_y,sample_y,slopes))**2)
        target_y=future_y
        near_k=float(curve(3.))
        required_k=abs(near_k/max(.2,1-near_k*self.planner.target))
        arc_feasible=required_k<=math.tan(.4)/3.24
        curved_transfer=bool(local_curve>.02 and (self.planner.changing or (confidence>.5 and arc_feasible)))
        if curved_transfer:
            grid=np.arange(-3.,max(4.,min(35.,float(self.path_y[-1])))+.001,.2)
            xx=np.asarray(self.center(grid))
            road_arc=np.r_[0.,np.cumsum(np.hypot(np.diff(xx),np.diff(grid)))];origin=int(np.argmin(abs(grid)))
            future=delay+np.maximum(0.,road_arc-road_arc[origin])/max(4.,speed)
            for _ in range(2):
                _,_,arc,anchor=offset_target(grid,xx,driving_reference(future),lookahead+advance)
                future=delay+np.maximum(0.,arc-arc[anchor])/max(4.,speed)
            target_x,target_y,_,_=offset_target(grid,xx,driving_reference(future),lookahead+advance)
        hull_target_x,hull_target_y=target_x,target_y
        rear_corner_reference=False
        if self.planner.corrected_motion and self.circle_active and not self.planner.changing:
            rear_target=self.planner.rear_circle_target(target_x,target_y,self.circle_pose)
            if rear_target is not None:
                target_x,target_y=rear_target;rear_corner_reference=True
        if self.planner.corrected_motion:
            delay_x,delay_y,angle=self.planner.ego_motion(speed,steering_deg,delay)
            tx=target_x-delay_x;ty=target_y-delay_y
            local_x=tx*math.cos(angle)-ty*math.sin(angle)-1.2*math.sin(angle)
            local_y=tx*math.sin(angle)+ty*math.cos(angle)+1.2*math.cos(angle)
        else:
            tx=target_x-.5*actual_k*advance*advance;ty=target_y-advance;angle=actual_k*advance
            local_x=tx*math.cos(angle)-ty*math.sin(angle)
            local_y=tx*math.sin(angle)+ty*math.cos(angle)+1.2
        if rear_corner_reference:local_y+=1.64
        curvature=2*local_x/max(4.,local_x*local_x+local_y*local_y)
        steer=float(np.clip(math.atan(3.24*curvature)/.4*30,-30,30))
        merge_budget=((26. if wide_lane else 25.) if reliable and local_curve<.02 else (self.corner_budget if reliable else 3.2)) if racing else (7.5 if self.planner.straight_overtake else (3.0 if local_curve>.04 else 4.8))
        if self.planner.low_light:merge_budget=18. if reliable and local_curve<.02 else 3.2
        target_speed=min(target_speed,3.6*math.sqrt((merge_budget if self.planner.changing else max(3.5,self.corner_budget))/max(abs(curvature),.002)))
        # Keep the entire chassis inside the selected lane. Only outward
        # heading/drift consumes this margin; adjacent cars do not set it.
        lane_error=self.planner.ego_lateral-self.planner.target
        slope0=math.tan(ego_pose[1]) if ego_pose is not None else float(self.road[1])
        road_angle=math.atan(slope0)
        body_half=self.planner.EGO_HALF_WIDTH*abs(math.cos(road_angle))+2.6*abs(math.sin(road_angle))
        lane_margin=physical_half*.5-body_half-abs(lane_error)-.12
        outward=-math.sin(road_angle)*np.sign(lane_error)
        tracking_cap=100.
        straight_edge_drift=(racing and not self.planner.changing and local_curve<.012
            and abs(self.planner.ego_lateral)>physical_half*.5+.25)
        if (not racing or straight_edge_drift) and self.planner.elapsed>=self.planner.duration and outward>.025 and (local_curve>.012 or wheel_edge_feedback(self.planner.ego_lateral,road_angle,physical_half)!=0.):
            tracking_cap=max(18.,3.6*max(.08,lane_margin)/(.5*outward))
            target_speed=min(target_speed,tracking_cap)
        if confidence<.25:
            target_speed=min(target_speed,24.)
        escape_steering=0.
        if racing and speed<5. and local_curve<.02 and abs(lane_error)>.4 and confidence>.55 and self.pose_reliable:
            escape_steering=float(np.clip(-10.*lane_error,-18.,18.))
            steer=float(np.clip(steer+escape_steering,-30.,30.))
        outer_correction=0.
        inside_body=any(t['x']*self.planner.lane<0 and -15.<t['y']<5.
            and t['y']+t.get('length',0.)>-4. and t.get('hits',0)>=8
            and t.get('missed',0.)<1.2 for t in self.planner.tracks)
        if (not racing and self.bright_scene and local_curve>.02 and near_k*self.planner.lane<0
            and not self.circle_active and inside_body
            and not self.planner.changing and confidence>.5):
            outer_correction=self.planner.lane*float(np.clip(-5.*lane_error*self.planner.lane,0.,3.))
            steer=float(np.clip(steer+outer_correction,-30.,30.))
        wheel_margin=None;edge_steering=0.
        if memory_pose is not None:
            lateral,angle=memory_pose[:2]
            wheel_margin=physical_half-abs(lateral)-1.10*abs(math.cos(angle))-1.64*abs(math.sin(angle))-.20
            edge_steering=wheel_edge_feedback(lateral,angle,physical_half)
            steer=float(np.clip(steer+edge_steering,-30.,30.))
        # Allow for the tyre sweep during one steering response on a fast bend.
        # The continuation of this bend must be visible in the camera fit.
        edge_margin = .50 if racing else .60
        if racing and not (wide_lane or self.planner.low_light) and local_curve > .018 and speed > 6.:
            edge_margin += min(0.5, 0.15 * speed * min(.25, abs(math.sin(road_angle)) + local_curve * 1.64))
        steer,target_speed,surface_guard=self.surface.guard(speed,steering_deg,steer,target_speed,margin=edge_margin)
        near_body_cap,near_body_events=self.planner.near_body_cap(speed,steer,heading)
        cap=near_body_cap*3.6
        if near_body_events:self.body_brake_hold=.20;self.body_brake_cap=cap
        else:self.body_brake_hold=max(0.,self.body_brake_hold-dt)
        if self.body_brake_hold>0.:cap=min(cap,self.body_brake_cap)
        target_speed=min(target_speed,cap)
        visibility_creep=False
        if self.signal_red:
            unsignalled_speed=target_speed
            target_speed=min(target_speed,40. if self.signal_distance is not None and self.signal_distance>35 else 30.)
            if stop_line is not None:
                target_speed=min(target_speed,3.6*math.sqrt(4.*max(0.,stop_line-7.-speed*.25)))
                if stop_line<6.5: target_speed=0.
                if not red and self.light_trigger_age is not None and self.light_trigger_age>3.2 and stop_line>3.:
                    visibility_creep=True
                    target_speed=min(unsignalled_speed,1.5)
        self.diagnostics=dict(near_body_events=near_body_events,surface_guard=surface_guard,road=self.road.tolist(),confidence=confidence,offset=self.offset,
            wheel_margin_m=wheel_margin,wheel_edge_steering_deg=edge_steering,
            bright_scene_for_merge=self.bright_scene,outer_corner_correction_deg=outer_correction,
            low_speed_escape_steering_deg=escape_steering,
            road_memory=dict(points=len(self.road_memory.points),used=remembered_pose is not None,
                fit_error_m=None if remembered_pose is None else remembered_pose[3]),
            corner_line=dict(phase=self.corner_line.phase,bias_m=corner_bias,turn_sign=self.corner_line.sign),
            desired_offset=self.planner.target,pass_remaining=self.pass_remaining,pass_offset=self.pass_offset,
            obstacles=self.obstacles,red=self.signal_red,signal_visibility_creep=visibility_creep,stop_line=stop_line,cruise_kmh=cruise,
            planner=self.planner.info,lane_margin=lane_margin,lane_tracking_cap_kmh=tracking_cap,
            corner_acceleration_budget=self.corner_budget,corner_speed_boost_ready=corner_ready,
            target_point_camera_metres=[hull_target_x,hull_target_y],curved_transfer=curved_transfer,
            rear_target_point_camera_metres=[target_x,target_y] if rear_corner_reference else None,
            rear_corner_reference=rear_corner_reference,
            calibrated_corner_model=self.planner.corrected_motion,observed_normal_lane_width_m=self.corner_lane_width,
            close_front_escape=self.planner.escape_active,circle_active=getattr(self,'circle_active',False),circle_travel_m=self.circle_travel,
            circle_source=getattr(self,'circle_source','none'),
            centre_paint_rows=0 if self.trusted_markings is None else len(self.trusted_markings[0]),
            visible_road_metres=horizon,visibility_cap_kmh=visibility_cap,
            pose_anchored=self.pose_anchored,pose_reliable=self.pose_reliable,
            road_mode_shift=self.road_mode_shift,road_ambiguous=self.road_ambiguous,
            detector=self.detector_mode if self.detector is not None else 'legacy')
        return [steer,float(np.clip(target_speed,0,100))]

    def debug_image(self, rgb):
        view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for o in self.obstacles:
            x, y, w, h = o['box']
            cv2.rectangle(view, (x, y), (x+w, y+h), (0, 0, 255), 1)
        for y in np.arange(3., 32., .5):
            for offset, color in ((-self.half_width, (255, 0, 0)), (self.half_width, (255, 0, 0)), (self.offset, (0, 255, 255))):
                x = self.center(y)+offset
                depth = y*self.cos+1.5*self.sin
                u = int(160+self.focal*x/depth)
                v = int(90+self.focal*(1.5*self.cos-y*self.sin)/depth)
                cv2.circle(view, (u, v), 1, color, -1)
        cv2.putText(view, f'offset {self.offset:.1f} red {self.signal_red}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1)
        return view
