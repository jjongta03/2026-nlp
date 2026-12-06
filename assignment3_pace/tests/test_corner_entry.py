import unittest
import math
import numpy as np
from road_markings import boundary_circle,circle_profile
from motion_planner import MotionPlanner
from driving import CameraDriver


class BoundaryCornerTests(unittest.TestCase):
    def scene(self,sign=1):
        xs=np.arange(-18.,18.01,.12);ys=np.arange(3.,14.01,.5)
        xx,yy=np.meshgrid(xs,ys);circle=np.array([-sign*7.5,.6,10.,sign])
        radius=np.hypot(xx-circle[0],yy-circle[1]);free=(radius>5.6)&(radius<14.4)
        depth=yy*np.cos(np.deg2rad(8))+1.5*np.sin(np.deg2rad(8))
        valid=abs(xx)<np.tan(np.deg2rad(40))*depth
        free &= valid
        prior=circle_profile(circle)[0]
        return circle,free.astype(np.uint8),valid,np.zeros_like(free),xs,ys,prior

    def test_paired_partial_edges_recover_left_and_right_corner(self):
        for sign in (-1,1):
            truth,free,valid,blocked,xs,ys,prior=self.scene(sign)
            observed,width=boundary_circle(free,valid,blocked,xs,ys,prior,4.5)
            self.assertIsNotNone(observed)
            self.assertTrue(np.allclose(observed,truth,atol=.3),(observed,truth))
            self.assertAlmostEqual(width,4.4,delta=.15)

    def test_occlusion_fill_is_never_used_as_a_fresh_edge(self):
        _,free,valid,blocked,xs,ys,prior=self.scene()
        observed,_=boundary_circle(free,valid,np.ones_like(blocked),xs,ys,prior,4.4)
        self.assertIsNone(observed)

    def test_straight_road_does_not_invent_a_turn(self):
        _,free,valid,blocked,xs,ys,_=self.scene()
        free=((abs(xs[None,:]-2.2)<4.4)&valid).astype(np.uint8)
        self.assertIsNone(boundary_circle(free,valid,blocked,xs,ys,np.array([0.,0.,2.2]),4.4)[0])

    def test_wrong_branch_prior_rejects_a_parallel_corner(self):
        _,free,valid,blocked,xs,ys,prior=self.scene();prior=prior.copy();prior[2]+=3.
        self.assertIsNone(boundary_circle(free,valid,blocked,xs,ys,prior,4.4)[0])

    def test_single_long_visible_edge_uses_known_normal_width(self):
        truth,free,valid,blocked,xs,ys,prior=self.scene()
        blocked[:,xs<0.]=True
        observed,width=boundary_circle(free,valid,blocked,xs,ys,prior,4.4)
        self.assertIsNotNone(observed)
        self.assertAlmostEqual(observed[2],truth[2],delta=.3)
        self.assertEqual(width,4.4)

    def test_supported_turn_with_short_forward_depth_keeps_its_arc(self):
        circle=np.array([-7.,-4.,10.,1.])
        profile=circle_profile(circle,minimum_horizon=5.)
        self.assertIsNotNone(profile)
        _,y,x=profile
        self.assertTrue((y<circle[1]+circle[2]).all())
        self.assertTrue(np.allclose(np.hypot(x-circle[0],y-circle[1]),circle[2]))


class BodyMotionTests(unittest.TestCase):
    def test_narrow_road_keeps_original_light_motion(self):
        d=CameraDriver(use_detector=False);d.corner_lane_width=3.7
        d.light_distance=30.;d.light_lateral=5.3;d.light_hits=5
        d.perceive=lambda _:(1.,False,False,None)
        speed=10.;dt=.06;steering=10.;yaw=math.tan(steering*.4/30)/3.24*speed*dt
        px,py=5.3,30.+1.2-speed*dt
        d.control(np.zeros((180,320,3),np.uint8),speed*3.6,steering,dt)
        self.assertFalse(d.planner.corrected_motion)
        self.assertAlmostEqual(d.light_lateral,px*math.cos(yaw)-py*math.sin(yaw))
        self.assertAlmostEqual(d.light_distance,px*math.sin(yaw)+py*math.cos(yaw)-1.2)

    def test_unknown_width_keeps_legacy_and_confirmed_width_enables_model(self):
        d=CameraDriver(use_detector=False);d.perceive=lambda _:(1.,False,False,None)
        image=np.zeros((180,320,3),np.uint8)
        d.control(image,0.,0.);self.assertFalse(d.planner.corrected_motion)
        d.corner_lane_width=4.5;d.control(image,0.,0.);self.assertTrue(d.planner.corrected_motion)
        d.corner_lane_width=4.;d.control(image,0.,0.);self.assertTrue(d.planner.corrected_motion)
        d.corner_lane_width=3.8;d.control(image,0.,0.);self.assertFalse(d.planner.corrected_motion)

    def test_rear_reference_produces_the_requested_steady_circle_curvature(self):
        for steering in (-22.,-10.,10.,22.):
            k=math.tan(steering*.4/30)/3.24
            x,y,_=MotionPlanner.ego_motion(5.,steering,1.)
            circle=np.array([1/k,-2.84,math.hypot(1/k,1.64),-np.sign(k)])
            rx,ry=MotionPlanner.rear_circle_target(x,y-1.2,circle)
            rear_y=ry+1.2+1.64
            pursuit=2*rx/(rx*rx+rear_y*rear_y)
            self.assertAlmostEqual(pursuit,k,places=10)

    def test_invalid_tiny_reference_does_not_generate_nan(self):
        self.assertIsNone(MotionPlanner.rear_circle_target(0.,0.,np.array([0.,0.,1.,1.])))

    def test_straight_and_standstill_are_unchanged(self):
        self.assertEqual(MotionPlanner.ego_motion(5.,0.,.2),(0.,1.,0.))
        self.assertEqual(MotionPlanner.ego_motion(0.,30.,.2),(0.,0.,0.))

    def test_left_and_right_are_mirrored(self):
        left=MotionPlanner.ego_motion(5.,-22.,.18)
        right=MotionPlanner.ego_motion(5.,22.,.18)
        self.assertTrue(np.allclose(left,[-right[0],right[1],-right[2]]))

    def test_two_half_steps_form_the_same_rigid_motion(self):
        x,y,a=MotionPlanner.ego_motion(5.,22.,.1)
        composed=(x+x*math.cos(a)+y*math.sin(a),y-x*math.sin(a)+y*math.cos(a),2*a)
        self.assertTrue(np.allclose(composed,MotionPlanner.ego_motion(5.,22.,.2),atol=1e-12))

    def test_fixed_rotation_centre_does_not_drift_in_camera_tracking(self):
        for steering in (-22.,22.):
            k=math.tan(steering*.4/30)/3.24;p=MotionPlanner()
            p.tracks=[dict(id=1,x=1/k,y=-2.84,width=2.,length=8.,kind='car',
                           velocity=0.,age=1.,missed=0.,hits=10,box=(1,1,3,3))]
            predicted=p.track([],5.,steering,.06,lambda y:0.)[0]
            self.assertAlmostEqual(predicted['x'],1/k,places=10)
            self.assertAlmostEqual(predicted['y'],-2.84,places=10)

    def test_body_displacement_matches_unmodified_car_physics(self):
        from Box2D.b2 import world
        from gymnasium.envs.box2d.car_dynamics import Car
        class Tile:road_friction=1.
        for command in (-22.,22.):
            w=world(gravity=(0,0));car=Car(w,0,0,0);tile=Tile();errors=[];old_errors=[]
            for wheel in car.wheels:wheel.tiles.add(tile)
            try:
                for step in range(420):
                    before=np.array(car.hull.position,float);angle=car.hull.angle
                    forward=car.hull.GetWorldVector((0,1));v=car.hull.linearVelocity
                    speed=float(forward[0]*v[0]+forward[1]*v[1])
                    measured=-sum(q.joint.angle for q in car.wheels[:2])/2/.4*30
                    dx,dy,_=MotionPlanner.ego_motion(speed,measured,.02)
                    pedal=float(np.clip((20-speed*3.6)/15.,-1,1))
                    car.gas(max(0.,pedal));car.brake(max(0.,-pedal)*.3);car.steer(-command*.4/30)
                    car.step(.02);w.Step(.02,180,60)
                    delta=np.array(car.hull.position,float)-before
                    actual=[delta[0]*math.cos(angle)+delta[1]*math.sin(angle),-delta[0]*math.sin(angle)+delta[1]*math.cos(angle)]
                    if step>300:
                        errors.append(np.linalg.norm(np.array(actual)-[dx,dy]))
                        old_errors.append(np.linalg.norm(np.array(actual)-[0.,speed*.02]))
                self.assertLess(np.mean(errors),.002)
                self.assertLess(np.mean(errors),np.mean(old_errors)*.1)
            finally:car.destroy()


if __name__=='__main__':unittest.main()
