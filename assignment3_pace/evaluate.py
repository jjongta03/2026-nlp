"""Local camera-only policy evaluation. This file is never imported by the policy.

python evaluate.py --seeds 1234 42 --steps 15000
Uses simulation time for repeatable development; launch.py verifies real-time I/O.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import deque

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
sys.path.insert(0, str(Path(__file__).resolve().parent / 'env'))

import cv2
from assignment3_sim import FinalDrivingEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234])
    parser.add_argument('--steps', type=int, default=15000)
    parser.add_argument('--snapshots', action='store_true')
    parser.add_argument('--capture-events', action='store_true', help='save images and ground truth for collision diagnosis only')
    parser.add_argument('--stop-on-collision', action='store_true', help='end development run on first collision')
    parser.add_argument('--stride', type=int, default=1, choices=[1, 2, 3], help='control every N physical steps')
    parser.add_argument('--output', default='output/evaluation')
    parser.add_argument('--detector', choices=['default', 'confirmed', 'learned', 'fusion', 'night', 'legacy'], default='default')
    args = parser.parse_args()
    from driving import CameraDriver,FrameScheduledDriver
    policy_sha256 = hashlib.sha256((Path(__file__).resolve().parent/'driving.py').read_bytes()).hexdigest()
    policy_names = ['driving.py','vehicle_geometry.py','controller.py','motion_planner.py','road_pose.py','road_markings.py','road_surface.py']
    if (Path(__file__).resolve().parent/'lane_planner.py').exists():policy_names.append('lane_planner.py')
    if (Path(__file__).resolve().parent/'corridor_planner.py').exists():policy_names.append('corridor_planner.py')
    enabled = args.detector in ('learned','fusion','night','confirmed') or (args.detector == 'default' and os.environ.get('ASSIGNMENT3_USE_DETECTOR', '1') == '1')
    detector_mode = 'full' if args.detector == 'learned' else (args.detector if args.detector in ('fusion','night','confirmed') else None)
    if enabled:
        policy_names += ['detector.py', 'models/vehicle_night_yolo11n.onnx']
    policy_files_sha256 = {name:hashlib.sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()
                           for name in policy_names}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.seeds:
        env = FinalDrivingEnv(max_steps=args.steps, render_camera=False)
        from assignment3_camera import CameraRenderer
        camera = CameraRenderer()
        driver = FrameScheduledDriver(CameraDriver(use_detector=enabled, detector_mode=detector_mode))
        latencies = []
        try:
            rgb, info = env.reset(seed=seed)
            camera.build(env.track, env.road_poly, env.scenario)
            import numpy as np
            track_xy=np.asarray(env.track)[:,2:4]
            segments=np.roll(track_xy,-1,axis=0)-track_xy
            lengths=np.linalg.norm(segments,axis=1)
            def projected_lane_positions(points):
                delta=np.asarray(points)[:,None,:]-track_xy[None,:,:]
                along=np.clip((delta*segments[None,:,:]).sum(2)/np.maximum(1e-8,lengths**2),0,1)
                remainder=delta-along[:,:,None]*segments[None,:,:]
                nearest=(remainder*remainder).sum(2).argmin(1)
                row=np.arange(len(points));offset=remainder[row,nearest]
                signed=(offset[:,0]*segments[nearest,1]-offset[:,1]*segments[nearest,0])/lengths[nearest]
                return signed,nearest
            _,initial_segment=projected_lane_positions([env.car.hull.position])
            forward=np.asarray(env.car.hull.GetWorldVector((0.,1.)))
            orientation=1. if forward@segments[initial_segment[0]]>=0 else -1.
            lane_samples=intrusion_samples=intrusion_events=0
            lane_error_sum=0.;intruding=False
            peak_speed=peak_command=0.
            previous_lane=None
            lane_decisions=[]
            print(f'seed={seed} weather={env.scenario["weather"]}', flush=True)
            trace = []
            history = deque(maxlen=60)
            events = []
            for step in range(args.steps):
                state = env.vehicle_state()
                if step % args.stride == 0:
                    rgb = camera.render(env.car, env.step_count)
                    start = time.perf_counter()
                    command = driver.control(rgb, **state, dt=.02*args.stride)
                    latencies.append((time.perf_counter()-start)*1000)
                    peak_speed=max(peak_speed,state['speed_kmh']);peak_command=max(peak_command,command[1])
                    planner=driver.planner
                    if previous_lane in (-1,1) and planner.lane!=previous_lane:
                        decision=dict(step=step,time_s=step*.02,from_lane=previous_lane,to_lane=planner.lane,
                            reason=planner.info.get('reason'),time_gain_s=planner.info.get('time_gain_s'),
                            lane_forecasts=planner.info.get('lane_forecasts'),
                            nearer_slower_target_front=planner.info.get('nearer_slower_target_front',False),
                            speed_kmh=state['speed_kmh'],source_lane=planner.source_lane,
                            close_front_escape=planner.escape_active,front_lane_ambiguous=planner.info.get('front_lane_ambiguous'),
                            outer_corner_lane=planner.info.get('outer_corner_lane'),
                            outer_corner_clear=planner.info.get('outer_corner_clear'))
                        # Offline truth is recorded AFTER control and never passed to the driver.
                        def station(point):
                            signed,seg=projected_lane_positions([point]);j=int(seg[0])
                            f=float(np.clip((np.asarray(point)-track_xy[j])@segments[j]/max(1e-8,lengths[j]**2),0,1))
                            return float(signed[0]*orientation),float(np.sum(lengths[:j])+f*lengths[j])
                        ego_side,ego_s=station(env.car.hull.position)
                        fronts={-1:None,1:None};total=float(np.sum(lengths))
                        for obj in env.scenario['obstacles']:
                            side,obj_s=station((obj['x'],obj['y']))
                            ahead=((obj_s-ego_s)*orientation+total/2)%total-total/2
                            gap=ahead-.5*obj['length']-2.6
                            lane=1 if side>0 else -1
                            if 0<ahead<90. and (fronts[lane] is None or gap<fronts[lane]):fronts[lane]=gap
                        actual_lane=1 if ego_side>0 else -1
                        decision.update(offline_ego_lane=actual_lane,offline_ego_offset=ego_side,
                            offline_fronts=fronts,offline_wrong_recovery=bool(decision['reason']=='nearest_lane_recovery' and actual_lane!=planner.lane),
                            offline_clear_front_change=bool(decision['reason']=='faster_front_lane' and actual_lane==previous_lane and fronts[actual_lane] is None))
                        forecast=decision.get('lane_forecasts',{}).get(previous_lane,{})
                        estimated_gap=forecast.get('front_gap_metres')
                        real_gap=fronts[actual_lane]
                        decision['offline_local_front_misclassification']=bool(
                            decision['reason']=='faster_front_lane' and actual_lane==previous_lane and estimated_gap is not None
                            and estimated_gap<45. and (real_gap is None or real_gap>max(estimated_gap+12.,estimated_gap*1.6)))
                        decision['offline_merge_abandonment']=bool(decision['reason']=='nearest_lane_recovery'
                            and lane_decisions and lane_decisions[-1]['reason']=='faster_front_lane'
                            and step*.02-lane_decisions[-1]['time_s']<10. and planner.lane==lane_decisions[-1]['from_lane'])
                        lane_decisions.append(decision)
                    previous_lane=planner.lane
                    changing=getattr(planner,'changing',planner.elapsed<planner.duration and abs(planner.target-planner.start_offset)>.7)
                    if step>150 and not changing:
                        lane=planner.lane if planner.lane in (-1,1) else (1 if planner.target>=0 else -1)
                        body=[env.car.hull.GetWorldPoint((x,y)) for x in (-1.24,1.24) for y in (-2.4,2.6)]
                        signed,_=projected_lane_positions(body)
                        now_intruding=bool((lane*orientation*signed<-.1).any())
                        lane_samples+=1;intrusion_samples+=int(now_intruding)
                        intrusion_events+=int(now_intruding and not intruding);intruding=now_intruding
                        centre_signed,_=projected_lane_positions([env.car.hull.position])
                        lane_error_sum+=abs(float(orientation*centre_signed[0])-lane*env.half_width*.5)
                    else:intruding=False
                    if args.capture_events:
                        import math
                        import numpy as np
                        angle=float(env.car.hull.angle)
                        right=np.array([math.cos(angle),math.sin(angle)])
                        forward=np.array([-math.sin(angle),math.cos(angle)])
                        eye=np.asarray(env.car.hull.position)+1.2*forward
                        objects=[]
                        for o in env.scenario['obstacles']:
                            relative=np.array([o['x'],o['y']])-eye
                            x,y=float(relative@right),float(relative@forward)
                            if -15<y<50 and abs(x)<20:
                                objects.append(dict(type=o['vehicle_type'],x=x,y=y,width=o['width'],length=o['length'],angle=float(o['angle']-angle)))
                        history.append((step,rgb.copy(),driver.debug_image(rgb),dict(step=step,state=state,command=command,perception=driver.diagnostics,objects=objects)))
                if args.snapshots and step % 250 == 0:
                    cv2.imwrite(str(output/f'{seed}_{step:05d}.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(output/f'{seed}_{step:05d}_debug.jpg'), driver.debug_image(rgb))
                if step % 50 == 0:
                    trace.append(dict(step=step, **state, command=command,
                                      perception=driver.diagnostics, metrics=info))
                if step % 250 == 0:
                    (output/f'{seed}_status.json').write_text(json.dumps(dict(step=step,state=state,
                        command=command,perception=driver.diagnostics,metrics=info)),encoding='utf-8')
                previous_collisions=info['collision_count']
                _, _, done, truncated, info = env.step(command)
                if info['collision_count']>previous_collisions:
                    if args.capture_events:
                        event_dir=output/f'{seed}_collision_{info["collision_count"]}'
                        event_dir.mkdir(exist_ok=True)
                        for number,pixels,debug,record in history:
                            cv2.imencode('.png',cv2.cvtColor(pixels,cv2.COLOR_RGB2BGR))[1].tofile(str(event_dir/f'{number:05d}.png'))
                            cv2.imencode('.png',debug)[1].tofile(str(event_dir/f'{number:05d}_debug.png'))
                        events.append(dict(step=step,metrics=info,history=[h[3] for h in history]))
                        (output/f'{seed}_events.json').write_text(json.dumps(events,indent=2),encoding='utf-8')
                    if args.stop_on_collision:
                        break
                if step % 1000 == 0:
                    print(f'  {step}: progress={info["progress"]:.1f} collisions={info["collision_count"]} command={command}', flush=True)
                    if args.capture_events:
                        print(json.dumps(dict(pass_remaining=driver.pass_remaining,pass_kind=driver.pass_kind,
                            pass_speed=driver.pass_speed,pass_offset=driver.pass_offset,offset=driver.offset,
                            observations=driver.obstacles,scene=objects)),flush=True)
                if done or truncated:
                    break
            import numpy as np
            cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))[1].tofile(str(output/f'{seed}_final.png'))
            cv2.imencode('.png',driver.debug_image(rgb))[1].tofile(str(output/f'{seed}_final_debug.png'))
            result = dict(seed=seed, weather=env.scenario['weather'], metrics=info,
                          detector=driver.detector_mode if enabled else 'legacy',
                          detector_settings=dict(confidence=driver.detector.confidence,threads=driver.detector.threads) if enabled else None,
                          policy_sha256=policy_sha256, control_stride=args.stride,
                          policy_files_sha256=policy_files_sha256,
                          development_stop_on_collision=bool(args.stop_on_collision and info['collision_count']>0),
                          lane_selection=dict(decisions=lane_decisions,
                            planned_changes=sum(d['reason'] in ('faster_front_lane','faster_corner_lane','outer_corner_clear','inner_corner_outer_occupied') for d in lane_decisions),
                            recovery_changes=sum(d['reason']=='nearest_lane_recovery' for d in lane_decisions),
                            unprofitable_planned_changes=sum(1 for d in lane_decisions if d['reason'] in ('faster_front_lane','faster_corner_lane') and
                                (d['time_gain_s'] is None or d['time_gain_s']<=planner.MIN_TIME_GAIN)),
                            dominated_target_changes=sum(d['reason'] in ('faster_front_lane','faster_corner_lane') and d['nearer_slower_target_front'] for d in lane_decisions)),
                          lane_tracking=dict(method='Offline ground-truth body rectangle projected to track centreline; never policy input',
                            samples=lane_samples,intrusion_seconds=intrusion_samples*.02*args.stride,
                            intrusion_fraction=intrusion_samples/max(1,lane_samples),intrusion_events=intrusion_events,
                            mean_centre_error_metres=lane_error_sum/max(1,lane_samples),
                            peak_speed_kmh=peak_speed,peak_command_kmh=peak_command),
                          latency_ms=dict(median=float(np.median(latencies)), p95=float(np.percentile(latencies, 95))))
            results.append(result)
            (output/f'{seed}_trace.json').write_text(json.dumps(trace), encoding='utf-8')
            (output/f'{seed}_result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            print(json.dumps(result), flush=True)
        finally:
            camera.close()
            env.close()
    (output/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
