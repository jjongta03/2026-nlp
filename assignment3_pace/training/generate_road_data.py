"""Offline road labels. Simulator geometry is NEVER a runtime policy input."""
import argparse,hashlib,json,math,os,sys
from pathlib import Path
from collections import defaultdict
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('SDL_AUDIODRIVER','dummy')
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'env'),str(ROOT/'training')]
import cv2,numpy as np
from assignment3_sim import FinalDrivingEnv
from assignment3_camera import CameraRenderer
from generate_dataset import scene_seeds

Y=np.array([3.,4.,5.,6.,8.,10.,12.,16.,20.,26.,34.,45.,60.,80.])

def labels(road,s,position,angle):
    right=np.array([math.cos(angle),math.sin(angle)])
    forward=np.array([-math.sin(angle),math.cos(angle)])
    eye=np.asarray(position)+1.2*forward
    stations=(s+np.arange(0.,145.,.25))%road.length
    ids=np.clip(np.searchsorted(road.starts,stations,side='right')-1,0,len(road.points)-1)
    u=((stations-road.starts[ids])/road.lengths[ids])[:,None];nxt=(ids+1)%len(road.points)
    pts=(1-u)*road.points[ids]+u*road.points[nxt]
    normals=(1-u)*road.normals[ids]+u*road.normals[nxt]
    local=pts-eye;xx=local@right;yy=local@forward
    # Stop at the first turn back in camera depth. A distant return leg of
    # the track is visible across grass but is not a continuation of this
    # local x(y) road. Labelling it as such encourages cutting a hairpin.
    turnback=np.flatnonzero(np.diff(yy)<-1e-4)
    if len(turnback):
        stop=int(turnback[0])+1
        xx,yy,normals=xx[:stop],yy[:stop],normals[:stop]
    target=np.zeros(len(Y),np.float32);valid=np.zeros(len(Y),np.float32)
    for k,y in enumerate(Y):
        possible=np.flatnonzero((yy[:-1]<=y)&(yy[1:]>y))
        if not len(possible):continue
        j=possible[0];t=(y-yy[j])/(yy[j+1]-yy[j])
        x=float(xx[j]*(1-t)+xx[j+1]*t)
        norm=normals[j]*(1-t)+normals[j+1]*t;norm/=np.linalg.norm(norm)
        cos=abs(float(norm@right))
        screen_half=math.tan(math.radians(40))*(y*math.cos(math.radians(8))+1.5*math.sin(math.radians(8)))
        target[k]=x
        valid[k]=float(cos>.18 and abs(x)<screen_half+road.half_width/max(.35,cos))
    return target,valid

def save_overlay(path,rgb,x,valid):
    view=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    focal=160/math.tan(math.radians(40));si,co=math.sin(math.radians(8)),math.cos(math.radians(8))
    for xx,y,v in zip(x,Y,valid):
        if not v:continue
        depth=y*co+1.5*si
        u=int(160+focal*xx/depth);z=int(90+focal*(1.5*co-y*si)/depth)
        if 0<=u<320 and 0<=z<180:cv2.circle(view,(u,z),2,(0,0,255),-1)
    cv2.imencode('.png',view)[1].tofile(str(path))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'output/road_geometry_data')
    p.add_argument('--extra-train-scenes',type=int,default=24)
    p.add_argument('--extra-val-scenes',type=int,default=4)
    p.add_argument('--extra-test-scenes',type=int,default=4)
    p.add_argument('--samples',type=int,default=48)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    audit=args.output/'audit';audit.mkdir(exist_ok=True)
    original=ROOT/'output/detector_dataset'
    manifest=json.loads((original/'manifest.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256((ROOT/'env'/n).read_bytes()).hexdigest()==d for n,d in manifest['protected_environment_sha256'].items())
    records=json.loads((original/'records.json').read_text(encoding='utf-8'))
    groups=defaultdict(list)
    for r in records:groups[(r['split'],r['seed'])].append(r)
    images=[];targets=[];masks=[];widths=[];splits=[];provenance=[]

    def append(rgb,x,valid,width,split,seed,name):
        images.append(cv2.resize(rgb,(160,96),interpolation=cv2.INTER_AREA))
        targets.append(x);masks.append(valid);widths.append(width);splits.append({'train':0,'val':1,'test':2}[split])
        provenance.append(dict(split=split,seed=seed,source=name))
        if len(images)%64==1:save_overlay(audit/f'{len(images):05d}_{split}_{seed}.png',rgb,x,valid)

    # Reconstruct exactly the poses used for the existing detector images.
    # Seed, frame and source hashes are checked; no new image rendering here.
    for (split,seed),rows in groups.items():
        env=FinalDrivingEnv(max_steps=15000,render_camera=False)
        try:
            env.reset(seed=seed);rng=np.random.default_rng([seed,9137])
            objects=env.scenario['obstacles']
            classes={c:[i for i,o in enumerate(objects) if ('motorcycle' in o['vehicle_type'])==bool(c)] for c in (0,1)}
            for sample,r in enumerate(rows):
                frame=int(rng.integers(0,14500));assert frame==r['frame']
                env._apply_traffic_frame(frame)
                if sample%12==0:s=float(rng.uniform(0,env._geometry.length))
                else:
                    possible=classes[sample%2] or list(range(len(objects)))
                    o=objects[int(rng.choice(possible))];distance=float(rng.uniform(5.,45.));s=float(o['travel_s']-distance)
                point,normal=env._geometry.pose(s);normal/=np.linalg.norm(normal)
                lateral=float(rng.uniform(-.65,.65)*env.half_width)
                angle=math.atan2(normal[1],normal[0])+float(rng.uniform(-.14,.14))
                for _ in env.scenario['signals']:rng.random()
                position=point+normal*lateral
                x,visible=labels(env._geometry,s,position,angle)
                image=cv2.imdecode(np.frombuffer((original/r['image']).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),x,visible,env.half_width,split,seed,r['image'])
            print('REPLAY',split,seed,len(images),flush=True)
        finally:env.close()

    # Add wider heading/lateral poses for corner recovery and occlusion.
    specs=[('train',4000,args.extra_train_scenes),('val',5000,args.extra_val_scenes),('test',6000,args.extra_test_scenes)]
    existing_seeds={r['seed'] for r in records}
    for split,start,count in specs:
        for seed,weather in scene_seeds(start,count):
            assert seed not in existing_seeds;existing_seeds.add(seed)
            env=FinalDrivingEnv(max_steps=15000,render_camera=False);camera=CameraRenderer()
            try:
                env.reset(seed=seed);camera.build(env.track,env.road_poly,env.scenario)
                rng=np.random.default_rng([seed,0xA33])
                for sample in range(args.samples):
                    frame=int(rng.integers(0,14500));env._apply_traffic_frame(frame)
                    if sample%4==0:s=float(rng.uniform(0,env._geometry.length))
                    else:
                        o=env.scenario['obstacles'][int(rng.integers(len(env.scenario['obstacles'])))];s=float(o['travel_s']-rng.uniform(4.,40.))
                    point,normal=env._geometry.pose(s);normal/=np.linalg.norm(normal)
                    wide=sample%3!=0
                    lateral=float(rng.uniform(-1.2,1.2) if wide else rng.uniform(-.7,.7))*env.half_width
                    angle=math.atan2(normal[1],normal[0])+float(rng.uniform(-.9,.9) if wide else rng.uniform(-.14,.14))
                    position=point+normal*lateral;env.car.hull.transform=(tuple(position),angle)
                    for signal in env.scenario['signals']:signal['green_step']=0 if rng.random()<.5 else None
                    rgb=camera.render(env.car,frame);x,visible=labels(env._geometry,s,position,angle)
                    append(rgb,x,visible,env.half_width,split,seed,f'extra:{sample}:{frame}')
                print('EXTRA',split,seed,weather,len(images),flush=True)
            finally:camera.close();env.close()
    np.savez_compressed(args.output/'road_data.npz',images=np.asarray(images,dtype=np.uint8),x=np.asarray(targets,dtype=np.float32),
        valid=np.asarray(masks,dtype=np.float32),half_width=np.asarray(widths,dtype=np.float32),split=np.asarray(splits,np.int8),y=Y.astype(np.float32))
    info=dict(images=len(images),counts={s:int(np.sum(np.asarray(splits)==i)) for s,i in [('train',0),('val',1),('test',2)]},
        target_y=Y.tolist(),label_method='Camera-relative centre of the first locally forward road branch at fixed ground depths; amodal labels may lie behind vehicles. Return legs across grass are excluded.',
        runtime_inputs='RGB only. All world/track information here is offline supervision.',records=provenance,
        environment_sha256=manifest['protected_environment_sha256'],generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('DATA_READY',info['counts'],flush=True)

if __name__=='__main__':main()
