"""Offline RGB/visible-instance labels from the unmodified public simulator.

Simulator state and an instance-colour render are used ONLY to create training
labels. Neither is available to the deployed detector or controller.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'env'))

import cv2
import numpy as np
from assignment3_sim import FinalDrivingEnv, map_layout
from assignment3_camera import CameraRenderer

cv2.setNumThreads(1)


def scene_seeds(start, count):
    """Balance weather by selecting natural seeds, without altering scenarios."""
    selected=[]
    candidate=start
    for i in range(count):
        weather='night' if i%2==0 else ('clear','cloudy','sunset')[(i//2)%3]
        while map_layout(candidate)['weather']!=weather:
            candidate+=1
        selected.append((candidate,weather))
        candidate+=1
    return selected


def instance_labels(camera):
    """Visible masks use the renderer's depth buffer, including real occlusion."""
    palette=np.array([((i*53)%192+32,(i*97)%192+32,(i*131)%192+32)
                      for i in range(len(camera.obstacle_nodes))],np.uint8)
    saved=[]
    old_clear=camera.output.getClearColor()
    try:
        camera.scene.setColor(0,0,0,1,10)
        camera.output.setClearColor((0,0,0,1))
        for node,color in zip(camera.obstacle_nodes,palette):
            has_color=node.hasColor()
            saved.append((node,has_color,node.getColor() if has_color else None,node.getColorScale()))
            node.setColor(*(float(v)/255 for v in color),1,20)
            node.setColorScale(1,1,1,1)
        ids=camera._read_frame()
    finally:
        camera.scene.clearColor()
        camera.output.setClearColor(old_clear)
        for node,had_color,color,scale in saved:
            if had_color:node.setColor(color)
            else:node.clearColor()
            node.setColorScale(scale)
    labels=[]
    for index,color in enumerate(palette):
        mask=np.max(np.abs(ids.astype(np.int16)-color.astype(np.int16)),axis=2)<=2
        yy,xx=np.nonzero(mask)
        if len(xx)<12:
            continue
        x1,x2=int(xx.min()),int(xx.max())+1
        y1,y2=int(yy.min()),int(yy.max())+1
        if x2-x1<3 or y2-y1<4:
            continue
        obstacle=camera.scenario['obstacles'][index]
        cls=1 if 'motorcycle' in obstacle['vehicle_type'] else 0
        labels.append(dict(class_id=cls,box=[x1,y1,x2,y2],pixels=len(xx),
                           vehicle_type=obstacle['vehicle_type'],object_index=index))
    return labels,ids


def save_image(path,rgb):
    cv2.imencode(path.suffix,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))[1].tofile(str(path))


def generate(args):
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    split_specs=[('train',1000,args.train_scenes),('val',2000,args.val_scenes),('test',3000,args.test_scenes)]
    splits={name:scene_seeds(start,count) for name,start,count in split_specs}
    all_seeds=[s for values in splits.values() for s,_ in values]
    assert len(all_seeds)==len(set(all_seeds)), 'scene leakage between splits'
    manifest=dict(version=1,classes={0:'vehicle',1:'motorcycle'},
                  label_method='Depth-buffered instance-colour rendering; visible bounding rectangles.',
                  runtime_inputs='RGB only; generator metadata is never imported by controller.',
                  splits={name:[s for s,_ in values] for name,values in splits.items()},
                  protected_environment_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'env').glob('*.py')})
    records=[]
    for split,values in splits.items():
        image_dir=output/'images'/split;label_dir=output/'labels'/split
        image_dir.mkdir(parents=True,exist_ok=True);label_dir.mkdir(parents=True,exist_ok=True)
        for seed,weather in values:
            env=FinalDrivingEnv(max_steps=15000,render_camera=False)
            camera=None
            try:
                env.reset(seed=seed)
                camera=CameraRenderer();camera.build(env.track,env.road_poly,env.scenario)
                rng=np.random.default_rng([seed,9137])
                groups={c:[i for i,o in enumerate(env.scenario['obstacles'])
                           if ('motorcycle' in o['vehicle_type'])==bool(c)] for c in (0,1)}
                for sample in range(args.images_per_scene):
                    frame=int(rng.integers(0,14500))
                    env._apply_traffic_frame(frame)
                    if sample%12==0:
                        s=float(rng.uniform(0,env._geometry.length))
                    else:
                        candidates=groups[sample%2] or list(range(len(env.scenario['obstacles'])))
                        target=env.scenario['obstacles'][int(rng.choice(candidates))]
                        distance=float(rng.uniform(5.,45.))
                        s=float(target['travel_s']-distance)
                    p,n=env._geometry.pose(s);n=n/max(1e-8,np.linalg.norm(n))
                    lateral=float(rng.uniform(-.65,.65)*env.half_width)
                    heading=math.atan2(n[1],n[0])+float(rng.uniform(-.14,.14))
                    env.car.hull.transform=(tuple(p+n*lateral),heading)
                    for signal in env.scenario['signals']:
                        signal['green_step']=0 if rng.random()<.5 else None
                    rgb=camera.render(env.car,frame)
                    labels,ids=instance_labels(camera)
                    name=f'{seed}_{sample:04d}'
                    save_image(image_dir/f'{name}.png',rgb)
                    text=[]
                    for item in labels:
                        x1,y1,x2,y2=item['box']
                        text.append(f'{item["class_id"]} {(x1+x2)/640:.7f} {(y1+y2)/360:.7f} {(x2-x1)/320:.7f} {(y2-y1)/180:.7f}')
                    (label_dir/f'{name}.txt').write_text('\n'.join(text)+'\n' if text else '',encoding='utf-8')
                    records.append(dict(split=split,seed=seed,weather=weather,frame=frame,
                                        image=f'images/{split}/{name}.png',labels=labels))
                    if len(records)<=6:
                        debug=rgb.copy()
                        for item in labels:
                            x1,y1,x2,y2=item['box'];cv2.rectangle(debug,(x1,y1),(x2-1,y2-1),(255,40,40) if item['class_id']==0 else (40,255,40),1)
                        debug_dir=output/'label_audit';debug_dir.mkdir(exist_ok=True)
                        save_image(debug_dir/f'{name}_boxes.png',debug)
                        save_image(debug_dir/f'{name}_ids.png',ids)
                print(f'{split} seed={seed} weather={weather} images={args.images_per_scene} total={len(records)}',flush=True)
                (output/'records.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
            finally:
                if camera is not None:camera.close()
                env.close()
    manifest['images']=dict(Counter(r['split'] for r in records))
    manifest['weather']=dict(Counter(r['weather'] for r in records))
    manifest['instances']=dict(Counter(str(o['class_id']) for r in records for o in r['labels']))
    assert sum(int(v) for v in manifest['instances'].values())>len(records)//2, 'instance pass produced too few labels'
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (output/'data.yaml').write_text(f'path: {output.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: vehicle\n  1: motorcycle\n',encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=str(ROOT/'output'/'detector_dataset'))
    parser.add_argument('--train-scenes',type=int,default=32)
    parser.add_argument('--val-scenes',type=int,default=8)
    parser.add_argument('--test-scenes',type=int,default=12)
    parser.add_argument('--images-per-scene',type=int,default=32)
    generate(parser.parse_args())
