"""Run the unmodified asynchronous launcher with before/after policy hashes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
NAMES=['driving.py','lane_planner.py','corridor_planner.py','motion_planner.py','road_pose.py',
       'road_markings.py','road_surface.py','vehicle_geometry.py','controller.py',
       'detector.py','models/vehicle_night_yolo11n.onnx']

def hashes():return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in NAMES}

if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 2134050097
    tag=sys.argv[2] if len(sys.argv)>2 else 'native_fast'
    assert tag.replace('_','').isalnum()
    expected=hashes()
    before=set((ROOT/'output').glob('*/result.json'))
    log=ROOT/'output'/f'{tag}_{seed}.log'
    with log.open('w',encoding='utf-8') as stream:
        run=subprocess.run([sys.executable,str(ROOT/'launch.py'),'--headless',
            '--seed',str(seed),'--max-steps','10000'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    assert hashes()==expected,'policy changed during native verification'
    new=set((ROOT/'output').glob('*/result.json'))-before
    assert run.returncode==0,(run.returncode,str(log))
    assert len(new)==1,[str(p) for p in new]
    path=new.pop();result=json.loads(path.read_text(encoding='utf-8'))
    result.update(policy_files_sha256=expected,original_result=str(path),
                  protocol='Unmodified launch.py asynchronous camera 50 Hz, perception target 25 Hz')
    dest=ROOT/'output'/f'{tag}_{seed}_result.json'
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(result=str(dest),metrics=result['metrics']),ensure_ascii=False))
