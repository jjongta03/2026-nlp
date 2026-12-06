"""Verify the packaged runtime, tests and real JSON entry points."""
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
archive_path=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'submission/assignment3_fast_submission.zip')
output=(ROOT/'output').resolve()
target=Path(tempfile.mkdtemp(prefix='verify_fast_',dir=output)).resolve()
assert target.is_relative_to(output) and target.name.startswith('verify_fast_')
verified={}
try:
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            p=PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in name,name
        manifest=json.loads(archive.read('MANIFEST.json'))
        assert all(hashlib.sha256(archive.read(n)).hexdigest()==h for n,h in manifest.items())
        archive.extractall(target)
    report=json.loads((target/'validation_results.json').read_text(encoding='utf-8'))
    for n,h in report['current_policy_files_sha256'].items():
        assert hashlib.sha256((target/n).read_bytes()).hexdigest()==h,n
    unit=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-q'],
                        cwd=target,capture_output=True,text=True,encoding='utf-8')
    assert unit.returncode==0,unit.stderr
    fixture=next((target/'tests/fixtures').glob('*.png'))
    pixels=cv2.imdecode(np.frombuffer(fixture.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    rgb=cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB)
    rgb=cv2.resize(rgb,(320,180))
    packet=json.dumps(dict(rgb=base64.b64encode(rgb.tobytes()).decode('ascii'),
                           speed_kmh=25.,steering_deg=0.,time=0.,step=0))+'\n'
    protocols={}
    environment=dict(os.environ,PYTHONUTF8='1')
    environment.pop('ASSIGNMENT3_DEVICE',None)
    for name,command in [('controller',['controller.py']),('launcher_controller',['launch.py','--controller'])]:
        run=subprocess.run([sys.executable,*command],cwd=target,env=environment,
                           input=packet,capture_output=True,text=True,encoding='utf-8',timeout=45)
        assert run.returncode==0,(name,run.stderr)
        lines=run.stdout.strip().splitlines()
        assert len(lines)==1,(name,lines)
        steering,speed=json.loads(lines[0])
        assert -30<=steering<=30 and 0<=speed<=100,(steering,speed)
        protocols[name]='passed'
    verified=dict(archive=str(archive_path),manifest_files=len(manifest),crc='passed',source_hashes='passed',
                  extracted_unit_tests='passed',protocols=protocols,
                  zip_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest())
    (output/f'{archive_path.stem}_verification.json').write_text(json.dumps(verified,indent=2),encoding='utf-8')
    print(json.dumps(verified,indent=2))
finally:
    # Check the resolved absolute directory immediately before recursive cleanup.
    assert target.is_relative_to(output) and target.name.startswith('verify_fast_') and not target.is_symlink()
    shutil.rmtree(target)
