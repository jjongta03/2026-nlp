"""Build a small, reproducible assignment ZIP from an explicit file allowlist."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def build(destination):
    required = ['launch.py', 'controller.py', 'driving.py', 'requirements.txt', 'README.md',
                'detector.py', 'models/vehicle_night_yolo11n.onnx', 'models/vehicle_night_yolo11n.json', 'run_fast.ps1']
    paths = [ROOT/name for name in required]
    paths += [ROOT/name for name in ('evaluate.py', 'package_submission.py', 'vehicle_geometry.py', 'motion_planner.py', 'lane_planner.py','corridor_planner.py','road_surface.py','road_pose.py','road_markings.py',
                                    'detector.py', 'requirements-training.txt', 'training-constraints.txt',
                                    'requirements-training-xpu.txt', 'ULTRALYTICS_LICENSE.txt', 'training/README.md',
                                    'training/training_curve.png')]
    training_sources=('benchmark_detector.py','export_detector.py','generate_dataset.py',
                      'train_detector.py','validate_detector.py','generate_road_data.py',
                      'road_model.py','train_road_model.py')
    paths += [ROOT/'training'/name for name in training_sources]
    paths += sorted((ROOT/'models').glob('*.onnx'))
    paths += sorted((ROOT/'models').glob('*.json'))
    paths += sorted((ROOT/'env').glob('*.py'))
    paths += sorted((ROOT/'tests').rglob('*.py'))
    paths += sorted((ROOT/'tests'/'fixtures').glob('*.png'))
    if (ROOT/'validation_results.json').is_file():
        paths.append(ROOT/'validation_results.json')
    if (ROOT/'training_report.json').is_file():
        paths.append(ROOT/'training_report.json')
    paths = list(dict.fromkeys(paths))
    manifest = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in paths:
            data = path.read_bytes()
            relative = path.relative_to(ROOT).as_posix()
            manifest[relative] = hashlib.sha256(data).hexdigest()
            entry = zipfile.ZipInfo(relative, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, data)
        entry = zipfile.ZipInfo('MANIFEST.json', date_time=(2026, 1, 1, 0, 0, 0))
        entry.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(entry, json.dumps(manifest, indent=2, sort_keys=True))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('ZIP CRC verification failed')
        names = set(archive.namelist())
        if not set(required) <= names:
            raise RuntimeError('required submission files are missing at ZIP root')
        if any(part in ('output', '.venv', '__pycache__', 'submission') for name in names for part in Path(name).parts):
            raise RuntimeError('generated data was included in the submission')
        if sum(i.file_size for i in archive.infolist()) > 500*1024**2 or destination.stat().st_size > 300*1024**2:
            raise RuntimeError('submission exceeds assignment size limits')
        recorded = json.loads(archive.read('MANIFEST.json'))
        for name, digest in recorded.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise RuntimeError(f'hash mismatch: {name}')
    print(json.dumps(dict(zip=str(destination.resolve()), files=len(names),
                          bytes=destination.stat().st_size, sha256=hashlib.sha256(destination.read_bytes()).hexdigest()), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'submission'/'assignment3_submission.zip')
    build(parser.parse_args().output)
