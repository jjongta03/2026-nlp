"""Export a completed checkpoint to the exact rectangular runtime ONNX shape."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'output/detector_training/night_yolo11n_xpu_v1/weights/best.pt')
    parser.add_argument('--output', type=Path, default=ROOT/'models/vehicle_night_yolo11n.onnx')
    parser.add_argument('--coco-baseline', action='store_true', help='map COCO car/bus/truck and motorcycle to the same two classes')
    args = parser.parse_args()
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'output/ultralytics_config')
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    SETTINGS.update({'sync':False})
    torch.set_num_threads(2)
    model = YOLO(str(args.checkpoint))
    if args.coco_baseline:
        if model.names.get(2) != 'car' or model.names.get(3) != 'motorcycle':
            raise ValueError('expected COCO pretrained model')
        class TwoClass(torch.nn.Module):
            def __init__(self, network):
                super().__init__(); self.network = network
            def forward(self, image):
                result = self.network(image)[0]
                vehicle = result[:, [6,9,11], :].amax(dim=1, keepdim=True)
                motorcycle = result[:, 7:8, :]
                return torch.cat((result[:,:4,:], vehicle, motorcycle), dim=1)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        network = TwoClass(model.model.fuse().eval())
        torch.onnx.export(network, torch.zeros((1,3,224,384)), str(args.output), opset_version=12,
                          input_names=['images'], output_names=['output0'], do_constant_folding=True)
        print(json.dumps(dict(type='COCO baseline',sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())))
        return
    if model.names != {0:'vehicle', 1:'motorcycle'}:
        raise ValueError(f'wrong classes: {model.names}')
    exported = Path(model.export(format='onnx', imgsz=[224, 384], batch=1, device='cpu',
                                 opset=12, dynamic=False, simplify=False, nms=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != args.output.resolve():
        shutil.copyfile(exported, args.output)
    # Keep the trainable checkpoint as a separate user artifact too.
    if args.checkpoint.resolve() != args.output.with_suffix('.pt').resolve():
        shutil.copyfile(args.checkpoint, args.output.with_suffix('.pt'))
    info = dict(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                onnx_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                input_shape=[1,3,224,384], classes=model.names,
                format='ONNX opset12 float32, no embedded NMS', bytes=args.output.stat().st_size)
    args.output.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
