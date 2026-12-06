"""Fine-tune YOLO11n; checkpoints and machine-readable progress survive pauses."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default=str(ROOT/'output/detector_dataset/data.yaml'))
    parser.add_argument('--weights',default=str(ROOT/'output/yolo11n.pt'))
    parser.add_argument('--name',default='night_yolo11n_v2')
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--device',default='cpu',help='cpu or xpu:0 (Intel GPU with an XPU build of PyTorch)')
    parser.add_argument('--imgsz',type=int,default=384)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    config=ROOT/'output/ultralytics_config';config.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(config)
    os.environ['TQDM_DISABLE']='1'
    os.environ['OMP_NUM_THREADS']=str(args.threads)
    os.environ['MKL_NUM_THREADS']=str(args.threads)
    font=Path('C:/Windows/Fonts/arial.ttf')
    if font.is_file() and not (config/'Arial.ttf').is_file():
        shutil.copyfile(font,config/'Arial.ttf')
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import callbacks, SETTINGS
    from ultralytics.models.yolo.detect import DetectionTrainer
    import ultralytics.utils.torch_utils as torch_utils
    SETTINGS.update({'sync':False})
    callbacks.add_integration_callbacks=lambda _:None
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch_utils.NUM_THREADS=args.threads
    run=ROOT/'output/detector_training'/args.name
    run.mkdir(parents=True,exist_ok=True)
    import faulthandler
    trace_file=(run/'process_trace.log').open('w',encoding='utf-8')
    faulthandler.enable(trace_file)
    start=time.perf_counter()
    progress_path=run/'progress.json'
    history=json.loads(progress_path.read_text(encoding='utf-8'))['epochs'] if args.resume and progress_path.is_file() else []

    class LocalTrainer(DetectionTrainer):
        def read_results_csv(self):
            # Use the standard library for checkpoint metadata. This avoids
            # loading an optional native dataframe runtime on Windows.
            import csv
            if not self.csv.exists():
                return {}
            with self.csv.open(encoding='utf-8',newline='') as stream:
                rows=list(csv.DictReader(stream))
            return {key.strip():[float(row[key]) for row in rows] for key in rows[0]} if rows else {}

    def progress(trainer):
        losses=trainer.tloss.values() if isinstance(trainer.tloss,dict) else trainer.tloss
        record=dict(epoch=min(int(trainer.epoch+1),int(trainer.epochs)),
                    phase='final_validation' if trainer.epoch >= trainer.epochs else 'epoch',
                    seconds=round(time.perf_counter()-start,2),
                    train_losses=[float(x) for x in losses],
                    metrics={k:float(v) for k,v in trainer.metrics.items()},
                    best_fitness=float(trainer.best_fitness or 0.))
        history.append(record)
        (run/'progress.json').write_text(json.dumps(dict(epochs=history,latest=record),indent=2),encoding='utf-8')
        print('EPOCH_RESULT '+json.dumps(record),flush=True)

    weights=run/'weights/last.pt' if args.resume else Path(args.weights)
    model=YOLO(str(weights))
    model.add_callback('on_fit_epoch_end',progress)
    info=dict(model='YOLO11n',task='Two-class vehicle/motorcycle detection',
              framework=dict(torch=torch.__version__,ultralytics=ultralytics.__version__),
              device=args.device,threads=args.threads,data=str(Path(args.data).resolve()),
              pretrained_weights_sha256=hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
              split_rule='Different simulator seeds for train,validation,test; no adjacent-frame split.')
    info['training_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    info['initial_checkpoint_epoch']=int(model.ckpt.get('epoch',-1))+1 if model.ckpt else 0
    info['initial_weights_sha256']=info['pretrained_weights_sha256']
    manifest=Path(args.data).resolve().parent/'manifest.json'
    if manifest.is_file():
        info['dataset_manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    info['configuration']=dict(epochs=args.epochs,batch=args.batch,imgsz=args.imgsz,optimizer='AdamW',
        lr0=.001,warmup_epochs=3,warmup_bias_lr=0.,patience=10,seed=20261126,amp=False)
    if args.device.startswith('xpu'):
        info['device_name']=torch.xpu.get_device_name(0)
    (run/'provenance.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    result=model.train(trainer=LocalTrainer,data=args.data,epochs=args.epochs,imgsz=args.imgsz,batch=args.batch,
        device=args.device,workers=0,cache='ram',project=str(ROOT/'output/detector_training'),name=args.name,
        exist_ok=True,resume=args.resume,optimizer='AdamW',lr0=.001,lrf=.1,weight_decay=.0005,
        warmup_epochs=3,warmup_bias_lr=0.,cos_lr=True,patience=10,seed=20261126,deterministic=True,
        mosaic=0.,mixup=0.,copy_paste=0.,rect=True,fliplr=.5,flipud=0.,
        hsv_h=.01,hsv_s=.3,hsv_v=.4,degrees=0.,translate=.05,scale=.25,
        amp=False,plots=False,save=True,save_period=5,verbose=False)
    info['training_seconds']=round(time.perf_counter()-start,2)
    info['metrics']={k:float(v) for k,v in result.results_dict.items()}
    info['best_checkpoint']=str(run/'weights/best.pt')
    (run/'training_result.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('TRAINING_FINISHED '+json.dumps(info),flush=True)


if __name__=='__main__':
    main()
