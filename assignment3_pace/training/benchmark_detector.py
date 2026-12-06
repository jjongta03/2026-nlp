"""Benchmark the runtime CPU detector at different thread counts."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from detector import VehicleDetector, MODEL_PATH


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=MODEL_PATH)
    parser.add_argument('--repeats',type=int,default=40)
    parser.add_argument('--output',type=Path,default=ROOT/'output/inference_benchmark.json')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    images=[cv2.cvtColor(cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures'/f'{w}.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            for w in ('clear','cloudy','sunset','night')]
    results=[]
    for threads in (1,2,4):
        detector=VehicleDetector(args.model,threads=threads)
        for image in images: detector.detect(image)
        latencies=[]
        for index in range(args.repeats*len(images)):
            start=time.perf_counter(); detector.detect(images[index%len(images)])
            latencies.append((time.perf_counter()-start)*1000)
        result=dict(threads=threads,samples=len(latencies),median=float(np.median(latencies)),p95=float(np.percentile(latencies,95)))
        results.append(result); print(json.dumps(result),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(unit='ms',scope='RGB letterbox, CPU inference, decoding and NMS',results=results),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
