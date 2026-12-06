"""Evaluate exported ONNX on held-out visible-instance labels and benchmark CPU."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import VehicleDetector, MODEL_PATH


def ious(box, boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:])-np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    area = max(0, box[2]-box[0])*max(0, box[3]-box[1])
    areas = np.maximum(0, boxes[:, 2:]-boxes[:, :2]).prod(axis=1)
    return intersection/np.maximum(1e-9, area+areas-intersection)


def match(detections, labels, threshold):
    used = set()
    matches = []
    for detection in detections:
        possible = [i for i, label in enumerate(labels)
                    if label['class_id'] == detection['class_id'] and i not in used]
        if possible:
            overlaps = ious(detection['box'], [labels[i]['box'] for i in possible])
            best = int(np.argmax(overlaps))
            if overlaps[best] >= threshold:
                used.add(possible[best]); matches.append(possible[best]); continue
        matches.append(None)
    return matches


def metrics(records, predictions, confidence):
    thresholds = np.arange(.5, .96, .05)
    rows = []
    targets = defaultdict(int)
    operational = dict(tp=0, fp=0, fn=0)
    buckets = defaultdict(lambda: dict(total=0, found=0))
    for record, detections in zip(records, predictions):
        labels = record['labels']
        for label in labels: targets[label['class_id']] += 1
        matches = [match(detections, labels, t) for t in thresholds]
        for index, d in enumerate(detections):
            rows.append((d['score'], d['class_id'], [m[index] is not None for m in matches]))
        accepted = [d for d in detections if d['score'] >= confidence]
        found = {m for m in match(accepted, labels, .5) if m is not None}
        operational['tp'] += len(found)
        operational['fp'] += len(accepted)-len(found)
        operational['fn'] += len(labels)-len(found)
        for i, label in enumerate(labels):
            cls = ('vehicle', 'motorcycle')[label['class_id']]
            size = 'small' if label['box'][3]-label['box'][1] < 12 else 'resolved'
            bucket = buckets[f'{cls}_{size}']
            bucket['total'] += 1; bucket['found'] += int(i in found)
    class_metrics = {}
    for cls, name in enumerate(('vehicle', 'motorcycle')):
        selected = sorted([r for r in rows if r[1] == cls], reverse=True)
        ap = []
        for t in range(len(thresholds)):
            tp = np.cumsum([r[2][t] for r in selected])
            precision = tp/np.maximum(1, np.arange(len(selected))+1)
            recall = tp/max(1, targets[cls])
            ap.append(float(np.mean([np.max(precision[recall >= r], initial=0.) for r in np.linspace(0,1,101)])))
        accepted = [r for r in selected if r[0] >= confidence]
        tp = sum(r[2][0] for r in accepted)
        class_metrics[name] = dict(targets=targets[cls], precision=tp/max(1,len(accepted)),
                                   recall=tp/max(1,targets[cls]), AP50=ap[0], AP50_95=float(np.mean(ap)))
    operational['precision'] = operational['tp']/max(1,operational['tp']+operational['fp'])
    operational['recall'] = operational['tp']/max(1,operational['tp']+operational['fn'])
    for b in buckets.values(): b['recall'] = b['found']/max(1,b['total'])
    return dict(images=len(records), instances=sum(targets.values()), operating_point=operational,
                mAP50=float(np.mean([m['AP50'] for m in class_metrics.values()])),
                mAP50_95=float(np.mean([m['AP50_95'] for m in class_metrics.values()])),
                classes=class_metrics, size_recall=dict(buckets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'output/detector_dataset')
    parser.add_argument('--model', type=Path, default=MODEL_PATH)
    parser.add_argument('--split', choices=['val','test'], default='val')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, default=ROOT/'output/detector_validation')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = [r for r in json.loads((args.dataset/'records.json').read_text(encoding='utf-8')) if r['split'] == args.split]
    detector = VehicleDetector(args.model, args.confidence, args.threads)
    predictions, timings = [], []
    samples = []
    cv2.setNumThreads(1)
    for index, record in enumerate(records):
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer((args.dataset/record['image']).read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        if index == 0:
            for _ in range(8): detector.detect(rgb)
        # Low floor for AP; operational metrics apply the separate .25 threshold.
        predictions.append(detector.detect(rgb, confidence=.001))
        start = time.perf_counter(); detector.detect(rgb); timings.append((time.perf_counter()-start)*1000)
        if index < 12: samples.append((record, rgb, predictions[-1]))
        if (index+1)%64 == 0: print(f'{args.split}: {index+1}/{len(records)}',flush=True)
    report = dict(split=args.split, confidence=args.confidence, iou=.5, seed_split='scene-disjoint',
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), threads=args.threads,
                  overall=metrics(records,predictions,args.confidence), by_weather={})
    for weather in ('clear','cloudy','sunset','night'):
        indices = [i for i,r in enumerate(records) if r['weather'] == weather]
        report['by_weather'][weather] = metrics([records[i] for i in indices], [predictions[i] for i in indices], args.confidence)
    report['latency_ms'] = dict(median=float(np.median(timings)), p95=float(np.percentile(timings,95)), max=float(max(timings)))
    (args.output/f'{args.split}_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (args.output/f'{args.split}_predictions.json').write_text(json.dumps(predictions),encoding='utf-8')
    for record,rgb,detections in samples:
        view = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        for d in detections:
            if d['score'] < args.confidence: continue
            x1,y1,x2,y2 = [int(v) for v in d['box']]
            color = (0,255,255) if d['class_id'] else (0,255,0)
            cv2.rectangle(view,(x1,y1),(x2-1,y2-1),color,1)
            cv2.putText(view,f'{d["class_id"]}:{d["score"]:.2f}',(x1,max(10,y1-2)),cv2.FONT_HERSHEY_SIMPLEX,.3,color,1)
        cv2.imencode('.png',view)[1].tofile(str(args.output/f'{Path(record["image"]).stem}.png'))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
