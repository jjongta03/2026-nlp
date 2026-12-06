# 차량·오토바이 인식 학습

이 디렉터리는 오프라인 데이터 생성·학습·검증 전용입니다. 주행 중에는 `detector.py`가 ONNX 모델로 RGB만 처리하며 이 디렉터리나 `env`를 불러오지 않습니다. 강화학습이나 보상 기반 학습은 사용하지 않습니다. COCO 사전학습 YOLO11n을 차량과 오토바이 두 클래스로 미세 조정합니다.

## 데이터

`generate_dataset.py`는 제공된 시뮬레이터를 수정하지 않고 전방 영상과 가시 영역의 박스를 생성합니다. 정답 생성 시에만 장면 객체 정보를 사용합니다. 별도 색상으로 객체를 렌더링하되 깊이 버퍼를 유지하여 다른 물체나 도로에 가려진 픽셀은 정답에 포함하지 않습니다. 이 정답은 주행 시 입력에 포함되지 않습니다.

- 학습: 32개 맵, 1,024장
- 검증: 다른 8개 맵, 256장
- 시험: 다른 12개 맵, 384장
- 전체 영상의 50%는 야간입니다. 주간에는 맑음·흐림·해질녘을 포함합니다.
- 인접 프레임을 무작위로 나누지 않고 맵 seed 자체를 분리합니다. 정답 마스크·이미지·분할 정보는 `output/detector_dataset`에 저장합니다.

## CPU에서 재현

과제 환경의 Python을 사용하고 `assignment3`에서 실행합니다. 첫 명령은 설치된 PyTorch를 바꾸므로, 다른 프로젝트 환경을 유지하려면 별도 가상환경을 사용하세요.

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-training.txt
python -c "import urllib.request; from pathlib import Path; Path('output').mkdir(exist_ok=True); urllib.request.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt', 'output/yolo11n.pt')"
python training/generate_dataset.py
python training/train_detector.py --device cpu --threads 4 --name night_yolo11n_v2
python training/export_detector.py --checkpoint output/detector_training/night_yolo11n_v2/weights/best.pt
python training/validate_detector.py --split val --output output/detector_validation
python training/validate_detector.py --split test --output output/detector_validation
```

`--resume`은 같은 이름의 실행 폴더에 저장된 `last.pt`에서 재개합니다. CSV와 `progress.json`에 매 주기 손실·검증 지표를 남기고 검증 mAP50-95가 가장 좋은 체크포인트를 선택합니다. AdamW의 워밍업 bias 학습률은 0에서 시작합니다. RAM 캐시와 장치별 연산 차이 때문에 서로 다른 하드웨어의 수치가 비트 단위로 같음을 보장하지 않습니다.

## Intel GPU에서 추가 학습

이번 학습은 CPU에서 13주기를 수행한 최적 가중치를 시작점으로 Intel Arc B390에서 추가 미세 조정했습니다. CPU 시작 체크포인트는 `output/warmstart_cpu.pt`입니다. `requirements-training-xpu.txt`는 이 별도 환경의 PyTorch 2.15.0+xpu, torchvision 0.29.2+xpu, Ultralytics 8.4.219를 고정합니다. 앞의 CPU 명령은 처음부터 새 모델을 학습하는 예시이므로, 이번 두 단계 학습과 수치가 동일하다는 의미는 아닙니다.

```powershell
python -m venv output/xpu_venv
output/xpu_venv/Scripts/python.exe -m pip install -r requirements-training-xpu.txt
output/xpu_venv/Scripts/python.exe training/train_detector.py --weights output/warmstart_cpu.pt --device xpu:0 --threads 4 --epochs 20 --name night_yolo11n_xpu_v1
output/xpu_venv/Scripts/python.exe training/export_detector.py --checkpoint output/detector_training/night_yolo11n_xpu_v1/weights/best.pt
```

## 검증과 실행

ONNX 입력은 RGB `[1,3,224,384]` float32입니다. 320×180 영상을 비율을 유지하여 확대하고 위아래 네 줄씩 패딩합니다. 정밀도·재현율은 confidence 0.25, IoU 0.5에서 측정하고 AP는 confidence 0.001 이상 예측을 사용합니다. AP는 클래스별로 계산한 뒤 평균합니다. 날씨별 결과와 높이 12픽셀 미만의 작은 물체 재현율도 기록합니다.

```powershell
$env:ASSIGNMENT3_USE_DETECTOR='1'
python launch.py --seed 3
python evaluate.py --detector confirmed --seeds 0 1 3 4 10 11 12 14 --stride 3 --output output/learned_evaluation
```

`ASSIGNMENT3_USE_DETECTOR`의 기본값은 1이고 기본 인식 모드는 `confirmed`입니다. 모든 날씨에서 confidence 0.25 이상의 차량·오토바이 박스로 존재를 확인하고, RGB 기반 거리 보정과 연속 추적을 거쳐 TTC 및 코너 차선 선택에 사용합니다. `ASSIGNMENT3_USE_DETECTOR=0`은 색상 인식 비교 모드입니다. `night`, `fusion`, `full`은 이전 실험용 경로입니다. 현재 주행 검증과 소스 해시는 루트의 `validation_results.json`을 확인하세요. 이번 TTC 및 코너 제어 변경에는 아래 학습을 다시 실행하지 않았으며, 기존 학습 가중치를 사용합니다. 추론 시 PyTorch나 Ultralytics 설치는 필요하지 않습니다. 추론용 ONNX만 제출 ZIP에 포함하며, 재학습용 `.pt`와 원본 영상은 제외합니다.

COCO 사전학습 모델의 출처는 [Ultralytics YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)입니다. 관련 라이선스 원문은 루트의 `ULTRALYTICS_LICENSE.txt`에 포함합니다. 최종 가중치·실험 조건·검출 성능·주행 결과는 루트의 `training_report.json`과 `README.md`를 확인하세요.


## 도로 보조 모델 실험(기본 주행에 미적용)

`generate_road_data.py`, `road_model.py`, `train_road_model.py`로 RGB 도로 중심·가시 범위·폭을 지도학습하는 소형 CNN을 학습했습니다. 맵 seed가 겹치지 않는 학습2176/검증448/시험576장, 총3200장을 사용했습니다. Intel Arc B390에서100주기를 학습하고 검증98주기를 선택했습니다. 시험3~12m의 가시 지점 평균 위치 오차는0.339m,95백분위는1.239m입니다. 오프라인 라벨 생성에만 시뮬레이터 위치를 사용합니다.

도로 보조 모델 및 더 큰 근접 조향을 합친 후보는 주행 중 도로 이탈이 생겨 제외했습니다. 이 모델의 ONNX 가중치는 기본 실행과 제출 모델에 포함하지 않습니다. `output/road_geometry_training_v2`에 학습 결과와 체크포인트가 있고, `training_report.json`의 `experimental_road_model_not_deployed`에 지표와 이유를 기록했습니다. 현재 제출 제어기에는 기존 YOLO11n 가중치와 검증된 차선 ETA/기하 보정만 사용합니다.
