"""전방 RGB 기반 제어기. stdout에는 JSON 제어 명령만 출력합니다."""
import base64
import json
import sys
import threading
import numpy as np
from driving import CameraDriver,FrameScheduledDriver

driver = FrameScheduledDriver(CameraDriver())


def control(rgb, speed_kmh, steering_deg, debug_metrics=None):
    """전방 카메라와 현재 차량 상태 → [목표 조향각, 목표 속도].

    입력: rgb uint8 (180, 320, 3), 현재 속도 km/h, 현재 조향각 도(음수=좌, 양수=우, ±30도=최대 조향)
    debug_metrics: 로컬 전용 지표 dict. 채점 서버에서는 None입니다.
        progress: 주행 진행률(%), lane_reward: 차선 유지율(%),
        collision_count: 충돌 횟수, traffic_violations: 신호 위반 횟수.
        디버깅에만 사용하고, 주행 판단은 RGB와 차량 상태로 구현하세요.
    출력: [목표 조향각 -30~30도, 목표 속도 0~100km/h] (입력과 같은 단위)

    debug_metrics는 호환성을 위해 받으며 주행 판단에 사용하지 않습니다.
    직접 호출할 때는 50Hz를 가정합니다. JSON 실행은 패킷의 time 차이를 사용합니다.
    """
    return driver.control(rgb, speed_kmh, steering_deg)


# ==============================
# ===== 최신 프레임 수신·제어 출력 =====
# ==============================
# 이 코드도 수정할 수 있습니다. 아래 JSON 입출력 규약만 유지하세요.
# 입력 한 줄: {"rgb": Base64, "step": n, "time": 초, "speed_kmh": 속도, "steering_deg": 조향각}
# 로컬 입력에만 progress, lane_reward, collision_count, traffic_violations가 추가됩니다.
# 수신 스레드는 추론 중에도 영상을 읽고, 오래된 영상을 최신 영상으로 교체합니다.
condition = threading.Condition()
latest = None
finished = False
receiver_error = None


def receive():
    global latest, finished, receiver_error
    try:
        for line in sys.stdin:
            packet = json.loads(line)
            rgb = np.frombuffer(base64.b64decode(packet['rgb'], validate=True), dtype=np.uint8).reshape(180, 320, 3)
            values = (float(packet['speed_kmh']), float(packet['steering_deg']), float(packet['time']))
            if not np.isfinite(values).all():
                raise ValueError('vehicle state and timestamp must be finite')
            with condition:
                latest = (rgb, *values)
                condition.notify()
    except Exception as exc:
        receiver_error = exc
    finally:
        with condition:
            finished = True
            condition.notify()


def main():
    global latest
    previous_time = None
    threading.Thread(target=receive, daemon=True).start()
    while True:
        with condition:
            condition.wait_for(lambda: latest is not None or finished)
            if latest is None:
                if receiver_error is not None:
                    raise RuntimeError('invalid simulator input') from receiver_error
                return
            observation = latest
            latest = None
        rgb, speed, steering, timestamp = observation
        dt = .02 if previous_time is None else max(.001, timestamp-previous_time)
        previous_time = timestamp
        command = driver.control(rgb, speed, steering, dt=dt)
        # stdout은 제어값 전용입니다. 로그는 print(..., file=sys.stderr)를 사용하세요.
        print(json.dumps([float(command[0]), float(command[1])], allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
