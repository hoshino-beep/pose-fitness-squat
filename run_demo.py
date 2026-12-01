"""逐帧分析用户指定的深蹲视频。

用法示例：
    python run_demo.py "D:/videos/squat.mp4"
"""
from pathlib import Path
import json
import os
import sys

R = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(R / "runtime_config")
os.environ["YOLO_AUTOINSTALL"] = "false"
sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch

torch.set_num_threads(4)
cv2.setNumThreads(1)
sys.path.insert(0, str(R / "source"))
from ultralytics import YOLO

# COCO 姿态关键点编号：肩=5/6，髋=11/12，膝=13/14，踝=15/16。
LEFT_KNEE = (11, 13, 15)
RIGHT_KNEE = (12, 14, 16)
CONFIDENCE_THRESHOLD = 0.5
DOWN_ANGLE = 100.0       # 膝角低于此值，认为进入下蹲阶段
UP_ANGLE = 160.0         # 膝角高于此值，认为回到站立阶段
CONFIRM_FRAMES = 2       # 连续确认帧数，减少单帧抖动
SMOOTHING_WINDOW = 5     # 最近 5 个连续有效角度取中位数，过滤单帧跳动


def report(data, output_path):
    """保存并打印本次运行摘要，不覆盖之前的视频报告。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(data, indent=2, ensure_ascii=False), flush=True)


def angle(a, b, c):
    """计算点 a-b-c 在 b 点的二维夹角，结果范围为 0 到 180 度。"""
    u = a - b
    v = c - b
    denominator = np.linalg.norm(u) * np.linalg.norm(v)
    if denominator < 1e-9:
        return None
    cosine = np.dot(u, v) / denominator
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def select_person(keypoints, boxes, person_index=None):
    """多人时选一人：可用 --person 指定检测序号，否则选框面积最大者。"""
    if len(keypoints) == 0:
        return None, None
    if person_index is not None:
        if person_index < 0 or person_index >= len(keypoints):
            return None, None
        return person_index, keypoints[person_index]
    if boxes is not None and len(boxes) == len(keypoints):
        xyxy = boxes.xyxy.cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        index = int(np.argmax(areas))
    else:
        # 没有检测框时的安全回退：采用模型返回的第一个人。
        index = 0
    return index, keypoints[index]


def reliable_knee_angles(person):
    """只有髋、膝、踝三个点都达到置信度要求，才计算该侧膝角。"""
    result = {}
    # 某些视频帧可能有检测框但没有姿态点，或姿态点数量不完整。
    # 这类帧作为无效帧处理，不能直接索引并让整个视频中断。
    if person is None or np.asarray(person).ndim != 2 or person.shape[0] < 17 or person.shape[1] < 3:
        return result
    for name, ids in (("left_knee", LEFT_KNEE), ("right_knee", RIGHT_KNEE)):
        points = person[list(ids)]
        if not np.isfinite(points).all():
            continue
        if np.min(points[:, 2]) < CONFIDENCE_THRESHOLD:
            continue
        value = angle(*points[:, :2])
        if value is not None:
            result[name] = value
    return result


def smooth_knee_angles(angles, history):
    """对每侧膝角分别做短窗口中位数平滑；只使用连续有效帧。"""
    smoothed = {}
    for side in history:
        if side not in angles:
            # 某侧关键点丢失后，不把丢失前的角度带过缺口。
            history[side].clear()
    for side, value in angles.items():
        history[side].append(value)
        if len(history[side]) > SMOOTHING_WINDOW:
            history[side].pop(0)
        smoothed[side] = float(np.median(history[side]))
    return smoothed


def form_tip(angles):
    """给出谨慎的二维膝盖方向提示；需要正面或斜前方拍摄才较有参考性。"""
    if "left_knee" not in angles or "right_knee" not in angles:
        return "单侧关键点有效，无法比较膝盖方向"
    difference = abs(angles["left_knee"] - angles["right_knee"])
    if difference >= 25:
        return "两侧膝角差异较大，请检查拍摄角度或左右动作"
    return "未发现明显左右膝角差异（二维粗略提示）"


def update_squat_state(angles, state, count, below_count, above_count):
    """用有效膝角更新计数；无效帧不改阶段/次数，但打断连续确认。"""
    if not angles:
        return state, count, 0, 0, None, "关键点不清晰，请调整位置或光线"

    # 两侧角度都可靠时取平均；只有一侧可靠时允许单侧工作。
    knee_angle = float(np.mean(list(angles.values())))
    if state == "standing":
        below_count = below_count + 1 if knee_angle < DOWN_ANGLE else 0
        above_count = 0
        if below_count >= CONFIRM_FRAMES:
            state = "squatting"
            below_count = 0
    else:
        above_count = above_count + 1 if knee_angle > UP_ANGLE else 0
        below_count = 0
        if above_count >= CONFIRM_FRAMES:
            state = "standing"
            count += 1
            above_count = 0

    if knee_angle < DOWN_ANGLE:
        tip = "已达到设定下蹲深度"
    elif knee_angle > UP_ANGLE:
        tip = "站立阶段，准备下一次"
    else:
        tip = "动作进行中；膝角阈值仅供演示"
    return state, count, below_count, above_count, knee_angle, tip


def parse_args():
    """读取视频路径和目标人物序号。"""
    import argparse

    parser = argparse.ArgumentParser(description="分析本地视频中的深蹲姿态（仅供演示参考）")
    parser.add_argument("video", type=Path, help="要分析的视频文件路径")
    parser.add_argument("--person", type=int, default=None, help="多人画面中的目标序号，从 0 开始")
    args = parser.parse_args()
    if args.person is not None and args.person < 0:
        parser.error("--person 必须是从 0 开始的非负序号")
    return args.video, args.person


def main():
    video_path, person_index = parse_args()
    if not video_path.is_absolute():
        video_path = (Path.cwd() / video_path).resolve()
    if not video_path.is_file():
        raise SystemExit(f"找不到视频文件：{video_path.name}\n用法：python run_demo.py <视频路径> [--person 0]")

    model_path = R / "weights" / "yolov8n-pose.pt"
    if not model_path.is_file():
        raise SystemExit(f"找不到模型权重：{model_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"OpenCV 无法打开视频：{video_path.name}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0
    output_dir = R / "outputs"
    output_video = output_dir / f"{video_path.stem}_squat_result.mp4"
    report_path = output_dir / f"{video_path.stem}_report.json"
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise SystemExit(f"无法创建输出视频：{output_video}")

    model = YOLO(str(model_path))
    state = "standing"
    count = 0
    below_count = 0
    above_count = 0
    frame_index = 0
    invalid_frames = 0
    angle_samples = []
    angle_history = {"left_knee": [], "right_knee": []}
    keypoint_frames = []
    side_difference_frames = 0
    form_tips = {}

    try:
        # source 直接传入已打开的视频流，stream=True 按帧返回检测结果。
        results = model.predict(source=str(video_path), device="cpu", imgsz=640, stream=True, verbose=False)
        for result in results:
            frame_index += 1
            frame = result.orig_img.copy()
            keypoints = None if result.keypoints is None else result.keypoints.data.cpu().numpy()
            selected_index, person = select_person(keypoints, result.boxes, person_index)

            if person is None:
                angles = {}
                invalid_frames += 1
            else:
                keypoint_frames.append(frame_index)
                angles = reliable_knee_angles(person)
                if not angles:
                    invalid_frames += 1

            if angles:
                filtered_angles = smooth_knee_angles(angles, angle_history)
            else:
                # 无效帧会重置窗口，不跨遮挡推测角度。
                angle_history["left_knee"].clear()
                angle_history["right_knee"].clear()
                filtered_angles = {}

            state, count, below_count, above_count, knee_angle, tip = update_squat_state(
                filtered_angles, state, count, below_count, above_count
            )
            posture_tip = form_tip(filtered_angles) if filtered_angles else "姿态关键点无效，暂不评价"
            form_tips[posture_tip] = form_tips.get(posture_tip, 0) + 1
            if len(filtered_angles) == 2 and abs(filtered_angles["left_knee"] - filtered_angles["right_knee"]) >= 25:
                side_difference_frames += 1
            if knee_angle is not None:
                angle_samples.append(knee_angle)

            # 绘制模型骨架，再叠加状态文字。无效时绝不假设膝角为 0 度。
            if person is not None:
                frame = result.plot()
            text = f"Squats: {count} | State: {state}"
            cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)
            if knee_angle is not None:
                cv2.putText(frame, f"Knee angle: {knee_angle:.1f} deg", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
            cv2.putText(frame, tip, (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
            cv2.putText(frame, posture_tip, (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2)
            writer.write(frame)

            if frame_index % 100 == 0:
                print(f"已处理 {frame_index} 帧，当前计数：{count}", flush=True)
    finally:
        capture.release()
        writer.release()

    report({
        "video": video_path.name,
        "output_video": output_video.name,
        "frames_processed": frame_index,
        "people_selection": "指定序号" if person_index is not None else "最大检测框（通常为最近/最大的人）",
        "selected_person_index": person_index,
        "squat_count": count,
        "final_state": state,
        "invalid_frames": invalid_frames,
        "valid_angle_frames": len(angle_samples),
        "frames_with_large_left_right_angle_difference": side_difference_frames,
        "posture_tip_frame_counts": form_tips,
        "mean_knee_angle_degrees": float(np.mean(angle_samples)) if angle_samples else None,
        "model": "weights/yolov8n-pose.pt",
        "thresholds": {"confidence": CONFIDENCE_THRESHOLD, "down_angle": DOWN_ANGLE, "up_angle": UP_ANGLE, "confirm_frames": CONFIRM_FRAMES},
        "temporal_smoothing": {"method": "per_side_moving_median", "window_frames": SMOOTHING_WINDOW, "resets_on_invalid_keypoints": True},
        "note": "膝角经短窗口中位数平滑以减少单帧跳动；关键点无效时重置窗口，不跨遮挡推测角度。膝部提示只比较左右二维膝角差异，受拍摄方向、遮挡和个体差异影响，不等同于膝内扣诊断或专业动作评估。请逐段人工核对。",
    }, report_path)


if __name__ == "__main__":
    main()
