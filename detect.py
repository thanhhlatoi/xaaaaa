"""Vẽ box người (yolo26x gốc) và box mặt (model đã train + YuNet).

  venv310\Scripts\python.exe -X utf8 detect.py                 # webcam (q/Esc: thoát)
  venv310\Scripts\python.exe -X utf8 detect.py "D:\anh.jpg"     # một ảnh hoặc một thư mục ảnh
Ảnh kết quả nằm trong runs_local\detect
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs_local" / "detect"

person_model = YOLO(str(ROOT / "yolo26x.pt"))
face_model = YOLO(str(ROOT / "runs_local" / "notebook" / "deep_train" / "deep_yolo26s_960" / "weights" / "best.pt"))
yunet = cv2.FaceDetectorYN.create(str(ROOT / "tools" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7)


def overlap(a, b):
    """IoU của 2 box (x1, y1, x2, y2)."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def yolo_faces(img):
    """Dò mặt trên cả ảnh và 6 ô cắt chồng nhau (phóng to để bắt mặt nhỏ)."""
    h, w = img.shape[:2]
    tw, th = int(w * 0.5), int(h * 0.6)
    offsets = [(x, y) for y in (0, h - th) for x in (0, (w - tw) // 2, w - tw)]
    crops = [(0, 0, img)] + [(x, y, img[y:y + th, x:x + tw]) for x, y in offsets]
    boxes, scores = [], []
    for x, y, crop in crops:
        r = face_model.predict(crop, imgsz=1280, conf=0.25, classes=[1], verbose=False)[0].boxes
        for b, sc in zip(r.xyxy.tolist(), r.conf.tolist()):
            boxes.append([b[0] + x, b[1] + y, b[2] + x, b[3] + y])
            scores.append(sc)
    if not boxes:
        return []
    keep = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores), 0.3)  # bỏ box trùng giữa các ô
    return [boxes[i] for i in keep]


def detect(img):
    size = min(1280, max(640, max(img.shape[:2])))  # ảnh nhỏ mà phóng quá to thì box bị cụt
    people = person_model.predict(img, imgsz=size, conf=0.2, classes=[0], verbose=False)[0].boxes.xyxy.tolist()
    faces = yolo_faces(img)
    yunet.setInputSize((img.shape[1], img.shape[0]))
    found = yunet.detect(img)[1]
    for f in ([] if found is None else found):
        box = [float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3])]
        if all(overlap(box, other) < 0.3 for other in faces):  # tránh vẽ 2 box cho 1 mặt
            faces.append(box)
    return people, faces


def draw(img, people, faces):
    for boxes, color, name in ((people, (255, 80, 0), "nguoi"), (faces, (0, 220, 255), "mat")):
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, name, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, f"nguoi: {len(people)}  mat: {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return img


def run_webcam():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Không mở được webcam.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("q: thoat", draw(frame, *detect(frame)))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


def run_files(source):
    source = Path(source)
    files = sorted(source.iterdir()) if source.is_dir() else [source]
    OUT.mkdir(parents=True, exist_ok=True)
    for p in files:
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            continue
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)  # đọc được đường dẫn có dấu
        if img is None:
            print("Không đọc được:", p)
            continue
        people, faces = detect(img)
        cv2.imencode(".jpg", draw(img, people, faces))[1].tofile(str(OUT / f"{p.stem}.jpg"))
        print(f"{p.name}: nguoi={len(people)}  mat={len(faces)}")
    print("Ảnh kết quả:", OUT)


if __name__ == "__main__":
    run_files(sys.argv[1]) if len(sys.argv) > 1 else run_webcam()
