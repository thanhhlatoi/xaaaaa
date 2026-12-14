"""Test model body/face đã train.

  venv310\Scripts\python.exe -X utf8 test_model.py                  # WEBCAM (q/Esc: thoát, s: chụp ảnh)
  venv310\Scripts\python.exe -X utf8 test_model.py --cam 1          # chọn webcam khác
  venv310\Scripts\python.exe -X utf8 test_model.py "D:\anh.jpg"      # ảnh / thư mục / video của bạn
  venv310\Scripts\python.exe -X utf8 test_model.py random           # 8 ảnh ngẫu nhiên trong tập test
Kết quả ảnh/video nằm trong runs_local\test_predict
"""
import argparse
import random
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs_local" / "notebook" / "deep_train"
# Bản 960 (tốt nhất). Muốn dùng bản 640: đổi thành "deep_yolo26s" và IMGSZ = 640
MODEL = RUNS / "deep_yolo26s_960" / "weights" / "best.pt"
IMGSZ = 960
CONF = 0.35
OUT = ROOT / "runs_local" / "test_predict"


def run_webcam(model, cam):
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được webcam số {cam}. Thử --cam 1, hoặc đóng app đang dùng camera.")
    title = "Body / Face - q: thoat, s: chup anh"
    prev = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Không đọc được hình từ webcam.")
                break
            r = model.predict(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
            view = r.plot()
            cls = r.boxes.cls.tolist()
            now = time.time()
            fps = 1 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(view, f"body: {cls.count(0)}  face: {cls.count(1)}  FPS: {fps:.0f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                OUT.mkdir(parents=True, exist_ok=True)
                path = OUT / f"webcam_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                ok, buf = cv2.imencode(".jpg", view)  # tofile: ghi được đường dẫn có dấu
                buf.tofile(str(path))
                print("Đã lưu:", path)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_files(model, source):
    results = model.predict(source, imgsz=1280, conf=0.25, save=True, stream=True,
                            project=str(OUT), name="run", exist_ok=True, verbose=False)
    for r in results:
        cls = r.boxes.cls.tolist()
        print(f"{Path(r.path).name}: body={cls.count(0)}  face={cls.count(1)}")
    print("Ảnh kết quả:", OUT / "run")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="webcam")
    ap.add_argument("--cam", type=int, default=0)
    a = ap.parse_args()

    model = YOLO(str(MODEL))
    if a.source == "webcam":
        run_webcam(model, a.cam)
    elif a.source == "random":
        imgs = sorted((ROOT / "gộp ảnh" / "body_face_yolo_v2" / "images" / "test").glob("body_*"))
        run_files(model, [str(p) for p in random.sample(imgs, 8)])
    else:
        run_files(model, a.source)
