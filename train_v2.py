"""Fine-tune trên body_face_yolo_v2 (ảnh body đã được gán thêm face).

Chạy:  venv310\Scripts\python.exe -X utf8 train_v2.py
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "gộp ảnh" / "body_face_yolo_v2" / "data.yaml"
START = ROOT / "runs_local" / "deep_train" / "deep_yolo26s_cont" / "weights" / "best.pt"

if __name__ == "__main__":
    YOLO(str(START)).train(
        data=str(DATA),
        project=str(ROOT / "runs_local" / "deep_train"),
        name="deep_yolo26s_v2",
        exist_ok=True,
        epochs=40,
        imgsz=640,
        batch=16,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        close_mosaic=10,
        mosaic=1.0,
        mixup=0.0,        # mixup làm chồng box face/body của 2 ảnh, dễ gây nhầm
        fliplr=0.5,
        flipud=0.0,
        workers=4,
        device=0,
        patience=15,
    )
