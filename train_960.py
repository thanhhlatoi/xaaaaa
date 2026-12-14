"""Fine-tune imgsz=960 từ best.pt (run notebook) để body (đám đông, box nhỏ) tốt hơn.

Chạy:  venv310\Scripts\python.exe -X utf8 train_960.py
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "gộp ảnh" / "body_face_yolo_v2" / "data.yaml"
START = ROOT / "runs_local" / "notebook" / "deep_train" / "deep_yolo26s" / "weights" / "best.pt"

if __name__ == "__main__":
    YOLO(str(START)).train(
        data=str(DATA),
        project=str(ROOT / "runs_local" / "notebook" / "deep_train"),
        name="deep_yolo26s_960",
        exist_ok=True,
        epochs=40,
        imgsz=960,
        batch=8,            # 960px tốn VRAM hơn; 8 an toàn cho RTX 3060 12GB
        optimizer="AdamW",
        lr0=0.0005,         # fine-tune: lr thấp hơn lần đầu
        lrf=0.02,
        cos_lr=True,
        warmup_epochs=1.0,
        patience=15,
        close_mosaic=10,
        mosaic=1.0,
        mixup=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5, shear=2.0,
        perspective=0.0, flipud=0.0, fliplr=0.5,
        box=7.5, cls=0.7, dfl=1.5,
        workers=2,
        device=0,
        seed=42,
    )
