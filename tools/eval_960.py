from pathlib import Path
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    r = YOLO(str(ROOT / "runs_local/notebook/deep_train/deep_yolo26s_960/weights/best.pt")).val(
        data=str(ROOT / "gộp ảnh/body_face_yolo_v2/data.yaml"), split="test", imgsz=960, batch=8, workers=0,
        project=str(ROOT / "runs_local/eval"), name="test960", exist_ok=True, verbose=False)
    print(f"RESULT all mAP50={r.box.map50:.4f} mAP50-95={r.box.map:.4f} P={r.box.mp:.4f} R={r.box.mr:.4f}")
    for i, n in enumerate(["body", "face"]):
        print(f"RESULT {n} mAP50={r.box.ap50[i]:.4f} mAP50-95={r.box.ap[i]:.4f}")
