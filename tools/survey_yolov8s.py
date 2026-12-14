"""Chạy nốt khảo sát yolov8s (bị dừng ở epoch 10/15) rồi lập bảng so sánh 3 model trên tập val."""
import csv
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SURVEY = ROOT / "runs_local" / "notebook" / "survey_3_models"
DATA = ROOT / "gộp ảnh" / "body_face_yolo_v2" / "data.yaml"

if __name__ == "__main__":
    last = SURVEY / "yolov8s" / "weights" / "last.pt"
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    if ckpt.get("optimizer") is not None:  # còn dở dang -> resume
        # optimizer lưu FP16 -> đổi về FP32 để tránh lỗi fused Adam dtype
        for st in ckpt["optimizer"]["state"].values():
            for k, v in st.items():
                if torch.is_tensor(v) and v.is_floating_point():
                    st[k] = v.float()
        for key in ("model", "ema"):
            if ckpt.get(key) is not None:
                ckpt[key] = ckpt[key].float()
        ckpt["train_args"]["workers"] = 2
        torch.save(ckpt, last)
        print("Resume yolov8s từ epoch", ckpt["epoch"] + 1)
        YOLO(str(last)).train(resume=True)

    rows = []
    for name in ("yolo26s", "yolo11s", "yolov8s"):
        r = YOLO(str(SURVEY / name / "weights" / "best.pt")).val(
            data=str(DATA), split="val", imgsz=640, workers=0, verbose=False,
            project=str(ROOT / "runs_local" / "eval"), name=f"survey_{name}", exist_ok=True)
        rows.append({"Model": name, "mAP@0.5": round(float(r.box.map50), 4),
                     "mAP@0.5:0.95": round(float(r.box.map), 4), "Precision": round(float(r.box.mp), 4),
                     "Recall": round(float(r.box.mr), 4), "Inference_ms": round(float(r.speed["inference"]), 2)})
    rows.sort(key=lambda x: -x["mAP@0.5:0.95"])
    with open(SURVEY / "benchmark_3_models.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("RESULT", r)
