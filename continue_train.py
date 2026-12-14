"""Train tiếp 39 epoch từ trọng số epoch 41 (last.pt) của run deep_yolo26s.

Không resume optimizer (bị lỗi dtype fused Adam); nạp trọng số rồi train tiếp
với cùng tham số augmentation/loss, lr bắt đầu ở mức lr của epoch 41 và giảm cosine.
Chạy:  venv310\Scripts\python.exe -X utf8 continue_train.py
"""
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SRC_LAST = ROOT / "gộp ảnh" / "runs" / "deep_train" / "deep_yolo26s" / "weights" / "last.pt"
DATA = ROOT / "data_local.yaml"  # do resume_train.py tạo; trỏ tới body_face_yolo local
PROJECT = ROOT / "runs_local" / "deep_train"

if __name__ == "__main__":
    ckpt = torch.load(SRC_LAST, map_location="cpu", weights_only=False)
    args = dict(ckpt["train_args"])
    done = ckpt["epoch"] + 1
    remaining = args["epochs"] - done
    print(f"Đã train {done} epoch, train tiếp {remaining} epoch")

    # Bỏ các khóa do ultralytics tự quản lý / sẽ đặt lại
    for k in ("model", "data", "project", "name", "resume", "epochs", "save_dir",
              "lr0", "lrf", "warmup_epochs", "workers", "device", "exist_ok", "task", "mode"):
        args.pop(k, None)

    YOLO(str(SRC_LAST)).train(
        data=str(DATA),
        project=str(PROJECT),
        name="deep_yolo26s_cont",
        exist_ok=True,
        epochs=remaining,
        lr0=0.0005,          # ~ lr của epoch 41 trong lịch cosine gốc
        lrf=0.02,            # lr cuối = 0.0005 * 0.02 = 1e-5 (như lịch gốc)
        warmup_epochs=1.0,   # làm nóng ngắn vì optimizer bắt đầu lại
        workers=4,
        device=0,
        **{k: v for k, v in args.items() if k not in ("epochs",)},
    )
