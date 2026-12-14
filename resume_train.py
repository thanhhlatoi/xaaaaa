"""Resume lần train chuyên sâu yolo26s (dừng ở epoch 41/80) trên GPU local.

Chạy:  venv310\Scripts\python.exe resume_train.py
Bản gốc trong 'gộp ảnh\runs' không bị sửa; kết quả ghi vào 'runs_local'.
"""
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SRC_RUN = ROOT / "gộp ảnh" / "runs" / "deep_train" / "deep_yolo26s"
DATASET = ROOT / "gộp ảnh" / "body_face_yolo"
PROJECT = ROOT / "runs_local" / "deep_train"
DST_RUN = PROJECT / "deep_yolo26s"

# data.yaml cục bộ (bản gốc trỏ tới /content/drive/... của Colab)
local_yaml = ROOT / "data_local.yaml"
local_yaml.write_text(
    f"path: {DATASET.as_posix()}\n"
    "train: images/train\nval: images/val\ntest: images/test\n"
    "nc: 2\nnames:\n  0: body\n  1: face\n",
    encoding="utf-8",
)

# Sao chép run (chỉ khi chưa có) để không sửa bản gốc
if not DST_RUN.exists():
    DST_RUN.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC_RUN, DST_RUN)

last = DST_RUN / "weights" / "last.pt"

# Sửa đường dẫn Colab trong checkpoint để resume đọc đúng đường dẫn máy này
ckpt = torch.load(last, map_location="cpu", weights_only=False)
args = ckpt["train_args"]
args["data"] = str(local_yaml)
args["project"] = str(PROJECT)
args["workers"] = 4
args["device"] = 0

# Optimizer state được lưu FP16 -> đổi về FP32 để khớp tham số (tránh lỗi fused Adam dtype)
for st in ckpt["optimizer"]["state"].values():
    for k, v in st.items():
        if torch.is_tensor(v) and v.is_floating_point():
            st[k] = v.float()
for key in ("model", "ema"):
    if ckpt.get(key) is not None:
        ckpt[key] = ckpt[key].float()
torch.save(ckpt, last)
print("Resume từ epoch", ckpt["epoch"] + 1, "/", args["epochs"])

if __name__ == "__main__":
    YOLO(str(last)).train(resume=True)
