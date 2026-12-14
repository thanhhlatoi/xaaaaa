"""Tạo body_face_yolo_v2: tự gán thêm box face (class 1) vào ảnh body.

- Ảnh body_*: giữ nguyên box body, thêm face dò bằng YuNet, chỉ giữ mặt nằm trong 1 box body.
- Ảnh face*: giữ nguyên (cận mặt, chỉ có face).
- Giữ nguyên chia train/val/test của bản gốc; bản gốc không bị sửa.
Chạy:  venv310\Scripts\python.exe -X utf8 tools\add_face_labels.py [--preview N]
"""
import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "gộp ảnh" / "body_face_yolo"
DST = ROOT / "gộp ảnh" / "body_face_yolo_v2"
MODEL = Path(__file__).resolve().parent / "face_detection_yunet_2023mar.onnx"

SCORE = 0.7         # ngưỡng tin cậy của YuNet
MIN_FACE_PX = 10    # mặt nhỏ hơn thế này bỏ qua (nhãn nhiễu)
MAX_SIDE = 1600     # phóng ảnh nhỏ / thu ảnh lớn về cỡ này để dò mặt tốt hơn
MIN_SIDE = 960


def read_boxes(p):
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.split()
        if len(s) == 5:
            rows.append((int(s[0]), *map(float, s[1:])))
    return rows


def detect_faces(det, img):
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) < MIN_SIDE:
        scale = MIN_SIDE / max(h, w)
    elif max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
    im = cv2.resize(img, None, fx=scale, fy=scale) if scale != 1.0 else img
    ih, iw = im.shape[:2]
    det.setInputSize((iw, ih))
    _, faces = det.detect(im)
    out = []
    if faces is None:
        return out
    for f in faces:
        x, y, bw, bh, sc = f[0], f[1], f[2], f[3], f[-1]
        if sc < SCORE:
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(iw, x + bw), min(ih, y + bh)
        if (x2 - x1) / scale < MIN_FACE_PX or (y2 - y1) / scale < MIN_FACE_PX:
            continue
        out.append((x1 / iw, y1 / ih, x2 / iw, y2 / ih))  # chuẩn hóa 0-1
    return out


def face_in_body(face, bodies):
    """Mặt hợp lệ: tâm nằm trong 1 box body và mặt thấp hơn ~55% chiều cao body."""
    fx, fy = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
    fh = face[3] - face[1]
    for _, xc, yc, bw, bh in bodies:
        bx1, by1, bx2, by2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
        if bx1 <= fx <= bx2 and by1 <= fy <= by2 and fh <= 0.55 * bh:
            return True
    return False


def to_line(face):
    x1, y1, x2, y2 = face
    return f"1 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, default=0, help="chỉ vẽ N ảnh mẫu ra tools/preview, không tạo dataset")
    a = ap.parse_args()

    det = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), SCORE, 0.3, 5000)

    if a.preview:
        out_dir = ROOT / "tools" / "preview"
        out_dir.mkdir(exist_ok=True)
        imgs = sorted((SRC / "images" / "train").glob("body_*"))[:: max(1, 2631 // a.preview)][: a.preview]
        for p in imgs:
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            bodies = read_boxes(SRC / "labels" / "train" / f"{p.stem}.txt")
            for _, xc, yc, bw, bh in bodies:
                cv2.rectangle(img, (int((xc - bw / 2) * w), int((yc - bh / 2) * h)),
                              (int((xc + bw / 2) * w), int((yc + bh / 2) * h)), (0, 200, 0), 2)
            for f in detect_faces(det, img):
                col = (0, 0, 255) if face_in_body(f, bodies) else (255, 0, 255)
                cv2.rectangle(img, (int(f[0] * w), int(f[1] * h)), (int(f[2] * w), int(f[3] * h)), col, 2)
            ok, buf = cv2.imencode(".jpg", img)
            buf.tofile(str(out_dir / f"{p.stem}.jpg"))
        print("Đã ghi preview vào", out_dir)
        return

    if DST.exists():
        raise SystemExit(f"{DST} đã tồn tại, xóa/đổi tên trước khi chạy lại")
    stats = {"body_imgs": 0, "faces_added": 0, "imgs_with_face": 0, "face_imgs": 0}
    for split in ("train", "val", "test"):
        (DST / "images" / split).mkdir(parents=True)
        (DST / "labels" / split).mkdir(parents=True)
        for p in sorted((SRC / "images" / split).iterdir()):
            lbl = SRC / "labels" / split / f"{p.stem}.txt"
            di, dl = DST / "images" / split / p.name, DST / "labels" / split / lbl.name
            try:
                os.link(p, di)  # hardlink, không tốn thêm ổ đĩa
            except OSError:
                shutil.copy2(p, di)
            if not p.stem.lower().startswith("body"):
                shutil.copy2(lbl, dl)
                stats["face_imgs"] += 1
                continue
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            lines = lbl.read_text(encoding="utf-8").splitlines()
            lines = [l for l in lines if l.strip()]
            new = []
            if img is not None:
                bodies = read_boxes(lbl)
                new = [to_line(f) for f in detect_faces(det, img) if face_in_body(f, bodies)]
            dl.write_text("\n".join(lines + new) + "\n", encoding="utf-8", newline="\n")
            stats["body_imgs"] += 1
            stats["faces_added"] += len(new)
            stats["imgs_with_face"] += bool(new)
    (DST / "classes.txt").write_text("body\nface\n", encoding="utf-8")
    (DST / "data.yaml").write_text(
        f"path: {DST.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "nc: 2\nnames:\n  0: body\n  1: face\n", encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
