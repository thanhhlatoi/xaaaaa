"""Làm sạch body_face_yolo_v2 (chỉ tác động bản v2, không đụng dataset gốc).

Loại: ảnh hỏng, nhãn rỗng/sai định dạng/sai class, tọa độ ngoài [0,1] (cắt lại),
box trùng (giống hệt hoặc IoU>0.95 cùng class), box quá nhỏ (<2px), lệch cặp ảnh-nhãn.
"""
import cv2, numpy as np
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "gộp ảnh" / "body_face_yolo_v2"
EXT = {".jpg", ".jpeg", ".png"}

def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    iw, ih = max(0, min(ax2,bx2)-max(ax1,bx1)), max(0, min(ay2,by2)-max(ay1,by1))
    i = iw*ih; u = a[2]*a[3]+b[2]*b[3]-i
    return i/u if u > 0 else 0

st = Counter()
for split in ("train", "val", "test"):
    idir, ldir = D/"images"/split, D/"labels"/split
    imgs = {p.stem: p for p in idir.iterdir() if p.suffix.lower() in EXT}
    lbls = {p.stem: p for p in ldir.glob("*.txt")}
    for s in set(imgs) ^ set(lbls):
        (imgs.get(s) or lbls[s]).unlink(); st["lệch cặp"] += 1
        imgs.pop(s, None); lbls.pop(s, None)
    for s in list(imgs):
        ip, lp = imgs[s], lbls[s]
        im = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            ip.unlink(); lp.unlink(); st["ảnh hỏng"] += 1; continue
        H, W = im.shape[:2]
        boxes, bad = [], False
        for line in lp.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            p = line.split()
            try:
                c = int(p[0]); x, y, w, h = map(float, p[1:5])
                if len(p) != 5 or c not in (0, 1): raise ValueError
            except ValueError:
                bad = True; break
            x1, y1, x2, y2 = max(0, x-w/2), max(0, y-h/2), min(1, x+w/2), min(1, y+h/2)
            if (x1, y1, x2, y2) != (x-w/2, y-h/2, x+w/2, y+h/2): st["box cắt về [0,1]"] += 1
            w, h = x2-x1, y2-y1
            if w*W < 2 or h*H < 2: st["box quá nhỏ"] += 1; continue
            b = ((x1+x2)/2, (y1+y2)/2, w, h)
            if any(c == c2 and iou(b, b2) > 0.95 for c2, b2 in boxes):
                st["box trùng"] += 1; continue
            boxes.append((c, b))
        if bad or not boxes:
            ip.unlink(); lp.unlink(); st["nhãn sai/rỗng -> xóa cặp"] += 1; continue
        lp.write_text("\n".join(f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for c, b in boxes)+"\n",
                      encoding="utf-8", newline="\n")
        st[f"giữ {split}"] += 1
        for c, _ in boxes: st[f"box class {c} ({split})"] += 1
for f in D.rglob("*.cache"): f.unlink()
for k, v in sorted(st.items()): print(f"{k}: {v}")
