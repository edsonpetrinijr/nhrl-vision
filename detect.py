"""Roda o detector nas câmeras fixas de uma luta → detections.csv (já projetado no chão, no tempo da overhead).

Cada detecção leva um histograma de cor (hue×sat) do recorte → re-ID no tracker depois de colisão.

uso: uv run detect.py data/nhrl_may26pro_30lb_W-1 [pesos] [t0 t1]   (t0/t1 = janela em s no tempo da overhead)
"""
import csv, sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from nhrl import ground_point, load, to_floor

HZ = 15
CONF = 0.25
IMGSZ = 800  # igual ao treino
HIST_BINS = (8, 4)


def color_hist(f, b):
    x1, y1, x2, y2 = map(int, b)
    crop = f[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return np.zeros(np.prod(HIST_BINS))
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).ravel()
    return h / (h.sum() + 1e-9)


def run(d, weights="runs/detect/nhrl/weights/best.pt", t0=0.0, t1=1e9):
    t0, t1 = float(t0), float(t1)
    d = Path(d)
    cal, sync = load(d)
    model = YOLO(weights)
    if "world" in str(weights):  # baseline zero-shot; mesmos índices de CLASSES (robot=0, hazard=1)
        model.set_classes(["toy car", "box"])
    rows = []
    for cam, c in cal["cams"].items():
        cap = cv2.VideoCapture(str(d / "video" / f"{cam}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps / HZ))
        i, n = 0, 0
        while cap.grab():
            t_cam = i / fps
            if i % step == 0 and t0 <= t_cam + sync[cam]["offset_s"] <= t1:
                f = cap.retrieve()[1]
                r = model.predict(f, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
                for b, k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    fx, fy = to_floor([ground_point(b, cam)], c["H"])[0]
                    if not (-1 <= fx <= cal["floor_ft"] + 1 and -1 <= fy <= cal["floor_ft"] + 1):
                        continue
                    rows.append([cam, round(t_cam, 3), round(t_cam + sync[cam]["offset_s"], 3), int(k), round(s, 3),
                                 *[round(v, 1) for v in b], round(float(fx), 3), round(float(fy), 3),
                                 " ".join(f"{v:.3f}" for v in color_hist(f, b))])
                    n += 1
            i += 1
        print(f"  {cam}: {n} detecções")
    with open(d / "detections.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cam", "t_cam", "t", "cls", "conf", "x1", "y1", "x2", "y2", "fx", "fy", "hist"])
        w.writerows(rows)
    print(f"{len(rows)} detecções → {d}/detections.csv")


if __name__ == "__main__":
    run(*sys.argv[1:5])
