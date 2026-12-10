"""Gera dataset YOLO sem anotação humana: YOLO-World zero-shot + limpeza por consenso multi-câmera.

1. Amostra frames de todas as câmeras no mesmo instante (tempo da overhead, via sync.json).
2. YOLO-World ("toy car" → robot, "box" → hazard; "combat robot" dá 0 detecções) com conf baixa.
3. Projeta cada detecção no chão. Mantém se: conf alta OU outra câmera vê a mesma classe a < AGREE_FT.
   Consenso resgata detecção fraca verdadeira (câmera longe) e mata falso positivo isolado.
4. Escreve dataset YOLO (split por tempo: últimos 20% = val, evita vazar frames vizinhos).

uso: uv run autolabel.py data/nhrl_may26pro_30lb_W-0 [data/outra_luta ...]
saída: dataset/ (images/, labels/, data.yaml)
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLOWorld
from nhrl import CLASSES, cam_time, ground_point, load, to_floor

PROMPTS = {"toy car": 0, "box": 1}  # prompt → índice em CLASSES
SAMPLE_S = 2.0  # ponytail: 1 frame/2s — decode de 6 câmeras 60fps + YOLO-World-x no MPS ≈ 13s por instante
CONF_MIN = 0.05
CONF_KEEP = 0.5  # acima disso não precisa de consenso
AGREE_FT = 2.0
OUT = Path("dataset")


class SeqReader:
    """Lê em ordem crescente de tempo sem seek (seek em h264 decodifica desde o keyframe: ~20x mais lento)."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.fps, self.i = self.cap.get(cv2.CAP_PROP_FPS), -1

    def at(self, t):
        target = round(t * self.fps)
        if target < 0:
            return None
        while self.i < target:
            if not self.cap.grab():
                return None
            self.i += 1
        return self.cap.retrieve()[1]


def run(dirs):
    m = YOLOWorld("yolov8x-worldv2.pt")
    m.set_classes(list(PROMPTS))
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    stats = {"raw": 0, "kept": 0, "imgs": 0}
    for d in map(Path, dirs):
        cal, sync = load(d)
        caps = {c: SeqReader(d / "video" / f"{c}.mp4") for c in cal["cams"]}
        dur = min(r.cap.get(cv2.CAP_PROP_FRAME_COUNT) / r.fps for r in caps.values())
        # só instantes onde todas as câmeras têm vídeo
        t0 = max(0.0, max(s["offset_s"] for s in sync.values()))
        t1 = dur + min(0.0, min(s["offset_s"] for s in sync.values()))
        ts = np.arange(t0, t1, SAMPLE_S)
        for ti, t in enumerate(ts):
            split = "val" if ti >= 0.8 * len(ts) else "train"
            frames, dets = {}, []  # dets: (cam, cls, conf, xyxy, floor_xy)
            for cam, cap in caps.items():
                f = cap.at(cam_time(t, cam, sync))
                if f is None:
                    continue
                frames[cam] = f
                r = m.predict(f, conf=CONF_MIN, verbose=False, imgsz=960)[0]
                for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    xy = to_floor([ground_point(b, cam)], cal["cams"][cam]["H"])[0]
                    if -1 <= xy[0] <= cal["floor_ft"] + 1 and -1 <= xy[1] <= cal["floor_ft"] + 1:  # fora do chão = torcida
                        dets.append((cam, int(c), s, b, xy))
            stats["raw"] += len(dets)
            keep = [x for x in dets if x[2] >= CONF_KEEP or any(
                o[0] != x[0] and o[1] == x[1] and np.linalg.norm(o[4] - x[4]) < AGREE_FT for o in dets)]
            stats["kept"] += len(keep)
            for cam, f in frames.items():
                name = f"{d.name}_{cam}_{t:07.2f}"
                h, w = f.shape[:2]
                lines = [f"{c} {(b[0] + b[2]) / 2 / w:.5f} {(b[1] + b[3]) / 2 / h:.5f} {(b[2] - b[0]) / w:.5f} {(b[3] - b[1]) / h:.5f}"
                         for cc, c, _, b, _ in keep if cc == cam]
                cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), f)
                (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
                stats["imgs"] += 1
            if ti % 20 == 0:
                print(f"  {d.name} t={t:6.1f}s  {len(dets)} det → {len(keep)} mantidas", flush=True)
    (OUT / "data.yaml").write_text(f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\nnames: {CLASSES}\n")
    print(f"{stats['imgs']} imagens | {stats['raw']} detecções brutas → {stats['kept']} labels ({stats['kept'] / max(1, stats['raw']):.0%})")


if __name__ == "__main__":
    run(sys.argv[1:])
