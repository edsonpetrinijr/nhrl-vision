"""Helpers compartilhados: calibração, sync, projeção pro chão."""
import json
from pathlib import Path
import cv2
import numpy as np

REF = "Cage-1-Overhead-High"
CLASSES = ["robot", "hazard"]


def load(d):
    d = Path(d)
    cal = json.loads((d / "calib.json").read_text())
    sync = json.loads((d / "sync.json").read_text())
    return cal, sync


def cam_time(t_ref, cam, sync):
    """Tempo da overhead → tempo no vídeo da câmera."""
    return t_ref - sync[cam]["offset_s"]


def ground_point(box, cam):
    """Ponto do bbox que toca o chão. Overhead ≈ de cima → centro. Laterais → meio da base
    (objeto alto estica pra longe da câmera na projeção; a base é o que está no chão)."""
    x1, y1, x2, y2 = box
    if cam == REF:
        return (x1 + x2) / 2, (y1 + y2) / 2
    return (x1 + x2) / 2, y2 - 0.1 * (y2 - y1)  # ponytail: 10% acima da base — sombra/roda. Ajustar se viés aparecer


def to_floor(pts, H):
    pts = np.float32(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.array(H)).reshape(-1, 2)


def read_frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, f = cap.read()
    return f if ok else None
