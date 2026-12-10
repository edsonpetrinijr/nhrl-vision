"""Offset temporal de cada câmera contra a overhead.

Sinal = energia de movimento *no chão*, por célula de CELL_FT×CELL_FT ft (câmeras já em coordenada
de chão via calib.json). Chão só mexe quando robô mexe → sinal comum; torcida/luz de fora fica de fora.
Espacial > escalar: casa ONDE mexeu, não só QUANTO (escalar deu corr 0.37–0.48 em 2 câmeras).
Offset = lag de máxima correlação normalizada, só nas células que a câmera enxerga.

uso: uv run sync.py data/nhrl_may26pro_30lb_W-0
saída: sync.json {cam: {"offset_s": x, "corr": c}}  — somar offset_s ao tempo da câmera → tempo da overhead
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

HZ = 30
MAX_LAG_S = 5.0
REF = "Cage-1-Overhead-High"
FT_RES = 4  # px/ft da vista retificada usada no sinal (baixa de propósito: rápido e robusto)
CELL_FT = 2


def motion_signal(video, H, floor):
    S = int(floor * FT_RES)
    Hs = np.diag([FT_RES, FT_RES, 1.0]) @ np.array(H)
    cap = cv2.VideoCapture(str(video))
    k = CELL_FT * FT_RES
    cells = lambda a: a.reshape(S // k, k, S // k, k).mean(axis=(1, 3)).ravel()
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    seen = cells(cv2.warpPerspective(np.ones((h, w), np.float32), Hs, (S, S))) > 0.9
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / HZ))
    sig, prev, i = [], None, 0
    while cap.grab():
        if i % step == 0:
            f = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            g = cv2.warpPerspective(f, Hs, (S, S)).astype(np.float32)
            g -= g.mean()  # tira mudança global de luz
            sig.append(np.zeros(len(seen)) if prev is None else cells(np.abs(g - prev)))
            prev = g
        i += 1
    sig = np.array(sig)
    sig[:, ~seen] = np.nan  # célula fora do campo de visão
    return sig


def best_lag(ref, x, max_lag):
    """Lag (amostras) que maximiza corr(ref[t], x[t - lag]). ref/x: (T, células), NaN = não visto."""
    z = lambda a: (a - np.nanmean(a, 0)) / (np.nanstd(a, 0) + 1e-9)
    ref, x = z(ref), z(x)
    best = (0, -1.0)
    for lag in range(-max_lag, max_lag + 1):
        a, b = (ref[lag:], x[:len(x) - lag]) if lag >= 0 else (ref[:lag], x[-lag:])
        n = min(len(a), len(b))
        c = float(np.nanmean(a[:n] * b[:n]))
        if c > best[1]:
            best = (lag, c)
    return best


def run(d):
    d = Path(d)
    cal = json.loads((d / "calib.json").read_text())
    sigs = {cam: motion_signal(d / "video" / f"{cam}.mp4", c["H"], cal["floor_ft"]) for cam, c in cal["cams"].items()}
    out = {}
    for cam, s in sigs.items():
        lag, c = best_lag(sigs[REF], s, int(MAX_LAG_S * HZ))
        out[cam] = {"offset_s": round(lag / HZ, 3), "corr": round(c, 3)}
        print(f"  {cam}: offset {lag / HZ:+.3f}s  corr {c:.2f}")
    (d / "sync.json").write_text(json.dumps(out, indent=1))
    np.savez(d / "sync_signals.npz", **sigs)


if __name__ == "__main__":
    run(sys.argv[1])
