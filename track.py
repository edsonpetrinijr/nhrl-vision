"""Fusão multi-câmera + tracker de N alvos → trajetórias no chão.

Por instante (tempo da overhead, HZ):
  1. fusão: agrupa detecções das câmeras no chão (< FUSE_FT, no máx 1 por câmera por grupo),
     posição = média ponderada (conf × peso da câmera), aparência = histograma de cor médio.
  2. tracking por classe: Kalman velocidade-constante + Hungarian (custo = distância + aparência).
     N livre: track nasce se ≥BIRTH_MIN_CAMS câmeras concordam (ou conf alta), confirma após
     CONFIRM_HITS acertos, morre após MAX_MISS_S sem ver. Colisão (robôs viram 1 blob) →
     o track sem medição segue pela predição e a aparência recupera o ID quando separam.

uso: uv run track.py data/nhrl_may26pro_30lb_W-1
saída: tracks.csv (t, id, cls, x, y, vx, vy, speed, heading_deg, n_cams, status) + tracks_preview.mp4
"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from nhrl import CLASSES, REF, load

HZ = 15
FUSE_FT = 2.5  # laterais erram ~0.5–1 ft (calibração sem lente) → raio folgado
SAME_CAM_FT = 1.0  # mesma câmera, < isso = pedaço/duplicata do mesmo robô
LATERAL_W = 0.5  # ponytail: peso fixo pras laterais; upgrade = peso por distância câmera→ponto
GATE_FT = 3.0
HIST_W = 1.0
BIRTH_MIN_CAMS = 3  # sem overhead, precisa de 3 câmeras concordando
CONFIRM_HITS = 3
BIRTH_SEP_FT = 2.0  # não nasce track colado num vivo: é pedaço/duplicata, não robô novo
MAX_MISS_S = 2.0
ACCEL_STD = 15.0  # ft/s² — robô de 30lb acelera/bate forte
MEAS_STD = 0.4  # ft — erro de calibração + ponto de contato
PX_PER_FT = 40

DT = 1 / HZ
F = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1]], float)
Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
G = np.array([[DT**2 / 2, 0], [0, DT**2 / 2], [DT, 0], [0, DT]])
Q = G @ G.T * ACCEL_STD**2
R = np.eye(2) * MEAS_STD**2


def hist_dist(a, b):
    return float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(a * b)))))  # Hellinger, 0 = igual


class Track:
    n = 0

    def __init__(self, c):
        Track.n += 1
        self.id, self.cls = Track.n, c["cls"]
        self.x = np.array([*c["xy"], 0, 0], float)
        self.P = np.diag([MEAS_STD**2, MEAS_STD**2, 25, 25])
        self.hist, self.hits, self.miss, self.confirmed, self.n_cams = c["hist"], 1, 0, False, len(c["cams"])

    def predict(self):
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q

    def update(self, c):
        S = Hm @ self.P @ Hm.T + R / max(1, len(c["cams"]))  # mais câmeras concordando → medição mais confiável
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (c["xy"] - Hm @ self.x)
        self.P = (np.eye(4) - K @ Hm) @ self.P
        self.hist = 0.9 * self.hist + 0.1 * c["hist"]
        self.hits, self.miss, self.n_cams = self.hits + 1, 0, len(c["cams"])
        self.confirmed |= self.hits >= CONFIRM_HITS


def fuse(dets):
    kept = []  # 1º: dedup dentro de cada câmera (fica a de maior conf)
    for x in sorted(dets, key=lambda x: -x["conf"]):
        if not any(k["cam"] == x["cam"] and np.linalg.norm(k["xy"] - x["xy"]) < SAME_CAM_FT for k in kept):
            kept.append(x)
    clusters = []
    for x in kept:
        cands = [(np.linalg.norm(c["xy"] - x["xy"]), c) for c in clusters if x["cam"] not in c["cams"]]
        cands = [p for p in cands if p[0] < FUSE_FT]
        if not cands:
            clusters.append({"cls": x["cls"], "cams": {x["cam"]}, "items": [x], "xy": x["xy"]})
            continue
        c = min(cands, key=lambda p: p[0])[1]
        c["cams"].add(x["cam"])
        c["items"].append(x)
        w = np.array([i["conf"] * (1.0 if i["cam"] == REF else LATERAL_W) for i in c["items"]])
        c["xy"] = (np.array([i["xy"] for i in c["items"]]) * w[:, None]).sum(0) / w.sum()
    for c in clusters:
        c["conf"] = max(i["conf"] for i in c["items"])
        h = np.mean([i["hist"] for i in c["items"]], axis=0)
        c["hist"] = h / (h.sum() + 1e-9)
    return clusters


def step(tracks, clusters):
    for t in tracks:
        t.predict()
    if tracks and clusters:
        cost = np.full((len(tracks), len(clusters)), 1e6)
        for i, t in enumerate(tracks):
            gate = GATE_FT * (1 + t.miss / HZ)  # incerteza cresce enquanto não vê
            for j, c in enumerate(clusters):
                dd = np.linalg.norm(Hm @ t.x - c["xy"])
                if dd < gate:
                    cost[i, j] = dd / gate + HIST_W * hist_dist(t.hist, c["hist"])
        rows, cols = linear_sum_assignment(cost)
        pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < 1e6]
    else:
        pairs = []
    matched_t, matched_c = {r for r, _ in pairs}, {c for _, c in pairs}
    for r, c in pairs:
        tracks[r].update(clusters[c])
    for i, t in enumerate(tracks):
        if i not in matched_t:
            t.miss += 1
    for j, c in enumerate(clusters):
        if j in matched_c or not (len(c["cams"]) >= BIRTH_MIN_CAMS or (REF in c["cams"] and len(c["cams"]) >= 2)):
            continue
        if any(np.linalg.norm(Hm @ t.x - c["xy"]) < BIRTH_SEP_FT for t in tracks):
            continue
        tracks.append(Track(c))
    return [t for t in tracks if t.miss <= (MAX_MISS_S * HZ if t.confirmed else 2)]


def run(d):
    d = Path(d)
    cal, _ = load(d)
    by_step = defaultdict(list)
    with open(d / "detections.csv") as fh:
        for r in csv.DictReader(fh):
            by_step[round(float(r["t"]) * HZ)].append({
                "cam": r["cam"], "cls": int(r["cls"]), "conf": float(r["conf"]),
                "xy": np.array([float(r["fx"]), float(r["fy"])]),
                "hist": np.array([float(v) for v in r["hist"].split()])})

    S = int(cal["floor_ft"] * PX_PER_FT)
    Htop = np.diag([PX_PER_FT, PX_PER_FT, 1.0]) @ np.array(cal["cams"][REF]["H"])
    cap = cv2.VideoCapture(str(d / "video" / f"{REF}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter(str(d / "tracks_preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), HZ, (S, S))
    rng = np.random.default_rng(0)
    color = defaultdict(lambda: tuple(int(v) for v in rng.integers(60, 255, 3)))

    tracks, rows, trails = {0: [], 1: []}, [], defaultdict(list)
    Track.n = 0
    i = 0
    while cap.grab():
        if i % max(1, round(fps / HZ)):
            i += 1
            continue
        t = i / fps
        k = round(t * HZ)
        i += 1
        dets = by_step.get(k, [])
        vis = cv2.warpPerspective(cap.retrieve()[1], Htop, (S, S))
        for cls in (0, 1):
            cl = fuse([x for x in dets if x["cls"] == cls])
            tracks[cls] = step(tracks[cls], cl)
            for c in cl:
                cv2.circle(vis, tuple((c["xy"] * PX_PER_FT).astype(int)), 3, (200, 200, 200), -1)
            for tr in tracks[cls]:
                if not tr.confirmed:
                    continue
                x, y, vx, vy = tr.x
                sp = float(np.hypot(vx, vy))
                status = "seen" if tr.miss == 0 else "pred"
                rows.append([round(t, 3), tr.id, CLASSES[cls], round(x, 3), round(y, 3), round(vx, 2), round(vy, 2),
                             round(sp, 2), round(float(np.degrees(np.arctan2(vy, vx))), 1) if sp > 0.5 else "",
                             tr.n_cams if tr.miss == 0 else 0, status])
                p = (int(x * PX_PER_FT), int(y * PX_PER_FT))
                trails[tr.id] = (trails[tr.id] + [p])[-45:]
                col = color[tr.id] if cls == 0 else (128, 128, 128)
                cv2.polylines(vis, [np.array(trails[tr.id], np.int32)], False, col, 2)
                cv2.circle(vis, p, 14, col, 2 if status == "seen" else 1)
                cv2.putText(vis, f"{'R' if cls == 0 else 'H'}{tr.id}:{tr.n_cams if tr.miss == 0 else '-'}",
                            (p[0] + 14, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        cv2.putText(vis, f"t={t:5.1f}s  dets={len(dets)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.write(vis)
    out.release()

    with open(d / "tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "id", "cls", "x", "y", "vx", "vy", "speed", "heading_deg", "n_cams", "status"])
        w.writerows(rows)
    robots = defaultdict(lambda: [0, 0])
    for r in rows:
        if r[2] == "robot":
            robots[r[1]][0] += 1
            robots[r[1]][1] += r[10] == "seen"
    n_steps = k + 1
    print(f"robot tracks confirmados: {len(robots)}")
    for tid, (n, seen) in sorted(robots.items(), key=lambda kv: -kv[1][0]):
        print(f"  R{tid}: vivo {n / n_steps:.0%} da luta, medido em {seen / max(1, n):.0%} desses passos")
    print(f"→ {d}/tracks.csv, tracks_preview.mp4")


if __name__ == "__main__":
    run(sys.argv[1])
