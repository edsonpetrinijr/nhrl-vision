"""Completa pseudo-labels usando a geometria multi-câmera.

YOLO-World erra robô pequeno/longe nas laterais → imagem fica sem label → o treino aprende que robô
longe é fundo. Aqui: por instante, projeta todos os labels no chão, agrupa; grupo confiável
(visto pela overhead ou por ≥2 câmeras) é reprojetado nas câmeras que não o marcaram.
Tamanho do box novo = regressão linear por câmera/classe (w, h em função do y da base na imagem),
aprendida dos labels existentes. Depois NMS por imagem tira duplicados.

uso: uv run complete_labels.py dataset data/   (reescreve dataset/labels; backup em dataset/labels_raw)
"""
import re, shutil, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from nhrl import REF, ground_point, load, to_floor
import cv2

CLUSTER_FT = 2.0
MIN_FIT = 8  # labels mínimos pra ajustar tamanho numa câmera
Y_MARGIN = 40  # px além da faixa de y vista nos labels; fora disso a regressão extrapola → box ruim
NMS_IOU = 0.5
W, H = 1280, 720
NAME = re.compile(r"^(?P<fight>.+?)_(?P<cam>Cage-.+?)_(?P<t>[\d.]+)$")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def run(ds, data_root):
    ds, data_root = Path(ds), Path(data_root)
    if not (ds / "labels_raw").exists():
        shutil.copytree(ds / "labels", ds / "labels_raw")
    groups = defaultdict(dict)  # (fight, t) → {cam: (label_path, [(cls, xyxy)])}
    for lp in (ds / "labels_raw").rglob("*.txt"):
        m = NAME.match(lp.stem)
        boxes = []
        for ln in lp.read_text().split("\n"):
            if ln.strip():
                c, x, y, w, h = map(float, ln.split())
                boxes.append((int(c), [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
        groups[(m["fight"], m["t"])][m["cam"]] = (lp, boxes)

    calib = {f: load(data_root / f)[0] for f in {k[0] for k in groups}}

    # regressão de tamanho: por (cam, cls), w e h ~ a*y_base + b
    samples = defaultdict(list)
    for per_cam in groups.values():
        for cam, (_, boxes) in per_cam.items():
            for c, b in boxes:
                samples[(cam, c)].append((b[3], b[2] - b[0], b[3] - b[1]))
    size = {k: (np.polyfit([s[0] for s in v], [s[1] for s in v], 1), np.polyfit([s[0] for s in v], [s[2] for s in v], 1),
                min(s[0] for s in v) - Y_MARGIN, max(s[0] for s in v) + Y_MARGIN)
            for k, v in samples.items() if len(v) >= MIN_FIT}

    added = removed = 0
    for (fight, t), per_cam in groups.items():
        cams = calib[fight]["cams"]
        pts = [(cam, c, to_floor([ground_point(b, cam)], cams[cam]["H"])[0])
               for cam, (_, boxes) in per_cam.items() for c, b in boxes]
        clusters = []
        for cam, c, xy in pts:
            for cl in clusters:
                if cl["cls"] == c and np.linalg.norm(cl["xy"] - xy) < CLUSTER_FT:
                    cl["cams"].add(cam)
                    cl["pts"].append(xy)
                    cl["xy"] = np.mean(cl["pts"], axis=0)
                    break
            else:
                clusters.append({"cls": c, "cams": {cam}, "pts": [xy], "xy": xy})
        # só robot: hazard é alta (centro na overhead = teto, não chão) → reprojeção desloca; e já é bem detectada
        trusted = [cl for cl in clusters if cl["cls"] == 0 and (REF in cl["cams"] or len(cl["cams"]) >= 2)]

        for cam, (lp, boxes) in per_cam.items():
            boxes = list(boxes)
            Hinv = np.linalg.inv(np.array(cams[cam]["H"]))
            for cl in trusted:
                if cam in cl["cams"] or (cam, cl["cls"]) not in size:
                    continue
                u, v = cv2.perspectiveTransform(np.float32([[cl["xy"]]]), Hinv)[0, 0]
                if not (0 <= u < W and 0 <= v < H):
                    continue
                v = float(v)
                pw, ph, ylo, yhi = size[(cam, cl["cls"])]
                if not ylo <= v <= yhi:
                    continue
                bw, bh = np.polyval(pw, v), np.polyval(ph, v)
                if bw < 6 or bh < 6:
                    continue
                if cam == REF:  # overhead usa centro como ponto de chão
                    b = [u - bw / 2, v - bh / 2, u + bw / 2, v + bh / 2]
                else:  # laterais: ponto de chão a 10% acima da base (ver nhrl.ground_point)
                    y2 = v + 0.1 * bh
                    b = [u - bw / 2, y2 - bh, u + bw / 2, y2]
                boxes.append((cl["cls"], [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]))
                added += 1
            keep = []  # NMS por classe (ordem: originais primeiro → preferidos)
            for c, b in boxes:
                if any(k[0] == c and iou(k[1], b) > NMS_IOU for k in keep):
                    removed += 1
                    continue
                keep.append((c, b))
            out = ds / "labels" / lp.parent.name / lp.name
            out.write_text("\n".join(f"{c} {(b[0] + b[2]) / 2 / W:.5f} {(b[1] + b[3]) / 2 / H:.5f} "
                                     f"{(b[2] - b[0]) / W:.5f} {(b[3] - b[1]) / H:.5f}" for c, b in keep))
    print(f"{len(groups)} instantes | +{added} boxes reprojetados | -{removed} duplicados (NMS) | tamanhos ajustados: {len(size)} cam×classe")


if __name__ == "__main__":
    run(*sys.argv[1:3])
