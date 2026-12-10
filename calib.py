"""Homografia imagem → chão (ft) pra cada câmera fixa.

1. Chute inicial: correspondências manuais em calib_points.json (cantos + vértices dos triângulos).
2. Refino: ECC alinha a câmera retificada contra a vista de cima da overhead (referência).
   SIFT puro falhou (<25 matches) — mudança de ângulo grande demais; ECC funciona porque já parte perto.
Fundo mediano em vez de frame único → robôs somem das imagens de calibração.

uso: uv run calib.py data/nhrl_may26pro_30lb_W-0
saída: calib.json + calib/check_<cam>.jpg (grade de 1 ft projetada de volta em cada câmera)
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

FLOOR_FT = {3: 8.0, 12: 16.0, 30: 16.0}  # 3/30 lb: wiki NHRL Cage Design. 12 lb NÃO verificado
REF = "Cage-1-Overhead-High"
PX_PER_FT = 40
ECC_MIN_CC = 0.6  # abaixo disso ECC caiu em mínimo errado → fica o manual. Manual (±10px a olho) é o sinal mais ruidoso
POINTS = Path(__file__).with_name("calib_points.json")
# ponytail: homografia ignora distorção de lente (câmeras laterais são grande-angulares) →
# erro cresce nas bordas. Upgrade: calibrar intrínseca (cv2.calibrateCamera) se o erro de fusão incomodar.


def median_frame(path, n=40):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fs = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            fs.append(f)
    return np.median(fs, axis=0).astype(np.uint8)


def edges(img):
    # ECC em gradiente, não em cor: cada câmera tem balanço de branco diferente
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def refine(bg, H0, top, S):
    """ECC: ajusta H0 (img→ft) pra cam retificada casar com a overhead retificada. Devolve (H, cc0, cc1)."""
    ft2px = np.diag([PX_PER_FT, PX_PER_FT, 1.0])
    Hc = ft2px @ H0
    warped = cv2.warpPerspective(bg, Hc, (S, S))
    valid = cv2.warpPerspective(np.full(bg.shape[:2], 255, np.uint8), Hc, (S, S))
    valid = cv2.erode(valid, np.ones((15, 15), np.uint8))
    t, w = edges(top), edges(warped)
    cc0 = cv2.computeECC(t, w, valid)
    M = np.eye(3, dtype=np.float32)
    try:
        cc1, M = cv2.findTransformECC(t, w, M, cv2.MOTION_HOMOGRAPHY,
                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), valid, 5)
    except cv2.error:
        return H0, cc0, None
    if cc1 < ECC_MIN_CC:  # alinhamento fraco = ECC achou mínimo errado; manual é mais confiável
        return H0, cc0, None
    return np.linalg.inv(ft2px) @ np.linalg.inv(M) @ Hc, cc0, cc1


def draw_grid(img, H_img2ft, floor_ft):
    """Projeta linhas de 1 ft do chão de volta na imagem. Bordas e centro em vermelho."""
    Hinv = np.linalg.inv(H_img2ft)
    out = img.copy()
    for v in np.arange(0, floor_ft + 0.01, 1.0):
        red = v in (0, floor_ft / 2, floor_ft)
        for a, b in [((v, 0), (v, floor_ft)), ((0, v), (floor_ft, v))]:
            seg = np.float32([np.linspace(a[0], b[0], 40), np.linspace(a[1], b[1], 40)]).T[None]
            p = cv2.perspectiveTransform(seg, Hinv)[0]
            if np.abs(p).max() > 5000:  # atrás da câmera
                continue
            cv2.polylines(out, [p.astype(np.int32)], False, (0, 0, 255) if red else (0, 255, 255), 2 if red else 1)
    return out


def run(d):
    d = Path(d)
    meta = json.loads((d / "match.json").read_text())
    floor = FLOOR_FT[int(meta["tournament"]["WeightClass"])]
    S = int(floor * PX_PER_FT)
    pts = json.loads(POINTS.read_text())
    (d / "calib").mkdir(exist_ok=True)

    out = {"floor_ft": floor, "cams": {}}
    top = None
    for cam in [REF] + sorted(c.stem for c in (d / "video").glob("*.mp4") if c.stem != REF):
        if cam not in pts:
            print(f"  {cam}: sem pontos em calib_points.json, pulando")
            continue
        img, flo = np.float32([p[0] for p in pts[cam]]), np.float32([p[1] for p in pts[cam]])
        H0 = cv2.findHomography(img, flo)[0]
        bg = median_frame(d / "video" / f"{cam}.mp4")
        cv2.imwrite(str(d / "calib" / f"bg_{cam}.jpg"), bg)
        if cam == REF:
            H, info = H0, "referência"
            top = cv2.warpPerspective(bg, np.diag([PX_PER_FT, PX_PER_FT, 1.0]) @ H, (S, S))
            cv2.imwrite(str(d / "calib" / "topdown.jpg"), top)
        else:
            H, cc0, cc1 = refine(bg, H0, top, S)
            info = f"ECC {cc0:.3f} → {cc1:.3f}" if cc1 else f"ECC falhou (cc0 {cc0:.3f}), mantém manual"
        reproj = np.linalg.norm(cv2.perspectiveTransform(img[None], H)[0] - flo, axis=1)
        out["cams"][cam] = {"H": H.tolist(), "reproj_ft_mean": round(float(reproj.mean()), 3)}
        cv2.imwrite(str(d / "calib" / f"check_{cam}.jpg"), draw_grid(bg, H, floor))
        print(f"  {cam}: {info} | erro nos pontos manuais {reproj.mean():.2f} ft")
    (d / "calib.json").write_text(json.dumps(out, indent=1))
    print(f"{len(out['cams'])} câmeras, chão {floor} ft → {d}/calib.json")


if __name__ == "__main__":
    run(sys.argv[1])
