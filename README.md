# nhrl-vision

NHRL combat robot fights (BrettZone footage) → robot trajectories on the arena floor, fusing the 6 fixed cameras of the cage.

```
fetch → calib → sync → autolabel → train → detect → track
```

| script | does | output |
|---|---|---|
| `fetch.py GAME TOUR` | downloads matchJSON + the 6 fixed cameras (720p, full length) | `data/<tour>_<game>/video/` |
| `calib.py DIR` | image→floor homography (ft): manual points (`calib_points.json`) + ECC refinement | `calib.json`, `calib/check_*.jpg` |
| `sync.py DIR` | per-camera time offset vs the overhead camera (motion correlation per floor cell) | `sync.json` |
| `autolabel.py DIR...` | YOLO-World zero-shot + cleanup by cross-camera consensus → YOLO dataset | `dataset/` |
| `detect.py DIR [weights]` | detector on all 6 cameras, projected to the floor, on the overhead clock | `detections.csv` |
| `track.py DIR` | multi-camera fusion + Kalman/Hungarian for N targets + color re-ID | `tracks.csv`, `tracks_preview.mp4` |

```bash
uv run fetch.py W-0 nhrl_may26pro_30lb
uv run calib.py data/nhrl_may26pro_30lb_W-0
uv run sync.py data/nhrl_may26pro_30lb_W-0
uv run autolabel.py data/nhrl_may26pro_30lb_W-0 data/nhrl_may26pro_30lb_W-2
uv run yolo detect train data=dataset/data.yaml model=yolov8s.pt imgsz=960 epochs=60 device=mps
uv run detect.py data/nhrl_may26pro_30lb_W-1 runs/detect/train/weights/best.pt
uv run track.py data/nhrl_may26pro_30lb_W-1
```

Coordinates: 16×16 ft floor (30 lb cage). (0,0) = pink corner, (16,16) = teal corner, (0,16) = hazard box corner.
Classes: `robot`, `hazard` (the box moves during the fight).

Known limits:
- calibration is per event (cameras can move between tournaments), so `calib_points.json` needs new points
- the homography ignores lens distortion: ~0.5–1 ft error at the edges of the side cameras
- labels are pseudo-labels (no human correction)
- tracks have numeric IDs; mapping them to robot names (matchJSON) is still manual
- footage belongs to NHRL: personal/research use, videos and datasets are not redistributed here
