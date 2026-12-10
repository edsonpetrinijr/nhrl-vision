"""Baixa uma luta da BrettZone (NHRL): metadata + vídeo de todas as câmeras fixas do cage.

Vídeos baixados inteiros (sem corte): cortar com -c copy pula pro keyframe anterior de cada
arquivo e desalinha as câmeras. Alinhamento fica com sync.py.

uso: uv run fetch.py W-0 nhrl_may26pro_30lb
"""
import json, subprocess, sys, urllib.request
from pathlib import Path

API = "https://brettzone.nhrl.io/brettZone/backend/matchJSON.php?gameID={}&tournamentID={}"


def fixed_cams(recordings):
    # Cage-N-* = câmeras presas no cage. MobileCam/SkyCam/PTZ se mexem → inúteis pra homografia.
    return [r for r in recordings if r["camera"].startswith("Cage-") and r.get("proxy720")]


def fetch(game, tour, out=Path("data")):
    d = json.load(urllib.request.urlopen(API.format(game, tour)))
    dst = out / f"{tour}_{game}"
    (dst / "video").mkdir(parents=True, exist_ok=True)
    (dst / "match.json").write_text(json.dumps(d, indent=2))
    for r in fixed_cams(d["recordings"]):
        f = dst / "video" / f"{r['camera']}.mp4"
        if not f.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", r["proxy720"], "-c", "copy", str(f)], check=True)
        print("  ", f.name)
    print(f"{d['player1']['name']} vs {d['player2']['name']} → {dst}")
    return dst


if __name__ == "__main__":
    fetch(*sys.argv[1:3])
