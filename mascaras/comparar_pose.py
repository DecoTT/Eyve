"""
Compara poses (0, 2 y 6 terminos curvos) en rollos de diagnostico: falsas en tela
buena y deteccion de fallas, aprendiendo en otro rollo.  python comparar_pose.py
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI.parent), str(AQUI)]
import cv2
import numpy as np
import medir_tela_real as M
from eyve.modules import mascara as MM

POSES = {"0": (), "2": ((0, 0, 2), (1, 2, 0)), "6": ((0, 2, 0), (0, 1, 1), (0, 0, 2), (1, 2, 0), (1, 1, 1), (1, 0, 2))}
PASO = 1 / 10.0
FALLAS = ("doble_impresion", "franja_sin_tinta", "aceite", "salpicadura")


def uno(t):
    pose, mo, te, pal, ro, semilla = t
    cv2.setNumThreads(1)
    MM._CURVOS = POSES[pose]
    p = M.tela(mo, te, pal, 1, 5, 1.0)
    b = []
    for _ in range(24):
        b.append(p.frame())
        p.advance(0.33)
    m = MM.MascaraColor()
    m.aprender(b)
    c = []
    for _ in range(80):
        p.advance(M.DT * 2)
        c.append(p.frame())
    if m.estado != MM.POR_APROBAR:
        return dict(pose=pose, mat=f"{mo}/{te}/{pal}", rollo=ro, error=m.estado)
    m.calibrar(c)
    m.aprobar("x")
    q = M.tela(mo, te, pal, ro, semilla, 1.0)
    n = int(q.fabric_len / q.speed / PASO)
    tk, fa, sin = M.tracker(), 0, 0
    for _ in range(n):
        q.advance(PASO)
        f = q.frame()
        m.analizar(f)
        sin += not m.enganchada
        fa += any(x.confirmed for x in tk.update(m.as_detections(), f))
    det = {}
    for k, tipo in enumerate(FALLAS):
        det[tipo] = 0
        for j in range(2):
            q = M.tela(mo, te, pal, ro, semilla + 10 * k + j, 1.0)
            fx = int(q.offset + q.width + 380)
            q.falla(tipo, fx, 150 + 240 * j, **M.ARGS.get(tipo, {}))
            tk = M.tracker()
            ok = 0
            for _ in range(150):
                q.advance(M.DT)
                f = q.frame()
                m.analizar(f)
                gt = [g[1:] for g in q.visible_labels(min_side=6, min_visible=0.0)]
                ok += bool(gt) and any(x.confirmed and any(M.toca(x.bbox, g) for g in gt)
                                       for x in tk.update(m.as_detections(), f))
            det[tipo] += ok > 0
    return dict(pose=pose, mat=f"{mo}/{te}/{pal}", rollo=ro, n=n, fa=fa, sin=sin, det=det,
                umbral=[round(x.umbral, 2) for x in m.partes])


if __name__ == "__main__":
    mats = [("diamantes", "sarga", "azul"), ("rayas", "sarga", "azul"), ("puntos", "sarga", "negro"),
            ("diamantes", "canasta", "negro"), ("flores", "canasta", "azul")]
    VAR = sys.argv[1].split(",") if len(sys.argv) > 1 else list(POSES)
    ts = [(po, *mat, ro, 40 + ro) for po in VAR for mat in mats for ro in (0, 3, 7, 4)]
    tot = {}
    with Pool(8) as pool:
        for r in pool.imap(uno, ts):
            if "error" in r:
                print(r, flush=True)
                continue
            print(f"pose {r['pose']} {r['mat']:24} rollo {r['rollo']} FA {r['fa']:3}/{r['n']} sin {r['sin']} {r['det']} {r['umbral']}", flush=True)
            x = tot.setdefault(r["pose"], dict(n=0, fa=0, sin=0, det={}))
            x["n"] += r["n"]; x["fa"] += r["fa"]; x["sin"] += r["sin"]
            for k, v in r["det"].items():
                x["det"][k] = x["det"].get(k, 0) + v
    print(json.dumps(tot, indent=1))
