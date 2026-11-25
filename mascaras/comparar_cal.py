"""
Como calibrar para que la mascara aguante otro rollo.  Aprende en el rollo 1 y
prueba en rollos que no uso; mide falsas (vuelta completa) y deteccion de fallas.
  uno     aprende y calibra en el rollo 1 (lo de hoy)
  multi   aprende y calibra con los rollos 1, 5 y 6
  porrollo aprende en el 1 y recalibra con los primeros 10 s de cada rollo
  ambos   multi y ademas recalibra por rollo
python comparar_cal.py <variantes> <rollos> [materiales]
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI.parent), str(AQUI)]
import cv2
import medir_tela_real as M
from eyve.modules import mascara as MM

PASO = 1 / 10.0
FALLAS = ("doble_impresion", "franja_sin_tinta", "aceite", "salpicadura")
MATS = [("diamantes", "sarga", "azul"), ("rayas", "sarga", "azul"), ("puntos", "sarga", "negro"),
        ("diamantes", "canasta", "negro"), ("flores", "canasta", "azul")]


def cuadros(mo, te, pal, ro, seed, n, paso):
    p = M.tela(mo, te, pal, ro, seed, 1.0)
    out = []
    for _ in range(n):
        out.append(p.frame())
        p.advance(paso)
    return out


def uno(t):
    var, mo, te, pal, ro, aprende, semilla = t
    cv2.setNumThreads(1)
    rollos = aprende if var in ("multi", "ambos") else aprende[:1]
    b = []
    for r in rollos:
        b += cuadros(mo, te, pal, r, 5, 24 // len(rollos), 0.33 * len(rollos))
    m = MM.MascaraColor()
    m.aprender(b)
    if m.estado != MM.POR_APROBAR:
        return dict(var=var, rollo=ro, mat=f"{mo}/{te}/{pal}", error=m.estado)
    c = []
    if var in ("uno", "multi", "ambos"):
        for r in rollos:
            c += cuadros(mo, te, pal, r, 5, 80 // len(rollos), 35.0 * len(rollos) / 80)
    if var in ("porrollo", "ambos"):
        c += cuadros(mo, te, pal, ro, semilla, 80, M.DT * 2)
    m.calibrar(c)
    m.aprobar("x")
    q = M.tela(mo, te, pal, ro, semilla, 1.0)
    for _ in range(0):
        pass
    n = int(q.fabric_len / q.speed / PASO)
    tk, fa, sin = M.tracker(), 0, 0
    for _ in range(n):
        q.advance(PASO)
        f = q.frame()
        m.analizar(f)
        sin += not m.enganchada
        fa += any(x.confirmed for x in tk.update(m.as_detections(), f))
    det, lejos = {}, 0
    for k, tipo in enumerate(FALLAS):
        det[tipo] = 0
        for j in range(2):
            q = M.tela(mo, te, pal, ro, semilla + 10 * k + j, 1.0)
            fx = int(q.offset + q.width + 380)
            q.falla(tipo, fx, 150 + 240 * j, **M.ARGS.get(tipo, {}))
            tk, ok = M.tracker(), 0
            for _ in range(150):
                q.advance(M.DT)
                f = q.frame()
                m.analizar(f)
                gt = [g[1:] for g in q.visible_labels(min_side=6, min_visible=0.0)]
                cf = [x for x in tk.update(m.as_detections(), f) if x.confirmed]
                ok += bool(gt) and any(M.toca(x.bbox, g) for x in cf for g in gt)
            det[tipo] += ok > 0
    return dict(var=var, rollo=ro, mat=f"{mo}/{te}/{pal}", n=n, fa=fa, sin=sin, det=det, umbral=[round(x.umbral, 2) for x in m.partes])


if __name__ == "__main__":
    var = sys.argv[1].split(",")
    rs = [int(x) for x in sys.argv[2].split(",")]
    apr = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,5,6").split(",")]
    ts = [(v, *m, r, apr, 500 + r) for v in var for m in MATS for r in rs]
    tot = {}
    with Pool(8) as po:
        for r in po.imap(uno, ts):
            if "error" in r:
                print(r, flush=True)
                continue
            print(f"{r['var']:9} {r['mat']:24} rollo {r['rollo']:3} FA {r['fa']:3}/{r['n']} sin {r['sin']} {r['det']} {r['umbral']}", flush=True)
            x = tot.setdefault(r["var"], dict(n=0, fa=0, casos=0, con_fa=0, sin=0, **{k: 0 for k in FALLAS}))
            x["n"] += r["n"]; x["fa"] += r["fa"]; x["casos"] += 1; x["con_fa"] += r["fa"] > 0; x["sin"] += r["sin"]
            for k, v in r["det"].items():
                x[k] += v
    for v, x in tot.items():
        print(v, f"FA {100 * x['fa'] / x['n']:.1f} % ({x['con_fa']} de {x['casos']} casos)", {k: f"{x[k]} de {2 * x['casos']}" for k in FALLAS}, "sin enganche", x["sin"])
    (AQUI / "resultados" / "tela_real" / f"cal_{'-'.join(var)}_{'-'.join(map(str, rs))}.json").write_text(json.dumps(tot), encoding="utf-8")
