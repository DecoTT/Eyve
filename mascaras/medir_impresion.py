"""
MascaraImpresion: falsas en la vuelta completa y deteccion de fallas (valores por
defecto) para varias holguras, aprendiendo en UN rollo y probando en otros.
python medir_impresion.py <aprende> <rollos> <holguras> <tinta_min> [materiales: 5|12]
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI.parent), str(AQUI)]
import cv2
import medir_tela_real as M
from eyve.demo.tela_real import PALETAS
from eyve.modules.mascara_impresion import MascaraImpresion

PASO = 1 / 10.0
POS = int(os.environ.get('POS', '2'))      # colocaciones por falla
FALLAS = ("doble_impresion", "franja_sin_tinta", "aceite", "salpicadura", "raya_racla", "hilo_jalado", "agujero", "hilacha", "arruga")


def uno(t):
    mo, te, pal, apr, ro, hs, tm = t
    cv2.setNumThreads(1)
    p = M.tela(mo, te, pal, apr, 5, 1.0)
    b = []
    for _ in range(24):
        b.append(p.frame())
        p.advance(0.33)
    m = MascaraImpresion(tinta_min=tm)
    m.aprender(b)
    out = dict(mat=f"{mo}/{te}/{pal}", rollo=ro, zona=round(m.zona_tinta, 2) if m._dist is not None else None)
    if m._dist is None:
        return dict(out, error="no aprendio")
    m.aprobar("x")
    out["h"] = {}
    q = M.tela(mo, te, pal, ro, 800 + ro, 1.0)
    n = int(q.fabric_len / q.speed / PASO)
    tk = {h: M.tracker() for h in hs}
    fa = dict.fromkeys(hs, 0)
    sin = 0
    for _ in range(n):
        q.advance(PASO)
        f = q.frame()
        mp = m.mapa(f)
        sin += mp is None
        for h in hs:
            m.holgura = h
            m.mapa = lambda _f, mp=mp: mp
            m.analizar(f)
            fa[h] += any(x.confirmed for x in tk[h].update(m.as_detections(), f))
            del m.mapa
    det = {h: dict.fromkeys(FALLAS, 0) for h in hs}
    for i, tipo in enumerate(FALLAS):
        for j in range(POS):
            q = M.tela(mo, te, pal, ro, 800 + ro + 10 * i + j, 1.0)
            fx = int(q.offset + q.width + 380)
            q.falla(tipo, fx, 150 + 240 * j, **M.ARGS.get(tipo, {}))
            tk = {h: M.tracker() for h in hs}
            ok = dict.fromkeys(hs, 0)
            for _ in range(130):
                q.advance(M.DT)
                f = q.frame()
                mp = m.mapa(f)
                gt = [g[1:] for g in q.visible_labels(min_side=6, min_visible=0.0)]
                for h in hs:
                    m.holgura = h
                    m.mapa = lambda _f, mp=mp: mp
                    m.analizar(f)
                    ok[h] += bool(gt) and any(x.confirmed and any(M.toca(x.bbox, g) for g in gt)
                                              for x in tk[h].update(m.as_detections(), f))
                    del m.mapa
            for h in hs:
                det[h][tipo] += ok[h] > 0
    for h in hs:
        out["h"][h] = dict(fa=fa[h], det=det[h])
    return dict(out, n=n, sin=sin)


if __name__ == "__main__":
    apr, rs = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")]
    hs, tm = [float(x) for x in sys.argv[3].split(",")], float(sys.argv[4])
    pal = list(PALETAS)
    if len(sys.argv) > 5 and sys.argv[5] == "12":
        mats = [(mo, te, pal[(i + j) % 3]) for i, mo in enumerate(("diamantes", "flores", "puntos", "rayas")) for j, te in enumerate(("sarga", "tafetan", "canasta"))]
    else:
        mats = [("diamantes", "sarga", "azul"), ("rayas", "sarga", "azul"), ("puntos", "sarga", "negro"), ("diamantes", "canasta", "negro"), ("flores", "canasta", "azul")]
    T = {h: dict(n=0, fa=0, casos=0, cfa=0, **dict.fromkeys(FALLAS, 0)) for h in hs}
    res, sin = [], 0
    with Pool(int(os.environ.get('W', '10'))) as po:
        for r in po.imap_unordered(uno, [(*m, apr, ro, hs, tm) for m in mats for ro in rs]):
            res.append(r)
            if "error" in r:
                print(r, flush=True)
                continue
            sin += r["sin"]
            for h in hs:
                x, v = T[h], r["h"][h]
                x["n"] += r["n"]; x["fa"] += v["fa"]; x["casos"] += 1; x["cfa"] += v["fa"] > 0
                for k in FALLAS:
                    x[k] += v["det"][k]
    for h in hs:
        x = T[h]
        print(f"holgura {h:4} falsas {100 * x['fa'] / max(1, x['n']):5.2f} % en {x['cfa']} de {x['casos']} casos | " + " ".join(f"{k} {x[k]}/{POS * x['casos']}" for k in FALLAS), flush=True)
    print("sin enganche", sin)
    for r in res:
        if any(r.get("h", {}).get(h, {}).get("fa", 0) for h in hs):
            print("  con falsas:", r["mat"], "rollo", r["rollo"], {h: r["h"][h]["fa"] for h in hs})
    (AQUI / "resultados" / "tela_real" / f"impresion_{apr}_{'-'.join(map(str, rs))}_{tm}.json").write_text(json.dumps(res), encoding="utf-8")
