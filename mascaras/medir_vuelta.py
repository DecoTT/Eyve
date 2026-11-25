"""Tela limpia, VUELTA COMPLETA del rollo: en que punto del rollo marcan Patron y la mascara sin falla alguna.
python medir_vuelta.py            12 materiales, rollos 0, 3, 4, 5, 6 y 7 (la mascara aprende en el 1)
python medir_vuelta.py vivo       el material de la toma, con el rollo por defecto de la Demo
"""
import json, random, sys
from multiprocessing import Pool
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R / "mascaras")]
import cv2
import medir_tela_real as M
from eyve.demo.tela_real import TelaRealista, PALETAS
from eyve.modules.mascara import MascaraColor

PASO = 1 / 15.0


def uno(t):
    motivo, tejido, paleta, r_apr, r_pru, semilla = t
    cv2.setNumThreads(1)
    p = M.tela(motivo, tejido, paleta, r_apr, 5, 1.0)
    buenos = []
    for _ in range(24):
        buenos.append(p.frame()); p.advance(0.33)
    masc = MascaraColor(); masc.sensibilidad = 50
    masc.aprender(buenos)
    cal = []
    for _ in range(80):
        p.advance(M.DT * 2); cal.append(p.frame())
    masc.calibrar(cal); masc.aprobar("vuelta")
    p = M.tela(motivo, tejido, paleta, r_pru, semilla, 1.0)
    m = M.patron(p)
    ta, tm = M.tracker(), M.tracker()
    L = p.fabric_len
    n = int(L / abs(p.speed) / PASO) + 15
    tot = dict(patron=[], mascara=[], sin=0)
    off0 = p.offset
    for i in range(n):
        p.advance(PASO); f = p.frame()
        m.analyze(f); masc.analizar(f)
        tot["sin"] += not masc.enganchada
        for k, tk, d in (("patron", ta, m), ("mascara", tm, masc)):
            for x in tk.update(d.as_detections(), f):
                if x.confirmed:
                    fx, _ = p.screen_to_fabric((x.bbox[0] + x.bbox[2]) / 2, (x.bbox[1] + x.bbox[3]) / 2)
                    tot[k].append((i, round(float(fx) % L)))
    out = dict(rollo=r_pru, mat=f"{motivo}/{tejido}/{paleta}", L=round(L), v=round(p.speed), cuadros=n, sin=tot["sin"])
    for k in ("patron", "mascara"):
        out[k] = len({i for i, _ in tot[k]})
        out[k + "_x"] = sorted({round(x / 100) * 100 for _, x in tot[k]})
    return out


if __name__ == "__main__":
    if "vivo" in sys.argv:
        q = TelaRealista(motif="diamantes", weave="sarga")
        print("defaults", q.paleta, q.rollo, q.speed, q.fabric_len, q.width)
        ts = [("diamantes", "sarga", q.paleta, q.rollo, q.rollo, s) for s in (1, 2, 3)]
    else:
        pal = list(PALETAS); rng = random.Random(7)
        ts = []
        for i, mo in enumerate(("diamantes", "flores", "puntos", "rayas")):
            for j, te in enumerate(("sarga", "tafetan", "canasta")):
                for ro in (0, 3, 4, 5, 6, 7):
                    ts.append((mo, te, pal[(i + j) % len(pal)], 1, ro, rng.randrange(1 << 30)))
    with Pool(8) as po:
        res = []
        for r in po.imap(uno, ts):
            print(json.dumps(r), flush=True); res.append(r)
    json.dump(res, open(str(Path(__file__).resolve().parent / "resultados" / "tela_real" / "vuelta_6_rollos.json"), "w"))
    print("TOTAL cuadros", sum(r["cuadros"] for r in res), "patron", sum(r["patron"] for r in res), "mascara", sum(r["mascara"] for r in res))
