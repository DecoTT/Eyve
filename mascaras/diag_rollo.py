"""
Que cambia de un rollo a otro y hace que la mascara marque tela buena.

Aprende y calibra en el rollo A y recorre la vuelta completa de una tela que es
el rollo A con UN solo componente tomado del rollo B: registro (la segunda
tinta), densidad, geometria (arco, sesgo, estiramiento), fibra, hilo.
Anota cuantos cuadros marcan y que pregunta pasa el umbral.
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI.parent), str(AQUI)]
import cv2
import numpy as np

import medir_tela_real as M
from eyve.demo.tela_real import TelaRealista
from eyve.modules import mascara as MM

COMP = ("registro", "densidad", "geometria", "fibra", "hilo")
PASO = 1 / 8.0


class Mezcla:
    """Dos generadores en paralelo: cada componente sale del rollo que le toca."""

    def __init__(self, a, b, de_b):
        self.g = [np.random.default_rng(1009 + 7919 * r) for r in (a, b)]
        self.de_b, self.nu, self.nr = set(de_b), 0, 0

    def _tira(self, nombre, comp, *a, **k):
        va, vb = (getattr(g, nombre)(*a, **k) for g in self.g)
        return vb if comp in self.de_b else va

    def uniform(self, *a, **k):
        self.nu += 1
        return self._tira("uniform", "registro" if self.nu <= 3 else "geometria", *a, **k)

    def random(self, *a, **k):
        self.nr += 1
        return self._tira("random", "densidad" if self.nr <= 2 else "geometria", *a, **k)

    def normal(self, *a, **k):
        return self._tira("normal", "fibra", *a, **k)


class TelaMezcla(TelaRealista):
    def __init__(self, a, b, de_b, **kw):
        self._mz = (a, b, set(de_b))
        super().__init__(rollo=a, **kw)

    def _render_fabric(self):
        self._rr = Mezcla(*self._mz)
        return super()._render_fabric()

    def _render_weave(self):
        a, b, de_b = self._mz
        self.rollo = b if "hilo" in de_b else a
        try:
            return super()._render_weave()
        finally:
            self.rollo = a


def preguntas(m, frame):
    """Maximo de cada pregunta en veces el umbral."""
    g = MM._gris(frame, m.proy)
    zt, zc, ze, ncc, _ = m._mapa(g)
    if zt is None:
        return None
    out = {}
    for f in MM._ESCALAS:
        a, b, c = (zt, zc, ze) if f == 1 else m._zs(f)
        pt, pc, pe = m._piso if f == 1 else m._pisos[f]
        out[f"tinta{f}"] = float(np.abs(a).max()) / pt / m.umbral
        out[f"tela{f}"] = float(np.abs(b).max()) / pc / m.umbral
        out[f"energia{f}"] = float(c.max()) / (MM._EXTRA_ENERGIA * pe) / m.umbral
    return out


def uno(t):
    mo, te, pal, a, b, de_b = t
    cv2.setNumThreads(1)
    p = M.tela(mo, te, pal, a, 5, 1.0)
    buenos = []
    for _ in range(24):
        buenos.append(p.frame())
        p.advance(0.33)
    masc = MM.MascaraColor()
    masc.aprender(buenos)
    cal = []
    for _ in range(80):
        p.advance(M.DT * 2)
        cal.append(p.frame())
    masc.calibrar(cal)
    masc.aprobar("diag")
    q = TelaMezcla(a, b, de_b, motif=mo, weave=te, paleta=pal, seed=77)
    marca, quien, pico = 0, Counter(), 0.0
    n = int(q.fabric_len / q.speed / PASO)
    for _ in range(n):
        q.advance(PASO)
        f = q.frame()
        hay = bool(masc.analizar(f))
        marca += hay
        for nom, m in (("gris", masc.gris), ("color", masc.color)):
            if m is None:
                continue
            pr = preguntas(m, f)
            if pr:
                k = max(pr, key=pr.get)
                pico = max(pico, pr[k])
                if pr[k] > 1:
                    quien[f"{nom}.{k}"] += 1
    return dict(mat=f"{mo}/{te}/{pal}", b=b, de_b="+".join(de_b) or "nada", n=n, marca=marca, pico=round(pico, 2),
                quien=quien.most_common(3), umbral=[round(m.umbral, 2) for m in masc.partes])


if __name__ == "__main__":
    ts = []
    for mat in (("diamantes", "sarga", "azul"), ("rayas", "sarga", "azul"), ("puntos", "sarga", "negro")):
        for b in (0, 3, 7, 4, 5):
            for de_b in ((),) * (b == 0) + tuple((c,) for c in COMP) + (COMP,):
                ts.append((*mat, 1, b, de_b))
    with Pool(8) as po:
        res = []
        for r in po.imap(uno, ts):
            print(f"{r['mat']:22} rollo {r['b']} {r['de_b'][:34]:34} marca {r['marca']:3}/{r['n']} pico {r['pico']:5} {r['quien']} umbral {r['umbral']}", flush=True)
            res.append(r)
    (AQUI / "resultados" / "tela_real" / "diag_rollo.json").write_text(json.dumps(res), encoding="utf-8")
