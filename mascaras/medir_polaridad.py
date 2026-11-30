"""
Medición de Polaridad con máscara y del sello de la cinta, con IC sintéticos.

    python mascaras/medir_polaridad.py [corridas] [n]

Cada corrida aprende la cara con 14 piezas buenas de una línea (semilla) y
juzga piezas de OTRA línea (otra semilla): otro date code, otro punto, otra
luz.  Lo mismo para el sello con 12 cuadros buenos.  Escribe
mascaras/resultados/polaridad.json y una tabla en pantalla.

Lo que se mide, por caso:
  - bueno 0°           debe dar OK; lo demás es FALSA ALARMA
  - bueno 180°         debe dar "al revés"
  - bueno 90° / 270°   debe dar "girada 90°"
  - otro número de parte (mismo logo), otra marca, cara de abajo, pocket
    vacío: deben dar "no calza"
  - serigrafía de otro lote (la MISMA pieza, otra letra y tamaño): "no calza"
    pide aprobar una versión nueva; si sale OK no es un escape
  - lo que importa en planta: ¿cuántas piezas MALAS salen OK? (escapes)
  - línea base: el método "dot" de siempre (un solo cue, el punto) en las
    mismas piezas, con la referencia puesta a mano en el cuadrante bueno.
  - versiones: con la versión del otro lote aprobada, las dos pasan.
  - aprender con una pieza al revés colada entre las buenas.
  - sello: falsas alarmas en cuadros buenos; huecos con brillo y tramos
    tenues sin sellar en cada franja (la segunda configurada duplicando).

Todo es sintético (eyve/demo/cinta_ic.py): sirve para comparar y para no
mentir sobre lo que se sabe, NO sustituye a cinta real.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

import cv2
import numpy as np

from eyve.demo import cinta_ic as ci
from eyve.demo.cinta_ic import CintaIC, recorte
from eyve.inference.polarity import PolarityAnalyzer
from eyve.modules import mascara_cara as mc
from eyve.modules.sello_cinta import Franja, SelloCinta

ESPERADO = {
    ("bueno", 0): mc.OK, ("bueno", 180): mc.AL_REVES,
    ("bueno", 90): mc.GIRADA_90, ("bueno", 270): mc.GIRADA_90,
}
CASOS = [("bueno", 0, 3), ("bueno", 180, 1), ("bueno", 90, 0.5), ("bueno", 270, 0.5),
         ("otro_pn", 0, 1), ("otra_marca", 0, 1), ("abajo", 0, 1), ("vacio", 0, 1),
         ("otro_lote", 0, 1)]
JIT = 1.5           # error de la caja del detector, px (desv. estándar)


def piezas(c, caso, rot, n, rng):
    out = []
    for _ in range(n):
        e = c.escena(caso, rot)
        out.append(recorte(e.img, e.caja, jitter=JIT, rng=rng))
    return out


def corrida(k, n):
    rng = np.random.default_rng(100 + k)
    linea = CintaIC(1000 + k)
    m = mc.MascaraCara(nombre="v1")
    inf = m.aprender(piezas(linea, "bueno", 0, 14, rng))
    m.aprobar("medicion")
    sku = mc.CaraSKU()
    sku.versiones.append(m)
    prueba = CintaIC(5000 + k)
    res = {}
    t = []
    base = PolarityAnalyzer(method="dot")
    base.set_reference(1)          # el punto va arriba a la izquierda (Q1)
    base_res = {}
    guard = {}
    for caso, rot, f in CASOS:
        cnt = Counter()
        bcnt = Counter()
        crs = piezas(prueba, caso, rot, max(1, int(n * f)), rng)
        guard[(caso, rot)] = crs[:30]
        for cr in crs:
            t0 = time.perf_counter()
            r = sku.analizar(cr)
            t.append(time.perf_counter() - t0)
            cnt[r.veredicto] += 1
            b = base.analyze(cr)
            bcnt["ok" if b.is_correct else ("no_ok" if b.is_correct is False else "sin_decidir")] += 1
        res[f"{caso}_{rot}"] = dict(cnt)
        base_res[f"{caso}_{rot}"] = dict(bcnt)
    # versiones: aprobar la serigrafía del otro lote y volver a medir
    v2 = sku.nueva()
    v2.aprender(piezas(CintaIC(2000 + k), "otro_lote", 0, 14, rng))
    v2.aprobar("medicion")
    ver = {}
    for (caso, rot) in (("otro_lote", 0), ("bueno", 0), ("bueno", 180)):
        cnt = Counter()
        t2 = []
        for cr in guard[(caso, rot)]:
            t0 = time.perf_counter()
            cnt[sku.analizar(cr).veredicto] += 1
            t2.append(time.perf_counter() - t0)
        ver[f"{caso}_{rot}"] = dict(cnt)
        ver[f"ms_{caso}_{rot}"] = round(1000 * float(np.mean(t2)), 1)
    # aprender con una pieza al revés colada
    mezcla = piezas(linea, "bueno", 0, 13, rng) + piezas(linea, "bueno", 180, 1, rng)
    m3 = mc.MascaraCara()
    i3 = m3.aprender(mezcla)
    m3.aprobar("medicion")
    c3 = Counter(m3.juzgar(cr).veredicto for cr in guard[("bueno", 0)] + guard[("bueno", 180)])
    return dict(res=res, base=base_res, versiones=ver,
                colada=dict(descartadas=i3.descartadas, veredictos=dict(c3)),
                anclas=[(a.nombre, a.tipo, a.activa) for a in m.anclas],
                ms=round(1000 * float(np.mean(t)), 1),
                ms_p95=round(1000 * float(np.percentile(t, 95)), 1),
                piezas=inf.piezas, descartadas=inf.descartadas)


def sello(k, n):
    linea = CintaIC(3000 + k)
    s = SelloCinta(12)
    s.poner_franja(Franja("arriba", (ci.SELLO_A_Y - ci.AGUJERO_Y) / ci.MM, 0.6))
    s.duplicar("arriba", "abajo")
    avisos = s.aprender([linea.escena("bueno", 0).img for _ in range(12)])
    s.aprobar("medicion")
    prueba = CintaIC(7000 + k)
    out = {"avisos": avisos}
    t = []
    for nombre, sel, fr, f in (("bueno", None, "A", 3), ("hueco_A", "hueco", "A", 1),
                               ("tenue_A", "tenue", "A", 1), ("hueco_B", "hueco", "B", 1),
                               ("tenue_B", "tenue", "B", 1), ("vacio", None, "A", 1)):
        cnt = Counter()
        for _ in range(max(1, int(n * f))):
            caso = "vacio" if nombre == "vacio" else "bueno"
            e = prueba.escena(caso, 0, sello=sel, franja=fr)
            t0 = time.perf_counter()
            tr = s.analizar(e.img)
            t.append(time.perf_counter() - t0)
            if not s.ve_agujeros:
                cnt["sin_agujeros"] += 1
            elif not tr:
                cnt["ok"] += 1
            else:
                quien = {"A": "arriba", "B": "abajo"}[fr]
                cnt["malo_franja_correcta" if (sel and any(x.franja == quien for x in tr))
                    else "malo"] += 1
        out[nombre] = dict(cnt)
    out["ms"] = round(1000 * float(np.mean(t)), 1)
    return out


def tabla(todo):
    def suma(clave, sub):
        c = Counter()
        for r in todo["polaridad"]:
            c.update(r[sub][clave])
        return c
    print("\nPOLARIDAD CON MÁSCARA  (veredictos sumados de", len(todo["polaridad"]), "corridas)")
    print(f"{'caso':16s} {'n':>5s}  {'acierto':>8s}  {'escapes OK':>10s}   detalle   | línea base 'dot': OK / NO OK / sin decidir")
    for caso, rot, _ in CASOS:
        key = f"{caso}_{rot}"
        c = suma(key, "res")
        b = suma(key, "base")
        n = sum(c.values())
        esp = ESPERADO.get((caso, rot), mc.NO_CALZA)
        ac = c[esp] / n
        # otro lote es la MISMA pieza con otra serigrafía: OK no es escape
        esc = c[mc.OK] / n if esp != mc.OK and caso != "otro_lote" else 0.0
        print(f"{key:16s} {n:5d}  {ac:8.1%}  {esc:10.1%}   {dict(c)} | {b['ok']}/{b['no_ok']}/{b['sin_decidir']}")
    ms = [r["ms"] for r in todo["polaridad"]]
    print("ms por pieza (media de corridas):", round(float(np.mean(ms)), 1),
          " p95:", max(r["ms_p95"] for r in todo["polaridad"]))
    print("versiones (v1 + otro lote aprobado):", [r["versiones"] for r in todo["polaridad"]][0])
    print("aprender con una al revés colada:", [r["colada"] for r in todo["polaridad"]])
    print("\nSELLO DE LA CINTA")
    c = Counter()
    for r in todo["sello"]:
        for k, v in r.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    c[(k, kk)] += vv
    for k in ("bueno", "hueco_A", "tenue_A", "hueco_B", "tenue_B", "vacio"):
        print(f"  {k:8s}", {kk: v for (kk0, kk), v in c.items() if kk0 == k})
    print("  ms por cuadro:", round(float(np.mean([r["ms"] for r in todo["sello"]])), 1))
    print("  avisos al aprender:", [r["avisos"] for r in todo["sello"]])


if __name__ == "__main__":
    corridas = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    cv2.setNumThreads(1)
    todo = {"corridas": corridas, "n": n, "jitter_px": JIT,
            "polaridad": [corrida(k, n) for k in range(corridas)],
            "sello": [sello(k, n) for k in range(corridas)]}
    out = AQUI / "resultados" / "polaridad.json"
    out.write_text(json.dumps(todo, ensure_ascii=False, indent=1), encoding="utf-8")
    tabla(todo)
    print("\n->", out)
