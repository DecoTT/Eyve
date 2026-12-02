# -*- coding: utf-8 -*-
"""
Polaridad con máscara: la cara del IC con anclas.

Lo que tiene que cumplir, con IC sintéticos de otra línea (otro date code,
otro punto, otra luz): OK en piezas buenas, "al revés" a 180, "girada 90" a
90/270, "no calza" con otro número de parte, otra marca, la cara de abajo,
pocket vacío y otra serigrafía; sin aprobar no juzga; tocar la máscara quita
la aprobación; viaja con el job y vuelve aprobada; y una segunda versión
aprobada hace pasar la otra serigrafía.
"""
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np

from eyve.core import job as J
from eyve.demo.cinta_ic import CintaIC, recorte
from eyve.modules import mascara_cara as mc
from eyve.modules.mascara import APROBADA, POR_APROBAR
from eyve.modules.polarity_module import PolarityModule

fails = []


def check(name, cond, extra=""):
    print(("  OK    " if cond else "  FALLA  ") + f"{name} {extra}")
    if not cond:
        fails.append(name)


rng = np.random.default_rng(7)


def piezas(c, caso, rot, n):
    out = []
    for _ in range(n):
        e = c.escena(caso, rot)
        out.append(recorte(e.img, e.caja, jitter=1.5, rng=rng))
    return out


linea = CintaIC(41)
m = mc.MascaraCara(nombre="v1")
inf = m.aprender(piezas(linea, "bueno", 0, 14))
check("aprende", m.estado == POR_APROBAR, str(inf))
activas = {a.nombre for a in m.anclas if a.activa}
check("anclas: logo y número de parte activas", {"logo", "número de parte"} <= activas, str(activas))
check("anclas: el date code queda fuera", not any(a.activa and (a.nombre.startswith("texto") or a.nombre.startswith("variable")) for a in m.anclas))
# el date code (línea de abajo) no es ancla activa: cambia de lote en lote
h0 = m._media.shape[0]
check("ninguna ancla activa en la línea del date code",
      not any(a.activa and a.tipo == mc.IMPRESION and (a.caja[1] + a.caja[3]) / 2 > 0.72 * h0 for a in m.anclas),
      str([(a.nombre, a.caja, a.activa) for a in m.anclas]))

prueba = CintaIC(42)
buenas = piezas(prueba, "bueno", 0, 20)
check("sin aprobar no juzga", all(m.analizar(p).veredicto == mc.SIN_MASCARA for p in buenas[:3]))
m.aprobar("prueba")
check("aprobada", m.lista)

esperado = [("bueno", 0, mc.OK), ("bueno", 180, mc.AL_REVES), ("bueno", 90, mc.GIRADA_90),
            ("bueno", 270, mc.GIRADA_90), ("otro_pn", 0, mc.NO_CALZA), ("otra_marca", 0, mc.NO_CALZA),
            ("abajo", 0, mc.NO_CALZA), ("vacio", 0, mc.NO_CALZA)]
for caso, rot, want in esperado:
    ps = buenas if (caso, rot) == ("bueno", 0) else piezas(prueba, caso, rot, 12)
    c = Counter(m.analizar(p).veredicto for p in ps)
    # piezas MALAS que salen OK: cero, siempre
    if want != mc.OK:
        check(f"{caso} {rot}: ninguna sale OK", c[mc.OK] == 0, str(dict(c)))
    check(f"{caso} {rot}: casi todas {want}", c[want] >= len(ps) - 1, str(dict(c)))

# otra serigrafía de la MISMA pieza: es pieza buena.  Puede calzar o pedir
# versión nueva ("no calza"), pero nunca salir al revés ni girada
c = Counter(m.analizar(p).veredicto for p in piezas(prueba, "otro_lote", 0, 12))
check("otro lote: nunca al revés ni girada", c[mc.AL_REVES] + c[mc.GIRADA_90] == 0, str(dict(c)))

r = m.analizar(piezas(prueba, "bueno", 180, 1)[0])
check("el vector coincide con el cuadrante", r.angulo is not None and abs(((r.angulo - 180) + 180) % 360 - 180) < 20,
      f"angulo={r.angulo}")

# tocar la máscara quita la aprobación
an = m.anclas[-1]
m.activar(an.nombre, not an.activa)
check("cambiar un ancla quita la aprobación", not m.lista and m.estado == POR_APROBAR)
m.activar(an.nombre, not an.activa)
m.aprobar("prueba")

# viaja con el job y vuelve aprobada; si alguien la altera, ya no
sku = mc.CaraSKU()
sku.versiones.append(m)
mod = PolarityModule()
mod.cara = sku
mod.set_method("mascara")
mod.target_class = "IC"
mod.enabled = True
with tempfile.TemporaryDirectory() as d:
    job = J.capture([mod], name="SKU prueba")
    job.save(Path(d))
    check("el adjunto se guarda", (Path(d) / "SKU_prueba.cara.npz").exists())
    otro = PolarityModule()
    J.apply(J.Job.load(Path(d) / "SKU_prueba.yaml"), [otro])
    check("vuelve el método", otro.method == "mascara")
    check("vuelve aprobada", len(otro.cara.listas) == 1 and otro.cara.listas[0].aprobada_por == "prueba")
    res = otro.analyze_roi(piezas(prueba, "bueno", 180, 1)[0])
    check("juzga después de cargar", res.is_correct is False and "al revés" in res.verdict_text, res.verdict_text)
    # alterar el archivo: la huella ya no cuadra
    m2 = mc.MascaraCara.de_bytes(m.a_bytes())
    m2._media[5, 5] += 0.3
    m3 = mc.MascaraCara.de_bytes(m2.a_bytes())
    check("alterada no queda aprobada", not m3.lista and m3.estado != APROBADA)
    # quitar la cara del módulo borra el adjunto al guardar
    otro.cara = mc.CaraSKU()
    J.capture([otro], name="SKU prueba", base=job).save(Path(d))
    check("sin cara no queda adjunto viejo", not (Path(d) / "SKU_prueba.cara.npz").exists())

# producción: varios cuadros por pieza, un cuadro movido no decide
import cv2
mod = PolarityModule()
mod.cara = mc.CaraSKU()
mod.cara.versiones.append(m)
mod.set_method("mascara")
borroso = lambda p: cv2.GaussianBlur(p, (0, 0), 6)
b0 = piezas(prueba, "bueno", 0, 3)
check("un cuadro movido no decide", mod.votar(1, borroso(b0[0])) is None)
check("uno claro tampoco, todavía", mod.votar(1, b0[1]) is None)
r = mod.votar(1, b0[2])
check("dos claros que coinciden deciden OK", r is not None and r.is_correct is True,
      r.verdict_text if r else "None")
v = piezas(prueba, "bueno", 180, 2)
mod.votar(2, v[0])
r = mod.votar(2, v[1])
check("al revés decide al revés", r is not None and r.is_correct is False and "al revés" in r.verdict_text,
      r.verdict_text if r else "None")
mod.votar(5, borroso(b0[0]))
check("un pedazo de track sin un cuadro claro no se juzga", mod.cerrar(5) is None)
for _ in range(PolarityModule.VOTOS_PEDAZO):
    mod.votar(3, borroso(b0[0]))
r = mod.cerrar(3)
check("se fue sin un cuadro claro: no es OK", r is not None and r.is_correct is False,
      r.verdict_text if r else "None")
check("cerrar una pieza ya decidida no hace nada", mod.cerrar(1) is None)
for _ in range(PolarityModule.VOTOS_TURBIOS):
    r = mod.votar(4, borroso(b0[0]))
check("al tope de cuadros decide solo", r is not None and r.is_correct is False)

# otra versión de la serigrafía: las dos pasan
v2 = sku.nueva()
v2.aprender(piezas(CintaIC(43), "otro_lote", 0, 14))
v2.aprobar("prueba")
c = Counter(sku.analizar(p).veredicto for p in piezas(prueba, "otro_lote", 0, 10))
check("otro lote aprobado pasa", c[mc.OK] >= 9, str(dict(c)))
c = Counter(sku.analizar(p).veredicto for p in buenas[:10])
check("el lote de antes sigue pasando", c[mc.OK] >= 9, str(dict(c)))
c = Counter(sku.analizar(p).veredicto for p in piezas(prueba, "bueno", 180, 6))
check("al revés sigue al revés con dos versiones", c[mc.AL_REVES] >= 5 and c[mc.OK] == 0, str(dict(c)))

# impresión OSCURA sobre cuerpo claro (capacitor electrolítico: letras negras
# sobre el bote plateado, con reflejos): las anclas son la impresión, no lo
# más brillante
inv = lambda ps: [255 - p for p in ps]
m5 = mc.MascaraCara()
m5.aprender(inv(piezas(linea, "bueno", 0, 14)))
check("impresión oscura: se elige el lado oscuro", m5._signo < 0, f"signo={m5._signo}")
act5 = {a.nombre for a in m5.anclas if a.activa}
check("impresión oscura: logo y número de parte activas", {"logo", "número de parte"} <= act5, str(act5))
m5.aprobar("prueba")
c = Counter(m5.analizar(p).veredicto for p in inv(piezas(prueba, "bueno", 0, 10)))
check("impresión oscura: buenas OK", c[mc.OK] >= 9, str(dict(c)))
c = Counter(m5.analizar(p).veredicto for p in inv(piezas(prueba, "bueno", 180, 10)))
check("impresión oscura: al revés, ninguna OK", c[mc.OK] == 0 and c[mc.AL_REVES] >= 9, str(dict(c)))

# una al revés colada entre las buenas no se aprende
mez = piezas(linea, "bueno", 0, 13) + piezas(linea, "bueno", 180, 1)
m4 = mc.MascaraCara()
i4 = m4.aprender(mez)
check("una al revés entre las buenas se descarta", i4.descartadas >= 1, str(i4))

print("\n" + ("TODO OK" if not fails else f"FALLAS: {fails}"))
sys.exit(1 if fails else 0)
