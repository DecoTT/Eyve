# -*- coding: utf-8 -*-
"""
Sello de la cinta: dos franjas amarradas a los agujeros de arrastre.

Lo que tiene que cumplir: encuentra los agujeros (y no confunde las patas de
los IC con agujeros), la segunda franja sale de duplicar la primera y cae en
el otro sello, calla en cuadros buenos de otra línea, marca huecos con brillo
y tramos tenues en la franja correcta, sin aprobar no juzga, y viaja con el
job.
"""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eyve.core import job as J
from eyve.demo import cinta_ic as ci
from eyve.modules.sello_cinta import Franja, SealModule, SelloCinta, buscar_agujeros

fails = []


def check(name, cond, extra=""):
    print(("  OK    " if cond else "  FALLA  ") + f"{name} {extra}")
    if not cond:
        fails.append(name)


linea = ci.CintaIC(51)
cuadros = [linea.escena("bueno", 0).img for _ in range(12)]
ln = buscar_agujeros(cuadros[0])
check("agujeros", ln is not None and abs(ln.paso - 4 * ci.MM) < 2, f"paso={getattr(ln, 'paso', None)}")
vac = [buscar_agujeros(linea.escena("vacio", 0).img) for _ in range(5)]
check("agujeros también con pockets vacíos", all(v is not None and abs(v.paso - 4 * ci.MM) < 2 for v in vac))

s = SelloCinta(12)
s.poner_franja(Franja("arriba", (ci.SELLO_A_Y - ci.AGUJERO_Y) / ci.MM, 0.6))
b = s.duplicar("arriba", "abajo")
esperado = (ci.SELLO_B_Y - ci.AGUJERO_Y) / ci.MM
check("duplicar cae en el otro sello", abs(b.v_mm - esperado) < 0.15, f"{b.v_mm:.2f} vs {esperado:.2f}")

prueba = ci.CintaIC(52)
e = prueba.escena("bueno", 0, sello="hueco", franja="A")
avisos = s.aprender(cuadros)
check("aprende sin avisos", not avisos, str(avisos))
check("sin aprobar no juzga", s.analizar(e.img) == [])
s.aprobar("prueba")

falsas = sum(bool(s.analizar(prueba.escena("bueno", 0).img)) for _ in range(30))
check("cuadros buenos sin alarma", falsas == 0, f"{falsas}/30")
for sel, fr, nombre in (("hueco", "A", "arriba"), ("tenue", "A", "arriba"),
                        ("hueco", "B", "abajo"), ("tenue", "B", "abajo")):
    bien = 0
    for _ in range(10):
        tr = s.analizar(prueba.escena("bueno", 0, sello=sel, franja=fr).img)
        bien += any(t.franja == nombre for t in tr)
    check(f"{sel} en {nombre}", bien >= 9, f"{bien}/10")

# mover una franja quita la aprobación
s.poner_franja(Franja("arriba", 1.9, 0.6))
check("mover una franja quita la aprobación", not s.lista)

# viaja con el job
mod = SealModule()
mod.sello = SelloCinta(12)
mod.sello.poner_franja(Franja("arriba", (ci.SELLO_A_Y - ci.AGUJERO_Y) / ci.MM, 0.6))
mod.sello.duplicar("arriba", "abajo")
mod.sello.aprender(cuadros)
mod.sello.aprobar("prueba")
mod.enabled = True
with tempfile.TemporaryDirectory() as d:
    J.capture([mod], name="cinta").save(Path(d))
    otro = SealModule()
    J.apply(J.Job.load(Path(d) / "cinta.yaml"), [otro])
    check("vuelve aprobado", otro.sello.lista and otro.enabled, otro.estado_texto)
    v = otro.process(prueba.escena("bueno", 0, sello="hueco", franja="B").img, [],
                     prueba.escena("bueno", 0).img.copy())
    check("veta un hueco después de cargar", not v.ok, v.label)

print("\n" + ("TODO OK" if not fails else f"FALLAS: {fails}"))
sys.exit(1 if fails else 0)
