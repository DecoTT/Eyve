# -*- coding: utf-8 -*-
"""
Mascara de impresion: solo la tinta, una por tinta, con holgura.

Lo que tiene que cumplir: calla en tela buena de OTRO rollo (geometria, registro
e hilo distintos), marca un fantasma del rango medido, el deslizador manda, y una
mascara alterada o de otra tela no juzga.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np

from eyve.demo.tela_real import TelaRealista
from eyve.modules.mascara import APROBADA, POR_APROBAR
from eyve.modules.mascara_impresion import MascaraImpresion

fails = []


def check(name, got, want):
    ok = got == want
    print(("  OK    " if ok else "  FALLA  ") + f"{name}: got={got!r} want={want!r}")
    if not ok:
        fails.append(name)


def check_true(name, cond, extra=""):
    print(("  OK    " if cond else "  FALLA  ") + f"{name} {extra}")
    if not cond:
        fails.append(name)


def tela(motivo, tejido, paleta, rollo, seed=5):
    return TelaRealista(motif=motivo, weave=tejido, paleta=paleta, rollo=rollo, seed=seed)


def aprender(motivo, tejido, paleta, rollo=1):
    p = tela(motivo, tejido, paleta, rollo)
    b = []
    for _ in range(24):
        b.append(p.frame())
        p.advance(0.33)
    m = MascaraImpresion()
    m.aprender(b)
    return m


def vuelta(p, m, paso=0.5):
    """Cuadros con regiones en media vuelta de tela buena."""
    n = 0
    for _ in range(int(p.fabric_len / p.speed / paso / 2)):
        p.advance(paso)
        n += bool(m.analizar(p.frame()))
    return n


print("\n[1] Aprende la impresion, limpia")
m = aprender("diamantes", "canasta", "negro")
check("queda por aprobar", m.estado, POR_APROBAR)
check("una mascara por tinta", len(m._tintas), 2)
check("sin aprobar no marca", m.analizar(tela("diamantes", "canasta", "negro", 2).frame()), [])
m.aprobar("Ana")
check("aprobada y quien", (m.estado, m.aprobada_por), (APROBADA, "Ana"))
v = m.vista(tela("diamantes", "canasta", "negro", 2).frame(), lado=200)
check("tres paneles", v.shape, (200, 600, 3))
izq = v[:, :200, 0].astype(int)
medio = float(np.mean(np.min(np.abs(izq[..., None] - np.array([0, 120, 255])), axis=-1) > 12))
check_true("definida: casi no hay tonos intermedios", medio < 0.03, f"{medio:.3f}")

print("\n[2] Tela buena de otros rollos: no marca (el registro y el arco cambian)")
for rollo in (0, 3, 4, 7):
    check(f"diamantes·canasta·negro rollo {rollo}", vuelta(tela("diamantes", "canasta", "negro", rollo, 800 + rollo), m), 0)

print("\n[3] Otro material no calza y no juzga")
otro = tela("flores", "canasta", "negro", 1, 5)
check("no engancha", (m.analizar(otro.frame()), m.enganchada), ([], False))

print("\n[4] Un fantasma del rango medido (0.25 a 0.5) se marca")
mal = 0
for semilla in range(6):
    p = tela("diamantes", "canasta", "negro", 3, 900 + semilla)
    p._rng.seed(semilla)
    fx, fy = p.screen_to_fabric(480, 270)
    p.doble_impresion(fx, fy, largo=500)
    mal += not m.analizar(p.frame())
check_true("fantasma por defecto, 6 semillas", mal <= 1, f"se escapan {mal}")

print("\n[5] El deslizador manda, sin reaprender")
p = tela("puntos", "tafetan", "rojo", 0, 41)
m2 = aprender("puntos", "tafetan", "rojo")
m2.aprobar("x")
p._rng.seed(2)
fx, fy = p.screen_to_fabric(480, 270)
p.doble_impresion(fx, fy, largo=500, fuerza=0.4)
f = p.frame()
m2.holgura = 4
antes = len(m2.analizar(f))
m2.holgura = 10
check_true("mas holgura no marca mas", len(m2.analizar(f)) <= antes, f"{antes} -> {len(m2.analizar(f))}")
m2.holgura = 40
check("holgura enorme calla", m2.analizar(f), [])
m2.holgura = 4
m2.tinta_min = 0.9
check("exigir casi toda la tinta calla", m2.analizar(f), [])
m2.tinta_min = 0.18
check("y al volver marca lo mismo", len(m2.analizar(f)), antes)
check_true("mover los deslizadores no quita la aprobacion", m2.lista)

print("\n[6] Una mascara alterada pierde la aprobacion")
m2._dist = m2._dist + 0.5
check("ya no esta lista", m2.lista, False)
check("ni marca", m2.analizar(f), [])

print("\n[7] Que falte tinta se marca")
p = tela("flores", "sarga", "rojo", 5, 11)
m3 = aprender("flores", "sarga", "rojo")
m3.aprobar("x")
fx, fy = p.screen_to_fabric(480, 270)
p.franja_sin_tinta(fx, fy, largo=700, ancho=160, severidad=0.95)
m3.analizar(p.frame())
check_true("una franja ancha y fuerte sale como falta de tinta",
           any("falta" in t for t in m3.tipos), str(m3.tipos[:3]))

print("\n[8] La franja sin tinta por defecto, a lo largo del viaje")
m4 = aprender("diamantes", "sarga", "azul")
m4.aprobar("x")
buena = 0
pb = tela("diamantes", "sarga", "azul", 3, 803)
for _ in range(30):
    pb.advance(0.5)
    buena += bool(m4._banda(m4.mapa(pb.frame())))
check("en tela buena la banda calla", buena, 0)
vistas = 0
for semilla in range(8):
    p = tela("diamantes", "sarga", "azul", 3, 700 + semilla)
    p._rng.seed(semilla)
    fx, fy = p.screen_to_fabric(480, 100 + 45 * semilla)
    p.falla("franja_sin_tinta", fx, fy, largo=700)
    m4.analizar(p.frame())
    vistas += any("falta" in t for t in m4.tipos)
check_true("se ve donde cruza tinta", vistas >= 4, f"{vistas} de 8 (antes 0)")

print("\n[9] Dos tintas sobrepuestas y corridas no son tinta de más")
m5 = aprender("rayas", "canasta", "negro", rollo=24)
m5.aprobar("x")
check("el asomo del rosa junto al negro (rollo 15)", vuelta(tela("rayas", "canasta", "negro", 15, 815), m5), 0)
marcados = 0
for semilla in range(6):
    p = tela("rayas", "canasta", "negro", 15, 900 + semilla)
    p._rng.seed(semilla)
    fx, fy = p.screen_to_fabric(480, 270)
    p.doble_impresion(fx, fy, largo=500)
    marcados += bool(m5.analizar(p.frame()))
check_true("y el fantasma de ese material se sigue viendo", marcados >= 4, f"{marcados} de 6, en un solo cuadro")
m5.registro = 0.0
check_true("sin la tolerancia el asomo sale: no es que no haya nada",
           vuelta(tela("rayas", "canasta", "negro", 15, 815), m5) > 0)

print()
if fails:
    print(f"FALLARON {len(fails)}: {fails}")
    sys.exit(1)
print("todo bien")
