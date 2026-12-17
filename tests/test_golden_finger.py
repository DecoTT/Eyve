# -*- coding: utf-8 -*-
"""
Inspección de golden finger: que juzgue por ZONA y por MEDIDA, no solo que
"encuentre algo".

Con la receta de EJEMPLO (valores inventados) y tablillas sintéticas:

  [1] reglas: el mismo defecto pasa en non-bonding y no en bonding, el
      límite en mm se respeta, el nick por % del lado, el rayón por ancho y
      por exposición, la cinta por traslape.
  [2] una tablilla limpia sale OK, en los dos modelos (recto y con quiebre),
      y la escala medida por el paso de los pads es la de la escena.
  [3] cada defecto grande en bonding sale NG, con su tipo, cerca de donde se
      sembró, y su medida cerca de la verdadera.
  [4] lo tolerado: oxidación y punto blanco en non-bonding salen OK.
  [5] la cinta: faltante, corta, sobre los pads de prueba y fuera del borde.
  [6] otro modelo: si la foto no es del modelo elegido, NG "no ubicada".
  [7] el registro del lote: conteo, posición en el empaque, archivos.
"""
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eyve.modules import gf_receta as GR                      # noqa: E402
from eyve.modules.golden_finger import InspectorGF, dibujar   # noqa: E402
from eyve.demo import golden_finger as G                      # noqa: E402
from eyve.production.lote_sorteo import LoteSorteo            # noqa: E402

fails = []


def check(name, cond, extra=""):
    print(f"  {'OK  ' if cond else 'FALLA'}  {name} {extra}")
    if not cond:
        fails.append(name)


rec = GR.receta_ejemplo()

print("\n[1] Reglas por zona")
ok, _ = GR.evaluar({"tipo": "oxidacion", "zona": "non_bonding", "diam_mm": 0.6}, rec)
check("oxidación en non-bonding pasa", ok)
ok, mot = GR.evaluar({"tipo": "oxidacion", "zona": "bonding", "diam_mm": 0.6}, rec)
check("oxidación en bonding no pasa", not ok, mot)
check("dent 0.15 en bonding pasa (límite 0.2)",
      GR.evaluar({"tipo": "dent", "zona": "bonding", "diam_mm": 0.15}, rec)[0])
check("dent 0.25 en bonding no pasa",
      not GR.evaluar({"tipo": "dent", "zona": "bonding", "diam_mm": 0.25}, rec)[0])
check("nick 8 % en non-bonding pasa",
      GR.evaluar({"tipo": "nick", "zona": "non_bonding", "pct_lado": 8, "pct_prof": 8}, rec)[0])
check("nick 12 % de profundidad no pasa",
      not GR.evaluar({"tipo": "nick", "zona": "non_bonding", "pct_lado": 5, "pct_prof": 12}, rec)[0])
check("rayón fino sin exposición en bonding pasa",
      GR.evaluar({"tipo": "rayon", "zona": "bonding", "ancho_mm": 0.06, "expuesto": False}, rec)[0])
check("rayón con exposición en bonding no pasa",
      not GR.evaluar({"tipo": "rayon", "zona": "bonding", "ancho_mm": 0.06, "expuesto": True}, rec)[0])
check("rayón expuesto 0.5 % del área en non-bonding pasa",
      GR.evaluar({"tipo": "rayon", "zona": "non_bonding", "expuesto": True, "pct_area": 0.5}, rec)[0])
check("cinta con 1.2 mm de traslape no pasa",
      not GR.evaluar({"tipo": "kapton_traslape", "traslape_mm": 1.2}, rec)[0])
check("el motivo dice medida y límite",
      "0.25" in GR.evaluar({"tipo": "dent", "zona": "bonding", "diam_mm": 0.25}, rec)[1]
      and "0.20" in GR.evaluar({"tipo": "dent", "zona": "bonding", "diam_mm": 0.25}, rec)[1])

print("\n[2] Tablillas limpias")
for nombre in rec["modelos"]:
    m = rec["modelos"][nombre]
    insp = InspectorGF(rec, nombre)
    limpias_ok = 0
    escala_err = []
    for k in range(6):
        rng = np.random.default_rng(1000 + k)
        e = G.generar(m, rec, [], rng)
        r = insp.inspeccionar(e.img)
        limpias_ok += r.ok
        if r.px_por_mm:
            escala_err.append(abs(r.px_por_mm - e.px_por_mm) / e.px_por_mm)
        if not r.ok:
            print("     ", nombre, r.resumen())
    check(f"{nombre}: 6 de 6 limpias salen OK", limpias_ok == 6, f"({limpias_ok})")
    check(f"{nombre}: escala medida a menos de 0.5 %",
          escala_err and max(escala_err) < 0.005, f"{100 * max(escala_err or [1]):.2f} %")


def una(tipo, zona, nombre="Ejemplo A", semilla=0, **forzar):
    m = rec["modelos"][nombre]
    rng = np.random.default_rng(semilla)
    for _ in range(200):
        d = G.sembrar(m, rec, rng, tipo=tipo, zona=zona)
        if all(abs(d.get(k, v) - v) < 1e-9 if isinstance(v, float) else d.get(k) == v
               for k, v in forzar.items()):
            break
    for k, v in forzar.items():
        d[k] = v
    e = G.generar(m, rec, [d], rng)
    return e, InspectorGF(rec, nombre).inspeccionar(e.img)


print("\n[3] Defectos claros en bonding: NG, con su tipo, lugar y medida")
casos = [("dent", dict(rx_mm=0.2, ry_mm=0.2)), ("nodulo", dict(rx_mm=0.18, ry_mm=0.18)),
         ("punto_blanco", dict(rx_mm=0.4, ry_mm=0.45)),
         ("material_extrano", dict(rx_mm=0.2, ry_mm=0.2)),
         ("cobre_expuesto", dict(rx_mm=0.12, ry_mm=0.12)),
         ("oxidacion", dict(rx_mm=0.35, ry_mm=0.35)),
         ("rayon", dict(expuesto=True, ancho_mm=0.1)),
         ("nick", dict(prof_mm=0.15, largo_mm=0.4)),
         ("peel_off", dict(ancho_mm=0.15, largo_mm=0.6))]
for nombre in rec["modelos"]:
    for tipo, forz in casos:
        bien = 0
        for sem in range(3):
            e, r = una(tipo, "bonding", nombre, semilla=sem * 7 + 3, **forz)
            d = e.verdad[0]
            hall = [h for h in r.hallazgos if h["tipo"] == tipo
                    or {h["tipo"], tipo} == {"dent", "nodulo"}]
            cerca = [h for h in hall if "cx_px" in h and np.hypot(
                h["cx_px"] - d["cx_px"], h["cy_px"] - d["cy_px"]) < 0.9 * e.px_por_mm]
            if not r.ok and cerca:
                bien += 1
            else:
                print("     ", nombre, tipo, d["motivo"], "->", r.resumen())
        check(f"{nombre}: {tipo} en bonding -> NG y encontrado (3 de 3)", bien == 3, f"({bien})")

print("\n[4] Medida")
errs = []
for sem in range(6):
    e, r = una("dent", "non_bonding", "Ejemplo A", semilla=50 + sem,
               rx_mm=0.3, ry_mm=0.3)
    d = e.verdad[0]
    h = [h for h in r.hallazgos if h["tipo"] in ("dent", "nodulo")]
    if h:
        errs.append(abs(h[0]["diam_mm"] - d["diam_mm"]))
check("dent de 0.6 mm medido a menos de 0.08 mm (mediana)",
      len(errs) >= 5 and float(np.median(errs)) < 0.08, f"{np.round(errs, 3)}")

print("\n[5] Lo tolerado en non-bonding sale OK")
for tipo, forz in (("oxidacion", dict(rx_mm=0.3, ry_mm=0.4)),
                   ("punto_blanco", dict(rx_mm=0.35, ry_mm=0.5))):
    oks = 0
    for sem in range(3):
        e, r = una(tipo, "non_bonding", "Ejemplo A", semilla=20 + sem, **forz)
        oks += r.ok
        if not r.ok:
            print("     ", e.verdad[0]["motivo"], "->", r.resumen())
    check(f"{tipo} en non-bonding: OK (3 de 3)", oks == 3, f"({oks})")

print("\n[6] La cinta")
for tipo in G.TIPOS_KAPTON:
    for nombre in rec["modelos"]:
        bien = 0
        for sem in range(3):
            m = rec["modelos"][nombre]
            rng = np.random.default_rng(300 + sem)
            e = G.generar(m, rec, [G.sembrar(m, rec, rng, tipo=tipo)], rng)
            r = InspectorGF(rec, nombre).inspeccionar(e.img)
            bien += (not r.ok) and any(h["tipo"] == tipo for h in r.hallazgos)
        check(f"{nombre}: {tipo} -> NG (3 de 3)", bien == 3, f"({bien})")

print("\n[6b] La cinta con la tablilla sobre la mesa (foto de cámara, con margen)")


def en_mesa(img, s, alto_extra_mm=0.0):
    """Como la ve una cámara: la tablilla (más alta, si se pide) sobre una
    base oscura, con margen alrededor.  Las sintéticas cortan justo encima
    de los pads de prueba y la orilla de arriba es máscara; en una foto real
    ahí está la mesa."""
    if alto_extra_mm:
        tira = img[: max(2, int(0.2 * s))]   # máscara limpia (arriba de la cinta)
        reps = int(alto_extra_mm * s / tira.shape[0]) + 1
        pila = np.vstack([tira if k % 2 else tira[::-1] for k in range(reps)])
        img = np.vstack([pila[-int(alto_extra_mm * s):], img])
    h, w = img.shape[:2]
    H, W = int(h * 1.6) + 40, int(w * 1.15)
    f = np.full((H, W, 3), (24, 24, 26), np.uint8)
    y, x = (H - h) // 2, (W - w) // 2
    f[y:y + h, x:x + w] = img
    return f


for nombre in rec["modelos"]:
    m = rec["modelos"][nombre]
    ins = InspectorGF(rec, nombre)
    for extra, cual in ((0.0, "la tablilla acaba en la foto"), (3.0, "tablilla más alta")):
        bien = 0
        for sem in range(6):
            e = G.generar(m, rec, [], np.random.default_rng(600 + sem))
            bien += ins.inspeccionar(en_mesa(e.img, e.px_por_mm, extra)).veredicto == "OK"
        check(f"{nombre}, {cual}: 6 de 6 limpias salen OK", bien == 6, f"({bien})")
    bien = 0
    for sem in range(3):
        rng = np.random.default_rng(300 + sem)
        e = G.generar(m, rec, [G.sembrar(m, rec, rng, tipo="kapton_cubre_pad")], rng)
        r = ins.inspeccionar(en_mesa(e.img, e.px_por_mm, 3.0))
        bien += any(h["tipo"] == "kapton_cubre_pad" for h in r.hallazgos)
    check(f"{nombre}: la cinta sobre un pad de prueba se sigue viendo (3 de 3)", bien == 3,
          f"({bien})")

print("\n[7] Otro modelo")
e = G.generar(rec["modelos"]["Ejemplo A"], rec, [], np.random.default_rng(5))
otra = GR.receta_ejemplo()
otra["modelos"]["Ejemplo C"] = dict(otra["modelos"]["Ejemplo A"], n_pads=24)
r = InspectorGF(otra, "Ejemplo C").inspeccionar(e.img)
check("foto de 20 pads con modelo de 24 -> NG no ubicada",
      not r.ok and r.hallazgos[0]["tipo"] == "no_ubicada", r.resumen())
check("y se puede dibujar", dibujar(r).shape == e.img.shape)

print("\n[8] Registro del lote")
tmp = Path(tempfile.mkdtemp(prefix="eyve_lote_"))
try:
    L = LoteSorteo(numero_parte="PN-1/A", lote="L 77", date_code="2650", cantidad=180,
                   modelo="Ejemplo A", carpeta=tmp)
    check("pieza 1 -> bolsa 1, arreglo 1, posición 1", L.posicion_de(1) == (1, 1, 1))
    check("pieza 4 -> bolsa 1, arreglo 2, posición 1", L.posicion_de(4) == (1, 2, 1))
    check("pieza 60 -> bolsa 1, arreglo 20, posición 3", L.posicion_de(60) == (1, 20, 3))
    check("pieza 61 -> bolsa 2, arreglo 1, posición 1", L.posicion_de(61) == (2, 1, 1))
    check("pieza 180 -> bolsa 3, arreglo 20, posición 3", L.posicion_de(180) == (3, 20, 3))
    ng = [{"tipo": "dent", "ok": False, "motivo": "Dent 0.30 mm en bonding > 0.20 mm"}]
    tol = [{"tipo": "oxidacion", "ok": True, "motivo": "Oxidación en non-bonding: se acepta"}]
    for k in range(7):
        if k in (2, 5):
            L.registrar(False, ng + tol)
        else:
            L.registrar(True, tol if k == 0 else [])
    check("7 inspeccionadas, 5 OK, 2 NG",
          (L.inspeccionadas, L.ok_count, L.ng_count) == (7, 5, 2))
    check("NG por defecto: dent 2", L.ng_por_defecto() == {"dent": 2})
    filas = list(csv.reader(open(L.csv_piezas, encoding="utf-8-sig")))
    check("el CSV se escribe pieza por pieza (cabecera + 7)", len(filas) == 8, str(len(filas)))
    check("y trae el motivo de la NG", "bonding > 0.20" in filas[3][6], filas[3][6])
    d = L.cerrar()
    res = json.loads((d / "lote.json").read_text("utf-8"))
    check("el resumen trae P/N, lote, date code, OK y NG",
          (res["numero_parte"], res["lote"], res["date_code"], res["ok"], res["ng"])
          == ("PN-1/A", "L 77", "2650", 5, 2))
    check("pendientes = 180 - 7", res["pendientes"] == 173)
    check("la carpeta no lleva caracteres raros", "/" not in d.name and " " not in d.name, d.name)
    try:
        L.registrar(True, [])
        check("un lote cerrado no acepta más piezas", False)
    except RuntimeError:
        check("un lote cerrado no acepta más piezas", True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\n[9] Geometría imposible en la receta")
rec_g = GR.receta_ejemplo()
for nombre, mg in rec_g["modelos"].items():
    check(f"{nombre} no tiene pads que se toquen", GR.problemas_geometria(mg) == [],
          str(GR.problemas_geometria(mg)))
mg = dict(rec_g["modelos"]["Ejemplo B"])
mg["largos"] = [2, 3, 20]
mg["n_pads"] = 21
mg["quiebre_dx_mm"] = mg["paso_mm"] - mg["ancho_pad_mm"]   # el 19 se corre hasta el 20
pg = GR.problemas_geometria(mg)
check("un quiebre que se encima al vecino se avisa", any("19 y 20" in p for p in pg), str(pg))
tmp_g = Path(tempfile.mkdtemp())
try:
    rec_g["modelos"] = {"malo": mg}
    GR.guardar_receta(rec_g, tmp_g / "r.json")
    check("y cargar_receta lo deja en _avisos",
          any("malo" in a for a in GR.cargar_receta(tmp_g / "r.json")["_avisos"]))
finally:
    shutil.rmtree(tmp_g, ignore_errors=True)

print("\n[10] REVISAR: junto al límite no decide la máquina")
from eyve.modules.golden_finger import veredicto_de           # noqa: E402
rr = GR.receta_ejemplo()                                       # dent en bonding: máx 0.2 mm
dent = lambda d: {"tipo": "dent", "zona": "bonding", "diam_mm": d}   # noqa: E731
check("sin margen nada es dudoso", not GR.dudoso(dent(0.19), rr))
check("a 5 % del límite es dudoso con margen 10", GR.dudoso(dent(0.19), rr, 10))
check("y del otro lado también", GR.dudoso(dent(0.21), rr, 10))
check("lejos del límite no", not GR.dudoso(dent(0.10), rr, 10) and not GR.dudoso(dent(0.40), rr, 10))
check("lo que no se permite no tiene 'cerca'",
      not GR.dudoso({"tipo": "oxidacion", "zona": "bonding", "diam_mm": 0.3}, rr, 50))
check("medida y límite del traslape",
      GR.medida_y_limite({"tipo": "kapton_traslape", "traslape_mm": 1.4}, rr) == (1.4, 1.5))
hs = lambda *xs: [dict(ok=o, dudoso=d) for o, d in xs]       # noqa: E731
check("NG seguro gana a la duda", veredicto_de(hs((False, False), (True, True))) == (False, False))
check("duda sin NG seguro: REVISAR", veredicto_de(hs((True, True), (True, False))) == (False, True))
check("NG dudoso: REVISAR", veredicto_de(hs((False, True))) == (False, True))
check("nada dudoso ni NG: OK", veredicto_de(hs((True, False))) == (True, False))
rr["margen_revisar_pct"] = 15
rr["modelos"] = {"Ejemplo A": rr["modelos"]["Ejemplo A"]}
esc_r = G.generar(rr["modelos"]["Ejemplo A"], rr, [], np.random.default_rng(5))
res_r = InspectorGF(rr, "Ejemplo A").inspeccionar(esc_r.img)
check("una limpia sigue OK con margen", res_r.veredicto == "OK", res_r.resumen())
tmp_r = Path(tempfile.mkdtemp())
try:
    Lr = LoteSorteo("PN", "L", "DC", 3, carpeta=tmp_r)
    hd = {"tipo": "dent", "zona": "bonding", "diam_mm": 0.19, "ok": True, "dudoso": True,
          "motivo": "Dent 0.19 mm"}
    Lr.registrar(False, [hd], revisar=True)
    Lr.registrar(True, [])
    check("lote: una por revisar, una OK", (Lr.revisar_count, Lr.ok_count, Lr.ng_count) == (1, 1, 0))
    check("lo que hay que mirar queda anotado", Lr.piezas[0].motivos == ["Dent 0.19 mm"])
    Lr.resolver(1, True)
    check("revisada OK cuenta como OK", (Lr.revisar_count, Lr.ok_count) == (0, 2))
    try:
        Lr.resolver(2, False)
        check("no se 'revisa' una que no estaba en revisión", False)
    except ValueError:
        check("no se 'revisa' una que no estaba en revisión", True)
    res_j = json.loads((Lr.cerrar() / "lote.json").read_text("utf-8"))
    check("lote.json trae revisar y el resultado final",
          res_j["revisar"] == 0 and res_j["piezas"][0]["resultado"] == "OK")
finally:
    shutil.rmtree(tmp_r, ignore_errors=True)

print("\n[11] La duda según el error de medir, y qué hacer con ella")
ru = GR.receta_ejemplo()                                       # dent bonding: máx 0.2 mm
check("banda por incertidumbre: k veces la del defecto",
      abs(GR.banda_duda(dent(0.19), ru, 0, 2) - 2 * GR.INCERTIDUMBRE_DEF["dent|bonding"]) < 1e-9)
check("con k la banda no depende del límite (dent grande en non-bonding)",
      GR.banda_duda({"tipo": "dent", "zona": "non_bonding", "diam_mm": 0.9}, ru, 0, 1)
      == GR.INCERTIDUMBRE_DEF["dent|non_bonding"])
check("la receta puede poner su propia incertidumbre",
      GR.banda_duda(dent(0.19), dict(ru, incertidumbre={"dent|bonding": 0.1}), 0, 1) == 0.1)
check("0.19 contra 0.20 con 1x0.022: dudoso", GR.dudoso(dent(0.19), ru, 0, 1))
check("0.15 contra 0.20 con 1x0.022: no", not GR.dudoso(dent(0.15), ru, 0, 1))


def juzgar(d, va):
    h = dent(d)
    h["ok"], h["motivo"] = GR.evaluar(h, ru)
    GR.aplicar_duda(h, ru, GR.dudoso(h, ru, 0, 1), va)
    return h


check("duda→revisar: queda dudoso, la regla intacta",
      juzgar(0.19, "revisar")["dudoso"] and juzgar(0.19, "revisar")["ok"])
hn = juzgar(0.19, "ng")
check("duda→ng: un 0.19 se rechaza y lo dice", not hn["ok"] and "por la duda" in hn["motivo"],
      hn["motivo"])
check("duda→ng: un 0.21 ya era NG, sin nota", "por la duda" not in juzgar(0.21, "ng")["motivo"])
ho = juzgar(0.21, "ok")
check("duda→ok: un 0.21 se acepta y lo dice", ho["ok"] and "por la duda" in ho["motivo"])
check("lejos del límite la política no cambia nada",
      not juzgar(0.40, "ok")["ok"] and juzgar(0.05, "ng")["ok"])
h2 = juzgar(0.19, "ng")
GR.aplicar_duda(h2, ru, False)
check("aplicar_duda se puede repetir: vuelve a lo de la regla", h2["ok"] and "duda" not in h2["motivo"])

print("\n[12] Dataset sintético para la IA")
from eyve.demo import gf_dataset as GDS                       # noqa: E402
from eyve.modules import gf_ia as GIA                         # noqa: E402
from eyve.demo import golden_finger as GDm                    # noqa: E402
rx = GR.receta_ejemplo()
mx = next(iter(rx["modelos"]))
e = GDm.pieza_al_azar(rx, mx, np.random.default_rng(3), p_limpia=0.0)
check("cada defecto sembrado trae su caja", all("caja_px" in d for d in e.verdad
                                               if d["tipo"] not in GDm.TIPOS_KAPTON))
check("los tramos cubren todo el ancho", GIA.tramos(2000)[-1] + GIA.TRAMO == 2000
      and GIA.tramos(500) == [0])
lin = GDS.etiquetas_tramo([(3, (100, 50, 120, 70))], 0, 640, 400)
check("una caja dentro sale en formato YOLO", len(lin) == 1 and lin[0].startswith("3 "))
check("una caja cortada a la mitad o menos no sale",
      GDS.etiquetas_tramo([(3, (630, 50, 660, 70))], 0, 640, 400) == [])
check("el rayón expuesto es su propia clase",
      GDS.clase_de({"tipo": "rayon", "expuesto": True}) == "rayon_expuesto"
      and GDS.clase_de({"tipo": "nick"}) is None)
tmpd = Path(tempfile.mkdtemp())
try:
    pj = GDS.construir(tmpd / "GF", [rx], piezas=2)
    check("el dataset es un proyecto Eyve con sus clases",
          pj.class_names[:len(GDS.CLASES_IA)] == list(GDS.CLASES_IA)
          and pj.raw_image_count() > 0)
    from eyve.core.project_manager import load_project           # noqa: E402
    from eyve.training.train_manager import train_args_de        # noqa: E402
    check("el proyecto entrena sin espejo (la luz viene de un lado)",
          train_args_de(load_project(tmpd / "GF")).get("fliplr") == 0.0)

    print("\n[13] La IA junto al clásico")
    E = np.zeros((100, 200), np.int32)
    E[10:90, 20:60] = 1
    E[10:90, 100:140] = 2
    Zb = np.zeros((100, 200), bool)
    Zb[60:90] = True
    clasico = [{"tipo": "dent", "zona": "bonding", "pad": 0, "diam_mm": 0.3,
                "bbox": (30, 65, 10, 10)},
               {"tipo": "rayon", "zona": "non_bonding", "pad": 1, "expuesto": False,
                "largo_mm": 0.5, "ancho_mm": 0.08, "pct_area": 0.5, "bbox": (110, 20, 6, 20)}]
    dets = [{"clase": "nodulo", "conf": 0.9, "caja": (29, 64, 41, 76)},
            {"clase": "rayon_expuesto", "conf": 0.8, "caja": (109, 19, 117, 41)},
            {"clase": "cobre_expuesto", "conf": 0.6, "caja": (40, 30, 46, 36)},
            {"clase": "punto_blanco", "conf": 0.2, "caja": (45, 40, 50, 45)},
            {"clase": "dent", "conf": 0.9, "caja": (70, 30, 80, 40)}]
    rf = dict(rx, detector_ia={"modelo": "x", "conf": 0.35, "conf_tipo": 0.5})
    nuevos = GIA.fusionar(clasico, dets, E, Zb, None, 40.0, rf, None, lambda i: 4.0)
    check("corrige el tipo entre los que se miden por diámetro",
          clasico[0]["tipo"] == "nodulo" and clasico[0]["diam_mm"] == 0.3)
    check("corrige la exposición de un rayón", clasico[1]["expuesto"] is True)
    check("agrega lo que el clásico no vio, con su zona y su pad",
          len(nuevos) == 1 and nuevos[0]["tipo"] == "cobre_expuesto"
          and nuevos[0]["pad"] == 0 and nuevos[0]["zona"] == "non_bonding"
          and nuevos[0]["ia_sola"], str(nuevos))
    check("lo de poca confianza o fuera de los pads no entra",
          not any(n["tipo"] in ("punto_blanco", "dent") for n in nuevos))
    check("sin modelo en la receta no hay IA", GIA.detector_de(rx) is None)
    check("con un modelo que no existe tampoco (y no revienta)",
          GIA.detector_de(dict(rx, detector_ia={"modelo": str(tmpd / "no.pt")})) is None)

    print("\n[14] Fotos reales al proyecto, pre-etiquetadas")
    import cv2                                                     # noqa: E402
    from eyve.modules import gf_ajuste as GAJ                      # noqa: E402
    fotos_d = tmpd / "L9" / "fotos"
    fotos_d.mkdir(parents=True)
    for k in range(2):
        ek = GDm.pieza_al_azar(rx, mx, np.random.default_rng(40 + k), p_limpia=0.0,
                               px_por_mm=60)
        cv2.imwrite(str(fotos_d / f"{k:04d}.jpg"), ek.img)
    c = GAJ.importar(tmpd / "GF", fotos_d, rx, mx)
    reales = list((tmpd / "GF" / "raw" / "images" / "reales").glob("*.jpg"))
    check("cada foto entra en tramos a 40 px/mm", c["tramos"] == len(reales) > 0
          and all(cv2.imread(str(r)).shape[1] <= GIA.TRAMO for r in reales), str(c))
    check("con lo que vio la inspección como pre-etiqueta", c["cajas"] > 0, str(c))
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

print()
if fails:
    print(f"FALLARON {len(fails)}:")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("Todo bien.")
