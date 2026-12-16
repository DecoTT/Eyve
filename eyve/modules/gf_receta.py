"""
Receta de un sorteo de golden finger: los modelos de tablilla y las reglas.

Una *receta* dice dos cosas:

1. **Los modelos de tablilla**: cuántos pads, a qué paso, cuáles son largos,
   cuáles tienen quiebre, dónde empieza y termina la zona *bonding* de cada
   pad (la de contacto, la estricta) y dónde la *non-bonding*, y qué pads de
   prueba no debe tapar la cinta Kapton.  Todo en mm, medido desde el borde
   de los pads que da al borde de la tablilla.

2. **Las reglas**: para cada defecto y cada zona, qué se acepta.  Una regla
   es una de estas formas:

   - ``"no"``                         no se acepta ninguno
   - ``"si"``                         se acepta (se anota, no rechaza)
   - ``{"max_mm": x}``                se acepta si su medida mayor es <= x mm
   - ``{"max_pct_lado": p}``          (nick) largo y profundidad <= p % del
                                      lado del pad en que está
   - ``{"ancho_max_mm": a, "exposicion": False}``
                                      (rayón) sin cobre/níquel a la vista y
                                      ancho <= a
   - ``{"exposicion_max_pct_area": p}``
                                      (rayón) si expone, el área expuesta no
                                      pasa del p % del área non-bonding del pad

   Más las reglas de la cinta (``"kapton"``): traslape mínimo sobre el
   final de los pads, si puede tapar pads de prueba, cuánto puede pasar del
   borde de la tablilla, y si se acepta que falte.

Por qué la receta vive en un JSON y no en el código: los criterios reales
son de cada cliente y suelen ser confidenciales.  El repo trae una receta
de EJEMPLO (`RECETA_EJEMPLO`, valores inventados y redondos); la del
cliente se carga desde su carpeta y nunca entra al repo.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Optional

#: Los defectos que la inspección sabe reconocer, con su nombre para la
#: pantalla.  El orden es el de la tabla del registro.
DEFECTOS: dict[str, str] = {
    "rayon":            "Rayón",
    "cobre_expuesto":   "Cobre/níquel expuesto",
    "nick":             "Nick (mordida en el pad)",
    "dent":             "Dent (abolladura)",
    "punto_blanco":     "Punto blanco / decoloración",
    "oxidacion":        "Oxidación",
    "material_extrano": "Material extraño / mancha bajo Kapton",
    "peel_off":         "Solder mask levantada (peel off)",
    "nodulo":           "Nódulo",
    "kapton_faltante":  "Kapton faltante",
    "kapton_traslape":  "Kapton corto (traslape)",
    "kapton_cubre_pad": "Kapton cubriendo otro pad",
    "kapton_borde":     "Kapton pasa del borde",
    "no_ubicada":       "Tablilla no ubicada",
}

ZONAS = {"bonding": "bonding", "non_bonding": "non-bonding", "tablilla": "tablilla"}

#: Modelo genérico de ejemplo: 20 pads rectos, dos largos.
_MODELO_EJEMPLO_A = {
    "n_pads": 20,
    "paso_mm": 1.5,
    "ancho_pad_mm": 1.0,
    "largo_pad_mm": 3.6,
    "largo_largo_mm": 5.2,
    "largos": [4, 5],
    "quiebre": [],
    "quiebre_dx_mm": 0.5,
    "quiebre_y0_mm": 1.8,
    "quiebre_y1_mm": 2.4,
    "gap_borde_mm": 0.2,
    "bonding_mm": 1.3,
    "kapton_top_mm": 7.0,
    # pads de prueba que la cinta no debe tapar: (x en unidades de pad, y0 mm, ancho mm, alto mm)
    "pads_prueba": [[4.5, 8.3, 0.7, 0.6], [12.0, 8.3, 0.7, 0.6]],
}

#: Modelo genérico con pads de quiebre (los de la derecha dan un paso).
_MODELO_EJEMPLO_B = dict(_MODELO_EJEMPLO_A, largos=[2, 3],
                         quiebre=list(range(8, 20)),
                         pads_prueba=[[2.5, 8.3, 0.7, 0.6], [14.0, 8.3, 0.7, 0.6]])

#: Receta de EJEMPLO: valores redondos e inventados, no de ningún cliente.
RECETA_EJEMPLO: dict[str, Any] = {
    "nombre": "Ejemplo genérico (valores inventados)",
    "nota": "Receta de muestra para probar Eyve. Los criterios de un cliente "
            "se cargan desde su propio archivo.",
    "px_por_mm_nominal": 40.0,
    #: piezas con algo a ±este % de su límite van a REVISAR (0 = apagado)
    "margen_revisar_pct": 0,
    "modelos": {"Ejemplo A": _MODELO_EJEMPLO_A, "Ejemplo B": _MODELO_EJEMPLO_B},
    "reglas": {
        "rayon":            {"bonding": {"ancho_max_mm": 0.1, "exposicion": False},
                             "non_bonding": {"exposicion_max_pct_area": 1.0}},
        "cobre_expuesto":   {"bonding": "no", "non_bonding": {"max_mm": 0.3}},
        "nick":             {"bonding": "no", "non_bonding": {"max_pct_lado": 10}},
        "dent":             {"bonding": {"max_mm": 0.2}, "non_bonding": {"max_mm": 1.0}},
        "punto_blanco":     {"bonding": {"max_mm": 0.5}, "non_bonding": "si"},
        "oxidacion":        {"bonding": "no", "non_bonding": "si"},
        "material_extrano": {"bonding": "no", "non_bonding": {"max_mm": 0.5}},
        "peel_off":         {"bonding": "no", "non_bonding": "no"},
        "nodulo":           {"bonding": "no", "non_bonding": {"max_mm": 0.5}},
    },
    "kapton": {
        "traslape_min_mm": 1.5,
        "cubre_pads": False,
        "faltante": False,
        "sobresale_borde_max_mm": 0.1,
    },
    #: referencias al documento del cliente (vacías en el ejemplo)
    "refs": {},
    "fuera_de_alcance": {
        "dull_pad": "Pad opaco: se decide con microscopio de 1000x o SEM; "
                    "con cámara solo se ve una diferencia de color, no el daño.",
        "rugosidad": "Rugosidad RMS: se mide con rugosímetro, no con cámara.",
    },
}


def receta_ejemplo() -> dict:
    return copy.deepcopy(RECETA_EJEMPLO)


def cargar_receta(path: str | Path) -> dict:
    """Lee una receta JSON y la completa con lo que falte del ejemplo."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    base = receta_ejemplo()
    for k in ("nombre", "nota", "px_por_mm_nominal", "refs", "fuera_de_alcance",
              "margen_revisar_pct", "luz_desde"):
        if k in data:
            base[k] = data[k]
    if "modelos" in data:
        base["modelos"] = {}
        for nombre, m in data["modelos"].items():
            mm = dict(_MODELO_EJEMPLO_A)
            mm.update(m)
            base["modelos"][nombre] = mm
    if "reglas" in data:
        base["reglas"].update(data["reglas"])
    if "kapton" in data:
        base["kapton"].update(data["kapton"])
    base["_archivo"] = str(path)
    base["_avisos"] = [f"{nombre}: {p}" for nombre, m in base["modelos"].items()
                       for p in problemas_geometria(m)]
    return base


def guardar_receta(receta: dict, path: str | Path) -> None:
    data = {k: v for k, v in receta.items() if not k.startswith("_")}
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")


# ── evaluar un hallazgo contra la receta ─────────────────────────────────────
def _ref(receta: dict, tipo: str) -> str:
    r = receta.get("refs", {}).get(tipo, "")
    return f" ({r})" if r else ""


def medida_principal(h: dict) -> Optional[float]:
    """La medida que se compara con max_mm: diámetro o largo, en mm."""
    for k in ("diam_mm", "largo_mm"):
        if h.get(k) is not None:
            return float(h[k])
    return None


def evaluar(h: dict, receta: dict) -> tuple[bool, str]:
    """
    ¿Pasa este hallazgo?  Devuelve (ok, motivo), donde el motivo dice la
    regla que se aplicó con la medida y el límite, para el registro.
    """
    tipo = h["tipo"]
    nombre = DEFECTOS.get(tipo, tipo)
    ref = _ref(receta, tipo)

    if tipo == "no_ubicada":
        return False, f"{nombre}: {h.get('detalle', 'no se encontraron los pads del modelo')}"

    if tipo.startswith("kapton_"):
        k = receta["kapton"]
        if tipo == "kapton_faltante":
            ok = bool(k.get("faltante", False))
            return ok, f"{nombre} en pads {h.get('pads', '?')}{ref}"
        if tipo == "kapton_cubre_pad":
            ok = bool(k.get("cubre_pads", False))
            return ok, f"{nombre}: tapa el pad de prueba {h.get('pads', '?')}{ref}"
        if tipo == "kapton_traslape":
            lim = float(k.get("traslape_min_mm", 1.5))
            v = float(h["traslape_mm"])
            ok = v >= lim
            return ok, (f"{nombre}: {v:.2f} mm sobre el final de los pads "
                        f"{'>=' if ok else '<'} {lim:.2f} mm{ref}")
        if tipo == "kapton_borde":
            lim = float(k.get("sobresale_borde_max_mm", 0.0))
            v = float(h["sobresale_mm"])
            ok = v <= lim
            return ok, f"{nombre}: sobresale {v:.2f} mm (máx {lim:.2f}){ref}"
        return False, nombre

    zona = h.get("zona", "non_bonding")
    regla = receta["reglas"].get(tipo, {})
    r = regla.get(zona, regla.get("todas", "no"))
    zt = ZONAS.get(zona, zona)
    med = medida_principal(h)
    med_txt = f" {med:.2f} mm" if med is not None else ""

    if r == "no":
        return False, f"{nombre}{med_txt} en {zt}: no se permite{ref}"
    if r == "si":
        return True, f"{nombre}{med_txt} en {zt}: se acepta{ref}"
    if not isinstance(r, dict):
        return False, f"{nombre} en {zt}: regla desconocida {r!r}"

    if "max_pct_lado" in r:
        p = float(r["max_pct_lado"])
        pl, pp = float(h.get("pct_lado", 0)), float(h.get("pct_prof", 0))
        ok = pl <= p and pp <= p
        return ok, (f"{nombre} en {zt}: largo {pl:.0f} % y profundidad {pp:.0f} % "
                    f"del lado {'<=' if ok else '>'} {p:.0f} %{ref}")

    if tipo == "rayon":
        expuesto = bool(h.get("expuesto", False))
        if "exposicion" in r or "ancho_max_mm" in r:
            if expuesto and not r.get("exposicion", False):
                return False, f"{nombre} en {zt} con cobre/níquel expuesto{ref}"
            a = float(h.get("ancho_mm", 0))
            lim = float(r.get("ancho_max_mm", 1e9))
            ok = a <= lim
            return ok, (f"{nombre} en {zt}: ancho {a:.2f} mm "
                        f"{'<=' if ok else '>'} {lim:.2f} mm{ref}")
        if "exposicion_max_pct_area" in r:
            if not expuesto:
                return True, f"{nombre} en {zt} sin exposición: se acepta{ref}"
            p = float(r["exposicion_max_pct_area"])
            v = float(h.get("pct_area", 0))
            ok = v <= p
            return ok, (f"{nombre} en {zt} con exposición: {v:.1f} % del área "
                        f"{'<=' if ok else '>'} {p:.1f} %{ref}")

    if "max_mm" in r:
        lim = float(r["max_mm"])
        v = med if med is not None else 0.0
        ok = v <= lim
        return ok, f"{nombre}{med_txt} en {zt} {'<=' if ok else '>'} {lim:.2f} mm{ref}"

    return False, f"{nombre} en {zt}: regla sin límite {r!r}"


def medida_y_limite(h: dict, receta: dict) -> Optional[tuple[float, float]]:
    """
    La medida del hallazgo y el límite numérico que la decide, si la regla
    tiene uno (las de "no"/"si" no lo tienen: ahí no hay "cerca del límite").
    """
    tipo = h["tipo"]
    if tipo == "kapton_traslape":
        return float(h["traslape_mm"]), float(receta["kapton"].get("traslape_min_mm", 1.5))
    if tipo == "kapton_borde":
        return float(h["sobresale_mm"]), float(receta["kapton"].get("sobresale_borde_max_mm", 0.0))
    if tipo.startswith("kapton_") or tipo == "no_ubicada":
        return None
    regla = receta["reglas"].get(tipo, {})
    r = regla.get(h.get("zona", "non_bonding"), regla.get("todas", "no"))
    if not isinstance(r, dict):
        return None
    if "max_pct_lado" in r:
        return max(float(h.get("pct_lado", 0)), float(h.get("pct_prof", 0))), float(r["max_pct_lado"])
    if tipo == "rayon":
        if h.get("expuesto"):
            if "exposicion_max_pct_area" in r:
                return float(h.get("pct_area", 0)), float(r["exposicion_max_pct_area"])
            return None                            # expuesto donde no se permite
        if "ancho_max_mm" in r:
            return float(h.get("ancho_mm", 0)), float(r["ancho_max_mm"])
        return None
    if "max_mm" in r:
        med = medida_principal(h)
        return (med if med is not None else 0.0), float(r["max_mm"])
    return None


def dudoso(h: dict, receta: dict, margen_pct: Optional[float] = None) -> bool:
    """
    ¿La medida cae a ±margen % de su límite?  Ahí un pixel de error cambia el
    veredicto: la pieza va a REVISAR (la ve una persona) en vez de decidirse.
    `margen_revisar_pct` de la receta; 0 lo apaga.
    """
    m = receta.get("margen_revisar_pct", 0) if margen_pct is None else margen_pct
    if not m:
        return False
    ml = medida_y_limite(h, receta)
    if ml is None or ml[1] <= 0:
        return False
    v, lim = ml
    return abs(v - lim) <= float(m) / 100.0 * lim


# ── geometría de un modelo ───────────────────────────────────────────────────
def pad_poligono_mm(modelo: dict, i: int) -> list[tuple[float, float]]:
    """
    Contorno del pad `i` en mm: x desde el centro del pad 0, y hacia ARRIBA
    desde el borde inferior de los pads.
    """
    paso = modelo["paso_mm"]
    w = modelo["ancho_pad_mm"]
    largo = modelo["largo_largo_mm"] if i in modelo["largos"] else modelo["largo_pad_mm"]
    cx = i * paso
    x0, x1 = cx - w / 2, cx + w / 2
    if i in modelo.get("quiebre", []):
        dx = modelo["quiebre_dx_mm"]
        y0, y1 = modelo["quiebre_y0_mm"], modelo["quiebre_y1_mm"]
        return [(x0, 0), (x1, 0), (x1, y0), (x1 + dx, y1), (x1 + dx, largo),
                (x0 + dx, largo), (x0 + dx, y1), (x0, y0)]
    return [(x0, 0), (x1, 0), (x1, largo), (x0, largo)]


#: hueco mínimo entre pads vecinos (mm) por debajo del cual el modelo está mal
HUECO_MIN_MM = 0.1


def problemas_geometria(modelo: dict) -> list[str]:
    """
    Lo que no puede ser en un modelo: pads vecinos que se tocan o se enciman
    (típico: un pad con quiebre que se corre encima del vecino derecho).  Un
    modelo así da hallazgos falsos en la costura; hay que corregir la receta.
    """
    out = []
    paso, w = modelo["paso_mm"], modelo["ancho_pad_mm"]
    q = set(modelo.get("quiebre", []))
    dx = modelo.get("quiebre_dx_mm", 0.0)
    y1 = modelo.get("quiebre_y1_mm", 0.0)
    if paso - w < HUECO_MIN_MM:
        out.append(f"hueco entre pads {paso - w:.2f} mm (paso {paso} − ancho {w})")
    for i in range(modelo["n_pads"] - 1):
        j = i + 1
        if not (q & {i, j}):
            continue
        if min(largo_pad(modelo, i), largo_pad(modelo, j)) <= y1:
            continue
        hueco = paso - w + (dx if j in q else 0.0) - (dx if i in q else 0.0)
        if hueco < HUECO_MIN_MM:
            out.append(f"pads {i} y {j}: arriba del quiebre quedan a {hueco:.2f} mm")
    return out


def largo_pad(modelo: dict, i: int) -> float:
    return modelo["largo_largo_mm"] if i in modelo["largos"] else modelo["largo_pad_mm"]


def zona_en(modelo: dict, i: int, y_mm: float) -> str:
    """Zona de un punto del pad `i` a `y_mm` del borde inferior del pad."""
    if y_mm <= modelo["bonding_mm"]:
        return "bonding"
    if i in modelo["largos"] and y_mm >= modelo["largo_pad_mm"]:
        return "bonding"
    return "non_bonding"


def area_non_bonding_mm2(modelo: dict, i: int) -> float:
    """Área non-bonding del pad (para la regla del % del área)."""
    w = modelo["ancho_pad_mm"]
    return w * (modelo["largo_pad_mm"] - modelo["bonding_mm"])


def tramos_zona(modelo: dict, i: int) -> list[tuple[str, float, float]]:
    """Las zonas del pad `i` como tramos (zona, y0, y1) en mm."""
    b = modelo["bonding_mm"]
    lp = modelo["largo_pad_mm"]
    t = [("bonding", 0.0, b), ("non_bonding", b, lp)]
    if i in modelo["largos"]:
        t.append(("bonding", lp, modelo["largo_largo_mm"]))
    return t
