"""
Golden finger con cinta Kapton, sintético: para probar el sorteo de tablillas.

Una tira de pads dorados al borde de una tablilla verde, vista desde arriba,
con la cinta Kapton (ámbar, translúcida) encima, como llegan las tablillas a
un sorteo: debajo de la cinta el oro se ve naranja y la máscara verde se ve
olivo.  Arriba, fuera de la cinta, unos pads de prueba que la cinta no debe
tapar.  Abajo, el borde de la tablilla y la mesa.

La geometría sale del *modelo* de la receta (pads, paso, largos, quiebres,
zonas), así que el mismo generador sirve para cualquier modelo.

Defectos que se pueden sembrar (`tipo`), cada uno con su medida verdadera
para comparar lo que mide la inspección:

    rayon             línea; ``expuesto`` = níquel/cobre a la vista
    cobre_expuesto    mancha de cobre o níquel, de borde nítido
    nick              mordida en un lado del pad (se ve la máscara)
    dent              abolladura: sombra arriba-izquierda, brillo abajo-derecha
    nodulo            bulto: al revés que el dent
    punto_blanco      mancha clara, de borde suave
    oxidacion         mancha café, tenue y difusa
    material_extrano  mancha oscura sobre la cinta, o bajo ella (``mancha``)
    peel_off          máscara levantada junto al pad: cobre a la vista
    kapton_faltante   la cinta se acaba antes, o le falta un pedazo
    kapton_traslape   la cinta queda corta sobre el final de los pads
    kapton_cubre_pad  la cinta sube hasta tapar los pads de prueba
    kapton_borde      la cinta pasa del borde de la tablilla

La luz viene de arriba-izquierda (como una lámpara de anillo inclinada o una
barra a un lado); es lo que deja distinguir un dent de un nódulo.

Lo que NO es: no es la física del oro, el níquel ni la cinta.  Es una
escena sintética honesta, con variación de luz, color, posición, giro,
escala, foco y ruido de pieza en pieza; lo que se mida aquí no sustituye a
probar con tablillas reales.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from eyve.modules import gf_receta as GR

#: márgenes de la escena (mm)
MARGEN_X_MM = 3.0
ARRIBA_MM = 9.6      # sobre el borde inferior de los pads
ABAJO_MM = 1.0       # debajo del borde de la tablilla (la mesa)
SS = 4               # sobremuestreo de las máscaras

# colores BGR (0-255)
MASCARA = np.array([55, 120, 62], np.float32)
MESA = np.array([40, 41, 43], np.float32)
CANTO = np.array([130, 160, 170], np.float32)
ORO = np.array([82, 168, 205], np.float32)
COBRE = np.array([60, 105, 190], np.float32)
NIQUEL = np.array([168, 170, 168], np.float32)
BLANCO = np.array([232, 236, 238], np.float32)
OXIDO = np.array([60, 88, 122], np.float32)
MANCHA = np.array([25, 28, 32], np.float32)
BASURA = np.array([18, 18, 20], np.float32)
SERIGRAFIA = np.array([225, 230, 230], np.float32)
#: transmisión de la cinta por canal (B, G, R)
KAPTON_T = np.array([0.33, 0.70, 0.97], np.float32)

TIPOS_SUPERFICIE = ("rayon", "cobre_expuesto", "nick", "dent", "nodulo",
                    "punto_blanco", "oxidacion", "material_extrano", "peel_off")
TIPOS_KAPTON = ("kapton_faltante", "kapton_traslape", "kapton_cubre_pad",
                "kapton_borde")
TIPOS = TIPOS_SUPERFICIE + TIPOS_KAPTON


@dataclass
class Escena:
    img: np.ndarray
    #: los defectos sembrados, con su medida y zona verdaderas y el veredicto
    #: de la receta para cada uno (`ok`, `motivo`)
    verdad: list = field(default_factory=list)
    #: ¿la pieza es OK según la receta?
    ok: bool = True
    px_por_mm: float = 40.0
    modelo: str = ""
    #: transformación (2x3) de la escena ideal al cuadro
    M: Optional[np.ndarray] = None


class _Lienzo:
    """La escena ideal (sin giro ni luz) y sus conversiones mm -> px."""

    def __init__(self, modelo: dict, s: float):
        self.m = modelo
        self.s = s
        n = modelo["n_pads"]
        self.W = int(round(((n - 1) * modelo["paso_mm"] + 2 * MARGEN_X_MM
                            + modelo.get("quiebre_dx_mm", 0)) * s))
        self.H = int(round((ARRIBA_MM + modelo["gap_borde_mm"] + ABAJO_MM) * s))
        #: fila del borde inferior de los pads
        self.yb = self.H - (ABAJO_MM + modelo["gap_borde_mm"]) * s
        #: fila del borde de la tablilla
        self.y_borde = self.H - ABAJO_MM * s

    def px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        return (MARGEN_X_MM + x_mm) * self.s, self.yb - y_mm * self.s

    def poly(self, pts_mm) -> np.ndarray:
        return np.array([self.px(x, y) for x, y in pts_mm], np.float32)


def _cobertura(shape, polys, ss: int = SS) -> np.ndarray:
    """Máscara 0..1 con bordes suaves (sobremuestreada) de unos polígonos px."""
    h, w = shape
    big = np.zeros((h * ss, w * ss), np.uint8)
    pts = [np.round(np.asarray(p, np.float64) * ss).astype(np.int32) for p in polys]
    cv2.fillPoly(big, pts, 255, lineType=cv2.LINE_8)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _roi(poly: np.ndarray, shape, pad: int = 4):
    h, w = shape
    x0 = max(0, int(math.floor(poly[:, 0].min())) - pad)
    x1 = min(w, int(math.ceil(poly[:, 0].max())) + pad + 1)
    y0 = max(0, int(math.floor(poly[:, 1].min())) - pad)
    y1 = min(h, int(math.ceil(poly[:, 1].max())) + pad + 1)
    return y0, y1, x0, x1


def _cobertura_local(img_shape, poly: np.ndarray, pad: int = 4):
    y0, y1, x0, x1 = _roi(poly, img_shape[:2], pad)
    local = poly - np.array([x0, y0], np.float32)
    m = _cobertura((y1 - y0, x1 - x0), [local])
    return (y0, y1, x0, x1), m


def _mezclar(img, sl, m, color, alpha=1.0):
    y0, y1, x0, x1 = sl
    a = (m * alpha)[..., None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + color * a


def _blob(rng, cx, cy, rx, ry, ang, irreg=0.18, n=18) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + irreg * rng.uniform(-1, 1, n)
    r = np.convolve(np.r_[r[-1], r, r[0]], [0.25, 0.5, 0.25], "valid")
    x, y = rx * r * np.cos(t), ry * r * np.sin(t)
    c, s = math.cos(ang), math.sin(ang)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], 1).astype(np.float32)


def _feret(poly: np.ndarray) -> float:
    d = poly[:, None, :] - poly[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


# ── muestreo de defectos ─────────────────────────────────────────────────────
def _limite(receta: dict, tipo: str, zona: str, default: float) -> float:
    r = receta["reglas"].get(tipo, {}).get(zona)
    if isinstance(r, dict) and "max_mm" in r:
        return float(r["max_mm"])
    return default


def _pad_y_en_zona(modelo, rng, zona, i, alto_mm):
    """Un pad y una altura (centro, mm) donde un defecto de `alto_mm` cabe en la zona."""
    margen = 0.08 + alto_mm / 2
    tramos = [t for t in GR.tramos_zona(modelo, i) if t[0] == zona
              and (t[2] - t[1]) > 2 * margen]
    if not tramos:
        return None
    _, a, b = tramos[rng.integers(len(tramos))]
    y = float(rng.uniform(a + margen, b - margen))
    # en un pad con quiebre, nada sobre el tramo diagonal
    if i in modelo.get("quiebre", []):
        q0, q1 = modelo["quiebre_y0_mm"] - 0.05, modelo["quiebre_y1_mm"] + 0.05
        if y + alto_mm / 2 > q0 and y - alto_mm / 2 < q1:
            return None
    return y


def sembrar(modelo: dict, receta: dict, rng: np.random.Generator,
            tipo: Optional[str] = None, zona: Optional[str] = None) -> dict:
    """Un defecto al azar (o del tipo/zona pedidos) con su medida verdadera."""
    if tipo is None:
        tipo = TIPOS[rng.integers(len(TIPOS))]
    d: dict = {"tipo": tipo}
    if tipo in TIPOS_KAPTON:
        d["zona"] = "tablilla"
        if tipo == "kapton_faltante":
            d["modo"] = "corta" if rng.random() < 0.5 else "hueco"
        elif tipo == "kapton_traslape":
            d["traslape_mm"] = float(rng.uniform(0.3, 1.4))
        elif tipo == "kapton_cubre_pad":
            d["sobre_prueba_mm"] = float(rng.uniform(0.15, 0.45))
        elif tipo == "kapton_borde":
            d["sobresale_mm"] = float(rng.uniform(0.25, 0.7))
        return d

    w_pad = modelo["ancho_pad_mm"]
    for _ in range(50):
        i = int(rng.integers(modelo["n_pads"]))
        z = zona or ("bonding" if rng.random() < 0.5 else "non_bonding")
        if tipo in ("dent", "nodulo", "punto_blanco", "material_extrano",
                    "cobre_expuesto", "oxidacion"):
            lim = {"dent": (0.15, 1.0), "nodulo": (0.15, 0.8),
                   "punto_blanco": (0.8, 0.8), "material_extrano": (0.3, 0.8),
                   "cobre_expuesto": (0.15, 0.3), "oxidacion": (0.5, 0.5)}[tipo]
            ref = _limite(receta, tipo, z, lim[0] if z == "bonding" else lim[1])
            diam = float(np.clip(ref * rng.uniform(0.45, 2.0), 0.08, 1.3))
            if tipo == "oxidacion":
                diam = float(rng.uniform(0.35, 1.0))
            ry = diam / 2
            rx = min(diam / 2, 0.42 * w_pad)
            y = _pad_y_en_zona(modelo, rng, z, i, 2 * ry)
            if y is None:
                continue
            d.update(pad=i, zona=z, y_mm=y, rx_mm=rx, ry_mm=ry,
                     ang=float(rng.uniform(-0.3, 0.3)) if rx < ry else float(rng.uniform(0, np.pi)))
            if tipo == "cobre_expuesto":
                d["material"] = "cu" if rng.random() < 0.6 else "ni"
            if tipo == "material_extrano":
                d["mancha"] = bool(rng.random() < 0.5)
            return d
        if tipo == "rayon":
            largo = float(rng.uniform(0.3, 1.1))
            ang = float(rng.uniform(-1.1, 1.1))          # desde la vertical
            alto = abs(largo * math.cos(ang))
            if abs(largo * math.sin(ang)) > 0.8 * w_pad:
                continue
            y = _pad_y_en_zona(modelo, rng, z, i, alto)
            if y is None:
                continue
            exp = bool(rng.random() < 0.5)
            ancho = float(rng.uniform(0.05, 0.12) if exp else rng.uniform(0.05, 0.18))
            d.update(pad=i, zona=z, y_mm=y, largo_mm=largo, ancho_mm=ancho,
                     ang=ang, expuesto=exp, material="ni" if rng.random() < 0.6 else "cu",
                     pct_area=100 * largo * ancho / GR.area_non_bonding_mm2(modelo, i))
            return d
        if tipo == "nick":
            if i in modelo.get("quiebre", []):
                continue
            largo = float(rng.uniform(0.12, 0.75))
            prof = float(rng.uniform(0.06, 0.2))
            y = _pad_y_en_zona(modelo, rng, z, i, largo)
            if y is None:
                continue
            lado = "izq" if rng.random() < 0.5 else "der"
            d.update(pad=i, zona=z, y_mm=y, largo_mm=largo, prof_mm=prof, lado=lado,
                     pct_lado=100 * largo / GR.largo_pad(modelo, i),
                     pct_prof=100 * prof / w_pad)
            return d
        if tipo == "peel_off":
            if i in modelo.get("quiebre", []):
                continue
            largo = float(rng.uniform(0.3, 1.1))
            ancho = float(rng.uniform(0.08, 0.25))
            y = _pad_y_en_zona(modelo, rng, z, i, largo)
            if y is None:
                continue
            d.update(pad=i, zona=z, y_mm=y, largo_mm=largo, ancho_mm=ancho,
                     lado="izq" if rng.random() < 0.5 else "der")
            return d
    raise RuntimeError(f"no cupo un {tipo} en el modelo")


def sembrar_pieza(modelo: dict, receta: dict, rng: np.random.Generator,
                  p_limpia: float = 0.35, p_doble: float = 0.15,
                  tipos: Optional[tuple] = None) -> list[dict]:
    """Los defectos de una pieza: ninguno, uno o dos."""
    if rng.random() < p_limpia:
        return []
    tipos = tipos or TIPOS
    n = 2 if rng.random() < p_doble else 1
    out = []
    usados = set()
    for _ in range(n):
        t = tipos[rng.integers(len(tipos))]
        if t in TIPOS_KAPTON and usados & set(TIPOS_KAPTON):
            continue
        usados.add(t)
        out.append(sembrar(modelo, receta, rng, tipo=t))
    return out


# ── la escena ────────────────────────────────────────────────────────────────
def generar(modelo: dict, receta: dict, defectos: list[dict],
            rng: np.random.Generator, px_por_mm: Optional[float] = None,
            variar: bool = True, nombre_modelo: str = "") -> Escena:
    s0 = float(px_por_mm or receta.get("px_por_mm_nominal", 40.0))
    s = s0 * (rng.uniform(0.98, 1.02) if variar else 1.0)
    L = _Lienzo(modelo, s)
    # la textura del oro y de la máscara es del material (mm): a 40 px/mm
    # mide lo de siempre; el foco y el ruido de abajo son de la cámara (px)
    k_tex = s0 / 40.0
    H, W = L.H, L.W
    shape = (H, W)
    verdad = [dict(d) for d in defectos]

    # ── tablilla y mesa ──────────────────────────────────────────────────
    img = np.empty((H, W, 3), np.float32)
    mascara = MASCARA * (rng.uniform(0.9, 1.1, 3) if variar else 1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6 * k_tex)
    tex = tex / (tex.std() + 1e-6)
    img[:] = mascara
    img *= (1 + 0.04 * tex)[..., None]
    yb_borde = int(round(L.y_borde))
    img[yb_borde:] = MESA
    img[yb_borde - 2:yb_borde] = CANTO

    # ── serigrafía y pads de prueba ──────────────────────────────────────
    letras = np.zeros((H, W), np.uint8)
    for i in range(0, modelo["n_pads"], 3):
        x, y = L.px(i * modelo["paso_mm"] - 0.25, 7.45)
        cv2.putText(letras, str(i), (int(x), int(y + 0.45 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.012 * s, 255, max(1, int(0.05 * s)), cv2.LINE_AA)
    _mezclar(img, (0, H, 0, W), letras.astype(np.float32) / 255.0, SERIGRAFIA, 0.9)
    prueba_polys = []
    for (xi, y0, w, h) in modelo.get("pads_prueba", []):
        cx = xi * modelo["paso_mm"]
        prueba_polys.append(L.poly([(cx - w / 2, y0), (cx + w / 2, y0),
                                    (cx + w / 2, y0 + h), (cx - w / 2, y0 + h)]))

    # ── pads (con nicks restados) ────────────────────────────────────────
    pads = [L.poly(GR.pad_poligono_mm(modelo, i)) for i in range(modelo["n_pads"])]
    big = np.zeros((H * SS, W * SS), np.uint8)
    cv2.fillPoly(big, [np.round(p * SS).astype(np.int32) for p in pads + prueba_polys], 255)
    w_pad = modelo["ancho_pad_mm"]
    for d in verdad:
        if d["tipo"] != "nick":
            continue
        i = d["pad"]
        cx = i * modelo["paso_mm"]
        xe = cx - w_pad / 2 if d["lado"] == "izq" else cx + w_pad / 2
        sg = 1 if d["lado"] == "izq" else -1
        ya, yb = d["y_mm"] - d["largo_mm"] / 2, d["y_mm"] + d["largo_mm"] / 2
        pr = d["prof_mm"]
        pts = [(xe - sg * 0.2, ya), (xe + sg * pr, ya + 0.02), (xe + sg * pr, yb - 0.02),
               (xe - sg * 0.2, yb)]
        cv2.fillPoly(big, [np.round(L.poly(pts) * SS).astype(np.int32)], 0)
        d["cx_px"], d["cy_px"] = L.px(xe, d["y_mm"])
        d["_poly"] = L.poly(pts)
    m_pads = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    del big

    oro = ORO * (rng.uniform(0.94, 1.06, 3) if variar else 1)
    grano = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2 * k_tex)
    grano = grano / (grano.std() + 1e-6)
    cepillo = cv2.GaussianBlur(rng.normal(0, 1, (1, W)).astype(np.float32), (0, 0), 0.8 * k_tex)
    cepillo = cepillo / (cepillo.std() + 1e-6)
    sup = oro * (1 + 0.035 * grano + 0.02 * cepillo)[..., None]
    img = img * (1 - m_pads[..., None]) + sup * m_pads[..., None]

    # ── defectos en la superficie (bajo la cinta) ────────────────────────
    for d in verdad:
        t = d["tipo"]
        if t in ("nick",) or t in TIPOS_KAPTON:
            continue
        i = d["pad"]
        cx_mm = i * modelo["paso_mm"]
        if i in modelo.get("quiebre", []) and d["y_mm"] > 0.5 * (modelo["quiebre_y0_mm"]
                                                                 + modelo["quiebre_y1_mm"]):
            cx_mm += modelo["quiebre_dx_mm"]
        cx, cy = L.px(cx_mm, d["y_mm"])
        d["cx_px"], d["cy_px"] = cx, cy
        if t == "peel_off":
            xe = cx_mm - w_pad / 2 if d["lado"] == "izq" else cx_mm + w_pad / 2
            sg = -1 if d["lado"] == "izq" else 1
            ya, yb = d["y_mm"] - d["largo_mm"] / 2, d["y_mm"] + d["largo_mm"] / 2
            pts = [(xe - sg * 0.03, ya)]
            k = 7
            for j in range(k + 1):
                yy = ya + (yb - ya) * j / k
                pts.append((xe + sg * d["ancho_mm"] * rng.uniform(0.75, 1.0), yy))
            pts.append((xe - sg * 0.03, yb))
            poly = L.poly(pts)
            sl, m = _cobertura_local(img.shape, poly)
            _mezclar(img, sl, m, COBRE * rng.uniform(0.92, 1.05))
            d["_poly"] = poly
            d["cx_px"], d["cy_px"] = L.px(xe + sg * d["ancho_mm"] / 2, d["y_mm"])
            continue
        if t == "rayon":
            dx = math.sin(d["ang"]) * d["largo_mm"] / 2 * s
            dy = math.cos(d["ang"]) * d["largo_mm"] / 2 * s
            p0, p1 = np.array([cx - dx, cy + dy]), np.array([cx + dx, cy - dy])
            n = np.array([dy, dx]) / (np.hypot(dx, dy) + 1e-9) * d["ancho_mm"] * s / 2
            curva = n / (np.linalg.norm(n) + 1e-9) * rng.uniform(-0.6, 0.6)
            mid = (p0 + p1) / 2 + curva
            pts = np.array([p0 - n, mid - n, p1 - n * 0.5, p1 + n * 0.5, mid + n, p0 + n],
                           np.float32)
            sl, m = _cobertura_local(img.shape, pts)
            d["_poly"] = pts
            if d["expuesto"]:
                color = NIQUEL if d["material"] == "ni" else COBRE
                _mezclar(img, sl, m, color, 0.95)
            else:
                y0, y1, x0, x1 = sl
                img[y0:y1, x0:x1] *= (1 - 0.32 * m)[..., None]
            continue
        poly = _blob(rng, cx, cy, d["rx_mm"] * s, d["ry_mm"] * s, d["ang"],
                     irreg=0.12 if t in ("dent", "nodulo") else 0.2)
        d["diam_mm"] = _feret(poly) / s
        d["_poly"] = poly
        sl, m = _cobertura_local(img.shape, poly, pad=8)
        y0, y1, x0, x1 = sl
        if t == "cobre_expuesto":
            _mezclar(img, sl, m, COBRE if d["material"] == "cu" else NIQUEL, 0.95)
        elif t == "punto_blanco":
            m2 = cv2.GaussianBlur(m, (0, 0), 0.06 * s)
            m2 = np.clip(m2 * 1.15, 0, 1) * (m > 0.02)
            _mezclar(img, sl, m2, BLANCO, 0.8)
        elif t == "oxidacion":
            m2 = cv2.GaussianBlur(m, (0, 0), 0.08 * s)
            _mezclar(img, sl, m2, OXIDO, 0.5)
        elif t == "material_extrano" and d.get("mancha"):
            _mezclar(img, sl, m, MANCHA, 0.92)
        elif t in ("dent", "nodulo"):
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            ux, uy = (xx - cx) / (d["rx_mm"] * s), (yy - cy) / (d["ry_mm"] * s)
            r = np.sqrt(ux ** 2 + uy ** 2)
            dirc = (ux + uy) / (r + 1e-6) / math.sqrt(2)
            sombra = dirc * np.sin(np.pi * np.clip(r, 0, 1)) * (r < 1)
            if t == "nodulo":
                sombra = -sombra
            img[y0:y1, x0:x1] *= (1 + 0.55 * sombra * np.maximum(m, (r < 1)))[..., None]
    for d in verdad:
        if d["tipo"] in ("dent", "nodulo", "punto_blanco", "oxidacion", "cobre_expuesto",
                         "material_extrano") and "diam_mm" not in d:
            d["diam_mm"] = 2 * max(d["rx_mm"], d["ry_mm"])

    # ── la cinta Kapton ──────────────────────────────────────────────────
    top_pads = modelo["largo_largo_mm"] if modelo["largos"] else modelo["largo_pad_mm"]
    k_top = float(np.clip(modelo.get("kapton_top_mm", top_pads + 1.8)
                          + (rng.uniform(-0.15, 0.25) if variar else 0),
                          top_pads + 1.6, 1e9))
    k_bot = -modelo["gap_borde_mm"] + (rng.uniform(0.0, 0.12) if variar else 0.05)
    x_ini = -modelo["paso_mm"] * 0.6 - rng.uniform(0.2, 0.8)
    x_fin = (modelo["n_pads"] - 1) * modelo["paso_mm"] + modelo.get("quiebre_dx_mm", 0) \
        + modelo["paso_mm"] * 0.6 + rng.uniform(0.2, 0.8)
    inclin = rng.uniform(-0.08, 0.08) if variar else 0.0   # mm de diferencia de extremo a extremo
    huecos = []
    for d in verdad:
        t = d["tipo"]
        if t == "kapton_traslape":
            k_top = top_pads + d["traslape_mm"]
            inclin = 0.0
        elif t == "kapton_cubre_pad":
            pp = modelo.get("pads_prueba", [])
            alto = max((p[1] + p[3] for p in pp), default=top_pads + 3)
            k_top = alto + d["sobre_prueba_mm"]
        elif t == "kapton_borde":
            k_bot = -modelo["gap_borde_mm"] - d["sobresale_mm"]
        elif t == "kapton_faltante":
            n = modelo["n_pads"]
            if d["modo"] == "corta":
                j = int(rng.integers(n - 4, n - 1)) if rng.random() < 0.5 else int(rng.integers(1, 4))
                if j > n // 2:
                    x_fin = (j - 0.5) * modelo["paso_mm"] + rng.uniform(-0.2, 0.2)
                    d["pads"] = f"{j}-{n - 1}"
                else:
                    x_ini = (j - 0.5) * modelo["paso_mm"] + rng.uniform(-0.2, 0.2)
                    d["pads"] = f"0-{j - 1}"
            else:
                j = int(rng.integers(2, n - 4))
                ancho = int(rng.integers(2, 4))
                y_alto = float(rng.uniform(1.0, 2.6))
                huecos.append(((j - 0.5) * modelo["paso_mm"] + 0.1,
                               (j + ancho - 0.5) * modelo["paso_mm"] - 0.1, y_alto))
                d["pads"] = f"{j}-{j + ancho - 1}"
            d["cx_px"], d["cy_px"] = L.px(x_fin if d["modo"] == "corta" else
                                          (huecos[-1][0] + huecos[-1][1]) / 2, 1.0)
    poly_k = L.poly([(x_ini, k_bot), (x_fin, k_bot), (x_fin, k_top + inclin / 2),
                     (x_ini, k_top - inclin / 2)])
    m_k = _cobertura(shape, [poly_k])
    for (xa, xb, ya) in huecos:
        pts = [(xa, k_bot - 0.1), (xb, k_bot - 0.1), (xb - 0.15, ya), (xa + 0.2, ya - 0.1)]
        m_k = np.minimum(m_k, 1 - _cobertura(shape, [L.poly(pts)]))
    # brillo de la cinta: una franja suave, y el canto un poco más oscuro
    yy = np.arange(H, dtype=np.float32)[:, None]
    y_brillo = L.px(0, rng.uniform(1.0, k_top - 1.0))[1]
    brillo = 1 + rng.uniform(0.03, 0.09) * np.exp(-((yy - y_brillo) / (0.6 * s)) ** 2)
    tinte = KAPTON_T * (rng.uniform(0.96, 1.04, 3) if variar else 1)
    img = img * (1 - m_k[..., None]) + img * tinte * brillo[..., None] * m_k[..., None]
    for d in verdad:
        t = d["tipo"]
        if t == "kapton_traslape":
            d["cx_px"], d["cy_px"] = L.px((modelo["n_pads"] // 2) * modelo["paso_mm"], k_top)
        elif t == "kapton_cubre_pad":
            p = modelo["pads_prueba"][0]
            d["cx_px"], d["cy_px"] = L.px(p[0] * modelo["paso_mm"], p[1] + p[3] / 2)
            d["pads"] = "B"
        elif t == "kapton_borde":
            d["cx_px"], d["cy_px"] = L.px((modelo["n_pads"] // 2) * modelo["paso_mm"],
                                          -modelo["gap_borde_mm"])

    # ── basura encima de la cinta ────────────────────────────────────────
    for d in verdad:
        if d["tipo"] == "material_extrano" and not d.get("mancha"):
            poly = _blob(rng, d["cx_px"], d["cy_px"], d["rx_mm"] * s, d["ry_mm"] * s,
                         d["ang"], irreg=0.3)
            d["diam_mm"] = _feret(poly) / s
            d["_poly"] = poly
            sl, m = _cobertura_local(img.shape, poly)
            _mezclar(img, sl, m, BASURA, 0.95)

    # ── luz, giro, foco, ruido ───────────────────────────────────────────
    if variar:
        ganancia = rng.uniform(0.85, 1.15) * rng.uniform(0.95, 1.05, 3)
        xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
        grad = 1 + rng.uniform(-0.08, 0.08) * xx
        img = img * ganancia * grad[..., None]
        ang = rng.uniform(-0.6, 0.6)
        esc = 1.0
        tx, ty = rng.uniform(-1.0, 1.0) * s, rng.uniform(-0.25, 0.25) * s
    else:
        ang, esc, tx, ty = 0.0, 1.0, 0.0, 0.0
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, esc)
    M[:, 2] += (tx, ty)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    if variar:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 0.9))
        img += rng.normal(0, rng.uniform(2.0, 4.0), img.shape).astype(np.float32)
    else:
        img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = np.clip(img, 0, 255).astype(np.uint8)

    ok = True
    for d in verdad:
        if "cx_px" in d:
            p = M @ np.array([d["cx_px"], d["cy_px"], 1.0])
            d["cx_px"], d["cy_px"] = float(p[0]), float(p[1])
        poly = d.pop("_poly", None)
        if poly is not None:
            # la caja del defecto en el cuadro final (para etiquetas de YOLO)
            q = np.c_[np.asarray(poly, np.float64).reshape(-1, 2), np.ones(len(poly))] @ M.T
            d["caja_px"] = (float(q[:, 0].min()), float(q[:, 1].min()),
                            float(q[:, 0].max()), float(q[:, 1].max()))
        d["ok"], d["motivo"] = GR.evaluar(d, receta)
        ok = ok and d["ok"]
    return Escena(img=img, verdad=verdad, ok=ok, px_por_mm=s, modelo=nombre_modelo, M=M)


def pieza_al_azar(receta: dict, nombre_modelo: str, rng: np.random.Generator,
                  p_limpia: float = 0.35, px_por_mm: Optional[float] = None,
                  **kw) -> Escena:
    modelo = receta["modelos"][nombre_modelo]
    defectos = sembrar_pieza(modelo, receta, rng, p_limpia=p_limpia, **kw)
    return generar(modelo, receta, defectos, rng, px_por_mm=px_por_mm,
                   nombre_modelo=nombre_modelo)
