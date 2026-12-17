"""
Inspección cosmética de golden finger con cinta Kapton: OK/NG por pieza.

Lo que hace, en orden, con una foto de la tira de pads de una tablilla:

1. **Ubicar.**  Separa lo metálico (pads) por el canal rojo, endereza la
   foto con el borde inferior de los pads, y encuentra cada pad en la franja
   de abajo, donde todos los modelos son rectos.  Si no salen los pads del
   modelo, la pieza es NG "tablilla no ubicada": no se aprueba lo que no se
   pudo ver.

2. **Escala.**  Los px por mm salen del paso de los pads (medido sobre toda
   la tira contra el paso nominal del modelo).  No hace falta calibrar con
   un patrón cada vez: la tablilla trae su propia regla.

3. **Zonas.**  Con la posición de cada pad y la geometría del modelo se
   dibuja su contorno esperado y sus zonas bonding / non-bonding.

4. **Defectos.**
   - *nick*: parte del contorno esperado del pad donde se ve máscara;
   - *peel off*: metal fuera del contorno, pegado al pad;
   - en la superficie, cada pixel se compara con el fondo esperado de SU
     pad a esa altura (el mismo pad en otras filas y los demás pads en la
     misma fila); lo que se aparta se agrupa y se clasifica por cómo se
     aparta: más claro, más oscuro, otro color (cobre, níquel), alargado,
     o claro y oscuro juntos (dent / nódulo, según de qué lado cae la sombra);
   - la cinta: dónde cubre la máscara (la cinta le quita el azul), si
     falta entre pads, cuánto pasa del final de los pads, si tapa los pads
     de prueba y si sale del borde de la tablilla.

5. **Regla.**  Cada hallazgo se mide en mm y se juzga con la receta según
   su zona (`gf_receta.evaluar`).  La pieza es NG si uno solo no pasa.

Lo que NO hace: pad opaco (dull pad) y rugosidad, que necesitan microscopio
o rugosímetro; y "material extraño" y "mancha bajo Kapton" salen juntos
porque tienen la misma regla y con una cámara desde arriba no se sabe si la
mancha está sobre o bajo la cinta.

Dent contra nódulo depende de la dirección de la luz (`luz_desde` en la
receta).  Con luz difusa no se distingue: entonces se aplica la regla más
estricta de las dos.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from eyve.modules import gf_ia as GIA
from eyve.modules import gf_receta as GR


#: la escala con la que se afinaron los umbrales en pixeles (25 µm/px); a
#: otra escala se multiplican por k = px_por_mm / ESCALA_REF
ESCALA_REF = 40.0


def _kpx(v: float, k: float) -> int:
    """Tamaño de un kernel de `v` px a escala de referencia, a esta escala."""
    return max(1, int(round(v * k)))


def veredicto_de(hallazgos: list) -> tuple[bool, bool]:
    """
    (ok, revisar) de una pieza: NG si algo no pasa y no está en duda;
    si no, REVISAR si algo está en duda (pase o no); si no, OK.
    """
    ng_seguro = any(not h["ok"] and not h.get("dudoso") for h in hallazgos)
    revisar = not ng_seguro and any(h.get("dudoso") for h in hallazgos)
    return (not ng_seguro and not revisar), revisar


@dataclass
class Resultado:
    ok: bool
    hallazgos: list = field(default_factory=list)
    ubicada: bool = False
    px_por_mm: Optional[float] = None
    angulo: float = 0.0
    #: la foto enderezada, en la que están las coordenadas de `geom`
    img: Optional[np.ndarray] = None
    #: matriz 2x3 de la foto original a la enderezada
    M: Optional[np.ndarray] = None
    geom: dict = field(default_factory=dict)
    ms: float = 0.0
    #: ni OK ni NG seguro: algo cae a ±margen de su límite (ver
    #: `gf_receta.dudoso`); la decide una persona.  `ok` es False.
    revisar: bool = False

    @property
    def veredicto(self) -> str:
        return "OK" if self.ok else ("REVISAR" if self.revisar else "NG")

    @property
    def ng(self) -> list:
        return [h for h in self.hallazgos if not h["ok"] and not h.get("dudoso")]

    @property
    def dudosos(self) -> list:
        return [h for h in self.hallazgos if h.get("dudoso")]

    def resumen(self) -> str:
        if self.ok:
            tol = len(self.hallazgos)
            return "OK" + (f" ({tol} tolerado{'s' if tol != 1 else ''})" if tol else "")
        if self.revisar:
            return "REVISAR: " + "; ".join(h["motivo"] for h in self.dudosos)
        return "NG: " + "; ".join(h["motivo"] for h in self.ng)


def _runs(v: np.ndarray) -> list[tuple[int, int]]:
    """Tramos [a, b) donde v es verdadero."""
    v = np.r_[False, v.astype(bool), False]
    d = np.diff(v.astype(np.int8))
    a = np.flatnonzero(d == 1)
    b = np.flatnonzero(d == -1)
    return list(zip(a.tolist(), b.tolist()))


def _feret_px(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 1.0
    hull = cv2.convexHull(pts.astype(np.int32)).reshape(-1, 2).astype(np.float32)
    d = hull[:, None, :] - hull[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max()) + 1.0


class InspectorGF:
    #: umbrales de la superficie (razón contra el fondo del pad)
    UMBRAL_L = 0.13
    UMBRAL_C = 0.16

    def __init__(self, receta: dict, modelo: str, ia=None):
        self.receta = receta
        self.nombre_modelo = modelo
        self.m = receta["modelos"][modelo]
        #: detector entrenado (gf_ia.DetectorIA); None = el de la receta, si trae
        self.ia = ia

    # ── 1. ubicar y enderezar ────────────────────────────────────────────
    @staticmethod
    def _metal(img: np.ndarray) -> tuple[np.ndarray, float]:
        r = cv2.GaussianBlur(img[..., 2], (0, 0), 0.8)
        thr, _ = cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(np.clip(thr, 90, 200))
        met = (r > thr).astype(np.uint8)
        # fuera las líneas horizontales finas (el canto de la tablilla brilla
        # como metal y se confundiría con el borde de los pads)
        met = cv2.morphologyEx(met, cv2.MORPH_OPEN, np.ones((7, 1), np.uint8))
        return met > 0, thr

    def _angulo(self, metal: np.ndarray) -> Optional[float]:
        H, W = metal.shape
        sub = metal[int(H * 0.3):]
        cols = np.flatnonzero(sub.sum(0) > 0.08 * sub.shape[0])
        if len(cols) < 20:
            return None
        ys = np.array([sub.shape[0] - 1 - np.argmax(sub[::-1, c]) for c in cols], np.float64)
        xs = cols.astype(np.float64)
        ok = np.ones(len(xs), bool)
        for _ in range(4):
            a, b = np.polyfit(xs[ok], ys[ok], 1)
            res = np.abs(ys - (a * xs + b))
            nuevo = res < max(2.0, 2.5 * np.median(res[ok]) + 0.5)
            if nuevo.sum() < 10 or (nuevo == ok).all():
                break
            ok = nuevo
        return math.degrees(math.atan(a))

    def _pads_en_franja(self, metal, y_b, s_mm_guess):
        """Pads en la franja de abajo: [(x0, x1)] en px."""
        y0 = int(y_b - 1.0 * s_mm_guess)
        y1 = int(y_b - 0.2 * s_mm_guess)
        y0 = max(0, y0)
        franja = metal[y0:max(y0 + 1, y1)]
        frac = franja.mean(0)
        for corte in (0.5, 0.35, 0.65):
            runs = [r for r in _runs(frac > corte) if r[1] - r[0] >= 3]
            if len(runs) == self.m["n_pads"]:
                return runs
        return runs

    # ── todo ─────────────────────────────────────────────────────────────
    def inspeccionar(self, img: np.ndarray) -> Resultado:
        t0 = time.perf_counter()
        m = self.m
        n = m["n_pads"]
        H, W = img.shape[:2]
        metal, thr = self._metal(img)

        ang = self._angulo(metal)
        if ang is None:
            return self._no_ubicada(img, "no se ven pads", t0)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        if abs(ang) > 0.02:
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
            metal, thr = self._metal(img)
        else:
            M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)

        # fila del borde inferior de los pads
        filas = metal.sum(1)
        llenas = np.flatnonzero(filas > 0.3 * filas.max())
        if len(llenas) == 0:
            return self._no_ubicada(img, "no se ven pads", t0, M)
        y_b0 = int(llenas.max())
        # escala tentativa con el paso de una fila cerca del borde
        fila = metal[max(0, y_b0 - 12):y_b0 - 3].mean(0) > 0.5
        r0 = [r for r in _runs(fila) if r[1] - r[0] >= 3]
        if len(r0) < 3:
            return self._no_ubicada(img, "no se ven pads", t0, M)
        c0 = np.array([(a + b) / 2 for a, b in r0])
        s_guess = float(np.median(np.diff(c0))) / m["paso_mm"]

        runs = self._pads_en_franja(metal, y_b0, s_guess)
        if len(runs) != n:
            return self._no_ubicada(
                img, f"se ven {len(runs)} pads y el modelo tiene {n}", t0, M)
        cx = np.array([(a + b - 1) / 2 for a, b in runs])
        paso_px = float(np.polyfit(np.arange(n), cx, 1)[0])
        s = paso_px / m["paso_mm"]
        quiebre = set(m.get("quiebre", []))
        dx_q = m.get("quiebre_dx_mm", 0) * s
        ancho_runs = np.array([b - a for a, b in runs], np.float64)

        # borde inferior: tras enderezar es el mismo para todos; la mediana
        # no se deja mover por una mancha o una mordida en la orilla
        yb_i = np.zeros(n)
        yt_i = np.zeros(n)
        a_lo = max(0, y_b0 - int(0.6 * s))
        for i in range(n):
            xa, xb = int(cx[i] - ancho_runs[i] / 4), int(cx[i] + ancho_runs[i] / 4) + 1
            col = metal[a_lo:min(H, y_b0 + int(0.4 * s)), xa:xb].mean(1)
            ab = np.flatnonzero(col > 0.5)
            yb_i[i] = a_lo + ab.max() + 1 if len(ab) else y_b0 + 1
            q = dx_q if i in quiebre else 0.0
            xa2, xb2 = int(cx[i] + q - ancho_runs[i] / 4), int(cx[i] + q + ancho_runs[i] / 4) + 1
            ye = yb_i[i] - GR.largo_pad(m, i) * s
            a0, a1 = int(max(0, ye - 0.6 * s)), int(min(H, ye + 0.6 * s))
            arr = np.flatnonzero(metal[a0:a1, xa2:xb2].mean(1) > 0.5)
            yt_i[i] = a0 + arr.min() if len(arr) else ye
        y_base = float(np.median(yb_i))
        largos_med = (y_base - yt_i) / s
        for i in range(n):
            esp = GR.largo_pad(m, i)
            if abs(largos_med[i] - esp) > 0.45:
                return self._no_ubicada(
                    img, f"el pad {i} mide {largos_med[i]:.1f} mm y el modelo dice "
                         f"{esp:.1f} mm (¿otro modelo?)", t0, M)
        es_largo = np.array([i in m["largos"] for i in range(n)])
        yb = np.full(n, y_base)
        yt = np.zeros(n)
        for clase in (True, False):
            sel = es_largo == clase
            if sel.any():
                yt[sel] = y_base - float(np.median(y_base - yt_i[sel]))

        # orillas izquierda y derecha: mediana sobre TODO el tramo recto
        # (un peel off o un nick ocupan una parte; la mediana no los ve)
        def orillas(i, y_de, y_a, x_c):
            r0 = int(max(0, x_c - 0.5 * paso_px))
            r1 = int(min(W, x_c + 0.5 * paso_px))
            ys_ = np.arange(int(y_a), int(y_de))
            if len(ys_) < 3:
                return x_c - ancho_runs[i] / 2, x_c + ancho_runs[i] / 2
            sub = metal[ys_][:, r0:r1]
            tiene = sub.any(1)
            if tiene.sum() < 3:
                return x_c - ancho_runs[i] / 2, x_c + ancho_runs[i] / 2
            sub = sub[tiene]
            izq = np.argmax(sub, 1)
            der = sub.shape[1] - np.argmax(sub[:, ::-1], 1)
            return r0 + float(np.median(izq)) - 0.5, r0 + float(np.median(der)) - 0.5

        segs = []          # por pad: [(y_abajo, y_arriba, x0, x1)]
        for i in range(n):
            if i in quiebre:
                ya = yb[i] - m["quiebre_y0_mm"] * s
                yq = yb[i] - m["quiebre_y1_mm"] * s
                l0, l1 = orillas(i, yb[i] - 0.1 * s, ya + 0.1 * s, cx[i])
                u0, u1 = orillas(i, yq - 0.1 * s, yt[i] + 0.1 * s, cx[i] + dx_q)
                segs.append([(yb[i], ya, l0, l1), (yq, yt[i], u0, u1)])
            else:
                l0, l1 = orillas(i, yb[i] - 0.1 * s, yt[i] + 0.1 * s, cx[i])
                segs.append([(yb[i], yt[i], l0, l1)])
        runs = [(int(round(sg[0][2] + 0.5)), int(round(sg[0][3] + 0.5))) for sg in segs]

        # ── 3. contornos y zonas esperados ──────────────────────────────
        E = np.zeros((H, W), np.int16)
        Zb = np.zeros((H, W), bool)
        polys = []
        filas_i = np.arange(H)[:, None]
        for i in range(n):
            if i in quiebre:
                (b0, ya, x0, x1), (yq, t0_, u0, u1) = segs[i]
                pts = [(x0, b0), (x1, b0), (x1, ya), (u1, yq), (u1, t0_),
                       (u0, t0_), (u0, yq), (x0, ya)]
            else:
                (b0, t0_, x0, x1), = segs[i]
                pts = [(x0, b0), (x1, b0), (x1, t0_), (x0, t0_)]
            p = np.array(pts, np.float32)
            polys.append(p)
            cv2.fillPoly(E, [np.round(p).astype(np.int32)], i + 1)
            sel = E == i + 1
            Zb |= sel & (filas_i >= yb[i] - m["bonding_mm"] * s)
            if i in m["largos"]:
                Zb |= sel & (filas_i <= yb[i] - m["largo_pad_mm"] * s)

        geom = {"polys": polys, "yb": yb, "yt": yt, "cx": cx, "runs": runs,
                "Zb": Zb, "E": E, "thr": thr}
        hall: list[dict] = []
        ys_idx = np.arange(H)

        def zona_de(mask_comp: np.ndarray, i: int) -> str:
            tot = mask_comp.sum()
            if tot == 0:
                return "non_bonding"
            return "bonding" if (mask_comp & Zb).sum() >= 0.15 * tot else "non_bonding"

        Eb = E > 0
        # agujeros interiores del metal (lo rodeado de metal por todos lados)
        relleno = (~metal).astype(np.uint8)
        ff = np.zeros((H + 2, W + 2), np.uint8)
        for x in range(0, W, max(1, W // 50)):
            for y in (0, H - 1):
                if relleno[y, x] == 1:
                    cv2.floodFill(relleno, ff, (x, y), 2)
        huecos = relleno == 1

        k = s / ESCALA_REF
        self._k = k
        f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0 * k)
        B, G, R = f[..., 0], f[..., 1], f[..., 2]

        # ── 4a. nick: lo que le falta a la orilla, fila por fila ────────
        # cobertura 0..1 de oro por pixel (por el rojo: máscara -> 0, oro -> 1)
        k5 = np.ones((_kpx(5, k), _kpx(5, k)), np.uint8)
        interior = cv2.erode(Eb.astype(np.uint8), k5) > 0
        hueco_entre = (~metal) & (filas_i > yt.max() + 0.2 * s) & (filas_i < y_base - 0.2 * s)
        r_mask = float(np.median(R[hueco_entre])) if hueco_entre.any() else 60.0
        g_mask = float(np.median(G[hueco_entre])) if hueco_entre.any() else 80.0
        nick_mask = np.zeros((H, W), bool)
        for i in range(n):
            sel_i = interior & (E == i + 1)
            r_oro = float(np.median(R[sel_i])) if sel_i.any() else 200.0
            if r_oro - r_mask < 30:
                continue
            for (ylo, yhi, x0, x1) in segs[i]:
                ya_, yb_ = int(np.ceil(yhi)) + _kpx(3, k), int(np.floor(ylo)) - _kpx(3, k)
                if yb_ - ya_ < 6 * k:
                    continue
                medio = (x0 + x1) / 2
                for lado in ("izq", "der"):
                    if lado == "izq":
                        cs = np.arange(int(np.floor(x0)) - 1, int(medio))
                        borde = int(round(x0 + 1.5 * k))
                    else:
                        cs = np.arange(int(medio), int(np.ceil(x1)) + 2)
                        borde = int(round(x1 - 1.5 * k))
                    cs = cs[(cs >= 0) & (cs < W)]
                    bloque = R[ya_:yb_, :][:, cs]
                    cov = np.clip((bloque - r_mask) / (r_oro - r_mask), 0, 1)
                    # lo que falta dentro del contorno esperado
                    dentro = ((cs >= x0) & (cs <= x1)).astype(np.float32)
                    falta = ((1 - cov) * dentro).sum(1)
                    base = float(np.median(falta))
                    exceso = falta - base
                    orilla = np.clip((R[ya_:yb_, borde] - r_mask) / (r_oro - r_mask), 0, 1)
                    filas_n = (exceso > 1.0 * k) & (orilla < 0.7)
                    for (fa, fb) in _runs(filas_n):
                        if fb - fa < 2 * k:
                            continue
                        prof_px = float(exceso[fa:fb].max())
                        if prof_px < 1.8 * k:
                            continue
                        y0n, y1n = ya_ + fa, ya_ + fb
                        # ¿se ve máscara (nick) o algo oscuro (material)?
                        xe0 = int(x0) if lado == "izq" else int(x1 - prof_px)
                        zona_px = (slice(y0n, y1n), slice(max(0, xe0), int(xe0 + max(2, prof_px))))
                        # la máscara conserva su verde; lo oscuro (basura,
                        # mancha) lo pierde y lo juzga la superficie
                        if float(G[zona_px].mean()) < 0.6 * g_mask:
                            continue
                        comp = np.zeros((H, W), bool)
                        comp[zona_px] = True
                        nick_mask |= cv2.dilate(comp.astype(np.uint8), k5) > 0
                        largo = (y1n - y0n)
                        hall.append({"tipo": "nick", "pad": i, "zona": zona_de(comp, i),
                                     "largo_mm": largo / s, "prof_mm": prof_px / s,
                                     "pct_lado": 100 * largo / s / GR.largo_pad(m, i),
                                     "pct_prof": 100 * prof_px / s / m["ancho_pad_mm"],
                                     "bbox": (int(xe0), int(y0n), int(max(2, prof_px)),
                                              int(largo))})
        extra_oscuro = np.zeros((H, W), bool)

        # ── 4b. peel off ────────────────────────────────────────────────
        k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (_kpx(3, k), _kpx(3, k)))
        cerca = cv2.dilate(Eb.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_RECT,
                                                     (int(0.7 * s) | 1, _kpx(3, k)))) > 0
        fuera = metal & ~(cv2.dilate(Eb.astype(np.uint8), k3) > 0) & cerca
        # el cobre de la máscara levantada se pega al pad y lo "ensancha":
        # se separa por color (más rojo que el oro), en la orilla del pad
        gr_oro = float(np.median((G / (R + 1e-3))[interior])) if interior.any() else 0.6
        orilla_anillo = cerca & ~(cv2.erode(Eb.astype(np.uint8), k5) > 0)
        cobre_px = (R > r_mask + 0.45 * (float(np.median(R[interior])) - r_mask)) \
            & (G / (R + 1e-3) < 0.8 * gr_oro) & orilla_anillo
        fuera |= cobre_px
        fuera &= (ys_idx[:, None] < yb.max() - 2 * k) & (ys_idx[:, None] > yt.min())
        fuera = cv2.morphologyEx(fuera.astype(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((_kpx(2, k), _kpx(2, k)), np.uint8))
        nc, lab, st, cen = cv2.connectedComponentsWithStats(fuera, 8)
        for kc in range(1, nc):
            x, y, w, h, a = st[kc]
            if a < 10 * k * k:
                continue
            i = int(np.argmin(np.abs(cx - cen[kc][0])))
            comp = lab == kc
            zb = (comp & (ys_idx[:, None] >= yb[i] - m["bonding_mm"] * s)).sum() >= 0.15 * a
            if i in m["largos"]:
                zb = zb or (comp & (ys_idx[:, None] <= yb[i] - m["largo_pad_mm"] * s)).sum() >= 0.15 * a
            hall.append({"tipo": "peel_off", "pad": i,
                         "zona": "bonding" if zb else "non_bonding",
                         "largo_mm": h / s, "ancho_mm": (w + 1) / s,
                         "bbox": (int(x - 3), int(y), int(w + 6), int(h))})

        # ── 4c. la cinta ────────────────────────────────────────────────
        info_k = self._kapton(f, metal, E, runs, yb, yt, cx, paso_px, s)
        geom["kapton"] = info_k
        hall_k = info_k.pop("hallazgos")

        # ── 4d. superficie ──────────────────────────────────────────────
        # el oro que quedó sin cinta tiene otro color que el resto: sin esto
        # sale como cobre, rayón o punto blanco.  Ya es NG por la cinta; su
        # superficie no se juzga (solo en los pads donde falta la cinta: el
        # níquel expuesto también sube el azul)
        excluir = nick_mask.copy()
        sin_cinta = info_k.get("pads_sin_cinta", [])
        if sin_cinta:
            bb = f[..., 0] / (f.sum(-1) + 1)
            dentro = E > 0
            b_oro = float(np.median(bb[dentro])) if dentro.any() else 0.0
            en = np.isin(E, [p + 1 for p in sin_cinta])
            libre = en & (bb > 1.4 * b_oro)
            k_l = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.15 * s) | 1,) * 2)
            libre = (cv2.dilate(libre.astype(np.uint8), k_l) > 0) & en
            excluir |= libre
        hall += self._superficie(f, E, Zb, metal, huecos & ~excluir, extra_oscuro & ~excluir,
                                 runs, yb, yt, s, zona_de, excluir)
        ia = self.ia if self.ia is not None else GIA.detector_de(self.receta)
        if ia is not None:
            dets = ia.detectar(img, s, luz=self.receta.get("luz_desde", "arriba_izquierda"))
            hall += GIA.fusionar(hall, dets, E, Zb, excluir, s, self.receta, m,
                                 lambda i: GR.area_non_bonding_mm2(m, i))
        hall += hall_k

        # ── 5. juzgar ───────────────────────────────────────────────────
        Minv = cv2.invertAffineTransform(M)
        for h in hall:
            h["ok"], h["motivo"] = GR.evaluar(h, self.receta)
            GR.aplicar_duda(h, self.receta, GR.dudoso(h, self.receta))
            if "bbox" in h:
                x, y, w, hh = h["bbox"]
                p = Minv @ np.array([x + w / 2, y + hh / 2, 1.0])
                h["cx_px"], h["cy_px"] = float(p[0]), float(p[1])
        ok, revisar = veredicto_de(hall)
        return Resultado(ok=ok, hallazgos=hall, ubicada=True, px_por_mm=s, angulo=ang,
                         img=img, M=M, geom=geom, ms=1000 * (time.perf_counter() - t0),
                         revisar=revisar)

    # ── superficie ───────────────────────────────────────────────────────
    def _superficie(self, f, E, Zb, metal, huecos, extra_oscuro, runs, yb, yt, s, zona_de,
                    excluir=None):
        m = self.m
        n = m["n_pads"]
        H, W = E.shape
        ks = getattr(self, "_k", 1.0)          # escala contra la de referencia
        P = cv2.erode((E > 0).astype(np.uint8), np.ones((3, 3), np.uint8),
                      iterations=_kpx(2, ks)) > 0
        if excluir is not None:
            P &= ~excluir
        Y = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]

        # fondo: mediana por fila de cada pad, normalizada por su ganancia
        rm = np.full((n, H, 3), np.nan, np.float32)
        gan = np.zeros((n, 3), np.float32)
        for i in range(n):
            sel = P & (E == i + 1)
            if sel.sum() < 20:
                continue
            gan[i] = np.median(f[sel], 0)
            ys, xs = np.nonzero(sel)
            for y in np.unique(ys):
                xx = xs[ys == y]
                if len(xx) >= 3:
                    rm[i, y] = np.median(f[y, xx], 0)
        rel = rm / (gan[:, None, :] + 1e-6)
        cuenta = np.sum(~np.isnan(rel[..., 0]), 0)
        prof = np.full((H, 3), np.nan, np.float32)
        ok_rows = cuenta >= min(5, n)
        with np.errstate(all="ignore"):
            prof[ok_rows] = np.nanmedian(rel[:, ok_rows], 0)
        filas_ok = np.flatnonzero(ok_rows)
        if len(filas_ok) == 0:
            return []
        # filas solo de pads largos: su fondo sale de esos mismos pads (un
        # brillo de la cinta a esa altura solo lo ven ellos; copiar la fila
        # común más cercana lo pierde y la punta sale "más clara que su
        # fondo").  La mediana por fila de cada pad ya ignora un defecto de
        # menos de medio pad; se suaviza a lo alto contra uno más grande.
        pocos = ~ok_rows & (cuenta >= 2)
        if pocos.any():
            with np.errstate(all="ignore"):
                prof[pocos] = np.nanmedian(rel[:, pocos], 0)
            filas_p = np.flatnonzero(pocos)
            v = max(3, int(0.15 * s)) | 1
            suave = prof[filas_p].copy()
            for j in range(len(filas_p)):
                cerca = np.abs(filas_p - filas_p[j]) <= v // 2
                suave[j] = np.median(prof[filas_p[cerca]], 0)
            prof[filas_p] = suave
        filas_def = np.flatnonzero(ok_rows | pocos)
        for y in range(H):
            if not (ok_rows[y] or pocos[y]):
                prof[y] = prof[filas_def[np.argmin(np.abs(filas_def - y))]]
        bg = np.zeros_like(f)
        for i in range(n):
            sel = E == i + 1
            if not sel.any():
                continue
            ys, xs = np.nonzero(sel)
            fila = prof[ys] * gan[i]
            # perfil por columna: la orilla del pad y el cepillado del oro
            # cambian de columna en columna, no de fila en fila
            # (se cuenta desde la orilla izquierda de cada fila, para que los
            # pads con quiebre no mezclen la parte de abajo con la de arriba)
            razon = f[ys, xs] / (fila + 1e-3)
            izq = np.full(H, W, np.int64)
            np.minimum.at(izq, ys, xs)
            rel = xs - izq[ys]
            # los pads con quiebre: la parte de arriba y la de abajo aparte
            if i in self.m.get("quiebre", []):
                y_mid = yb[i] - 0.5 * (self.m["quiebre_y0_mm"] + self.m["quiebre_y1_mm"]) * s
                tramo = (ys < y_mid).astype(np.int64)
            else:
                tramo = np.zeros_like(ys)
            clave = tramo * 10000 + rel
            # lo excluido (oro sin cinta, nicks) no entra al perfil
            vale = ~excluir[ys, xs] if excluir is not None else np.ones(len(ys), bool)
            col = {}
            for x in np.unique(clave):
                k = (clave == x) & vale
                col[x] = np.median(razon[k], 0) if k.sum() >= 8 else np.ones(3, np.float32)
            colv = np.stack([col[x] for x in clave.tolist()]) if len(clave) else np.ones((0, 3))
            bg[ys, xs] = fila * colv
        bgY = 0.114 * bg[..., 0] + 0.587 * bg[..., 1] + 0.299 * bg[..., 2]
        dentro = (E > 0) & (bgY > 1)
        Lr = np.ones((H, W), np.float32)
        Lr[dentro] = Y[dentro] / bgY[dentro]
        d = np.ones_like(f)
        d[dentro] = f[dentro] / (bg[dentro] + 1e-3)
        c = d / (Lr[..., None] + 1e-6)

        sL = np.abs(Lr - 1)
        sC = np.maximum(np.maximum(np.abs(c[..., 2] - 1), np.abs(c[..., 1] - 1)),
                        0.5 * np.abs(c[..., 0] - 1))
        anom = ((sL > self.UMBRAL_L) | (sC > self.UMBRAL_C)) & P
        anom |= (huecos & (E > 0)) | extra_oscuro
        anom = cv2.morphologyEx(anom.astype(np.uint8), cv2.MORPH_OPEN,
                                np.ones((_kpx(2, ks), _kpx(2, ks)), np.uint8)) > 0
        # se juntan los pedazos de una misma mancha (una mancha difusa sale
        # en varios trozos al umbralizarla) pero solo dentro del mismo pad
        grupos = np.zeros((H, W), np.int32)
        k_g = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.2 * s) | 1,) * 2)
        sig = 0
        for i in range(n):
            en_pad = anom & (E == i + 1)
            if not en_pad.any():
                continue
            g = (cv2.dilate(en_pad.astype(np.uint8), k_g) > 0) & (E == i + 1)
            nci, labi = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
            grupos[labi > 0] = labi[labi > 0] + sig
            sig += nci - 1
        nc, lab = sig + 1, grupos
        out = []
        luz = self.receta.get("luz_desde", "arriba_izquierda")
        dir_luz = {"arriba_izquierda": (1, 1), "arriba_derecha": (-1, 1),
                   "abajo_izquierda": (1, -1), "abajo_derecha": (-1, -1),
                   "arriba": (0, 1), "abajo": (0, -1), "izquierda": (1, 0),
                   "derecha": (-1, 0)}.get(luz)
        for kk in range(1, nc):
            comp = (lab == kk) & anom
            a = int(comp.sum())
            if a < 6 * ks * ks:
                continue
            ys, xs = np.nonzero(comp)
            i = int(np.bincount(E[comp]).argmax()) - 1
            if i < 0:
                continue
            pts = np.stack([xs, ys], 1)
            diam = _feret_px(pts) / s
            (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(pts.astype(np.float32))
            largo = (max(rw, rh) + 1)
            ancho = a / largo
            lr = Lr[comp]
            brill = lr > 1 + self.UMBRAL_L * 0.6
            osc = lr < 1 - self.UMBRAL_L * 0.6
            fb, fo = brill.mean(), osc.mean()
            cb = float(np.median(c[..., 0][comp]))
            cg = float(np.median(c[..., 1][comp]))
            cr = float(np.median(c[..., 2][comp]))
            lmed = float(np.median(lr))
            lmin = float(np.percentile(lr, 5))
            niquel = cb > 1.3 and 0.5 < lmed < 1.02
            cobre = cr > 1.12 and cg < 0.93 and lmed > 0.45
            alargado = largo / max(ancho, 1.0) >= 3.5 and largo / s >= 0.2
            h = {"pad": i, "zona": zona_de(comp, i),
                 "bbox": (int(xs.min()), int(ys.min()),
                          int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))}
            lmax = float(np.percentile(lr, 95))
            doble = (min(fb, fo) >= 0.08 and lmin < 0.88 and lmax > 1.12)
            if doble and not alargado and not (niquel or cobre) and lmin > 0.45:
                vb = np.array([xs[brill].mean() - xs[osc].mean(),
                               ys[brill].mean() - ys[osc].mean()])
                if dir_luz is None:
                    proy = 0.0
                else:
                    u = np.array(dir_luz, np.float64)
                    proy = float(vb @ u / (np.linalg.norm(vb) * np.linalg.norm(u) + 1e-6))
                if proy > 0.3:
                    tipo = "dent"
                elif proy < -0.3:
                    tipo = "nodulo"
                else:
                    tipo = self._mas_estricto(("dent", "nodulo"), h["zona"], diam)
                    h["nota"] = "dent o nódulo (la luz no lo distingue): regla más estricta"
                h.update(tipo=tipo, diam_mm=diam)
            elif alargado:
                # una franja de 1-2 px pegada a la orilla y a lo largo del pad
                # es la orilla mal modelada, no un rayón
                bw, bh = h["bbox"][2], h["bbox"][3]
                toca = (cv2.dilate(comp.astype(np.uint8),
                                   np.ones((_kpx(5, ks), _kpx(5, ks)), np.uint8)) > 0) & ~P & (E > 0)
                if min(bw, bh) <= 3 * ks and max(bw, bh) >= 4 * min(bw, bh) and toca.any() \
                        and lmin > 0.8:
                    continue
                # un rayón fino se emborrona: su color se mira en sus pixeles
                # más marcados, no en la mediana
                nucleo = sL[comp] >= np.percentile(sL[comp], 60)
                crn = float(np.median(c[..., 2][comp][nucleo]))
                cgn = float(np.median(c[..., 1][comp][nucleo]))
                cbn = float(np.median(c[..., 0][comp][nucleo]))
                # (sin exposición el color queda en 1.00 +- 0.01; el cobre lo
                # sube a >= 1.10 en rojo y lo baja a <= 0.91 en verde; el
                # níquel sube el azul a >= 1.6)
                expuesto = (niquel or cobre or (crn > 1.06 and cgn < 0.95)
                            or (cbn > 1.25 and float(np.median(lr[nucleo])) < 1.02))
                h.update(tipo="rayon", largo_mm=largo / s, ancho_mm=ancho / s,
                         expuesto=bool(expuesto),
                         pct_area=100 * (a / s ** 2) / GR.area_non_bonding_mm2(self.m, i))
            elif lmed > 1.06 and fb > 0.4:
                h.update(tipo="punto_blanco", diam_mm=diam)
            elif lmin < 0.5 and not (niquel or cobre):
                h.update(tipo="material_extrano", diam_mm=diam)
            elif niquel or cobre:
                h.update(tipo="cobre_expuesto", diam_mm=diam,
                         material="ni" if niquel else "cu")
            elif lmed < 0.97:
                h.update(tipo="oxidacion", diam_mm=diam)
            else:
                h.update(tipo="punto_blanco" if lmed >= 1 else "oxidacion", diam_mm=diam)
            out.append(h)
        return out

    def _mas_estricto(self, tipos, zona, diam) -> str:
        peor, peor_ok = tipos[0], True
        for t in tipos:
            ok, _ = GR.evaluar({"tipo": t, "zona": zona, "diam_mm": diam}, self.receta)
            if not ok and peor_ok:
                peor, peor_ok = t, ok
        return peor

    # ── la cinta ─────────────────────────────────────────────────────────
    def _ref_mascara(self, b, metal, yb, runs, s) -> np.ndarray:
        """Píxeles de máscara limpia para saber de qué color es sin cinta.

        Una franja de la tablilla justo encima de la cinta y de los pads de
        prueba, sobre el ancho de la tira.  No la orilla de arriba de la foto:
        con la cámara real ahí suele estar la mesa, no la tablilla, y entonces
        la máscara entera parecía "cubierta" y salía Kapton sobre los pads de
        prueba en tablillas buenas.
        """
        m = self.m
        H, W = metal.shape
        x0, x1 = max(0, runs[0][0]), min(W, runs[-1][1])
        alto = max([m.get("kapton_top_mm", 0.0)]
                   + [p[1] + p[3] for p in m.get("pads_prueba", [])])
        yb_m = float(np.median(yb))
        # la mesa (abajo de la tablilla): una franja de ese color no es máscara
        b_mesa = float(np.median(b[H - 3:H, x0:x1])) if x1 > x0 else -1.0

        def franja(ya_mm, yb_mm):
            y0, y1 = max(0, int(yb_m - yb_mm * s)), min(H, int(yb_m - ya_mm * s))
            if y1 - y0 < 2 or x1 - x0 < 2:
                return np.empty(0)
            c = b[y0:y1, x0:x1][~metal[y0:y1, x0:x1]]
            # fuera de la tablilla (girada, o que acaba ahí) se ve la mesa
            return c[np.abs(c - b_mesa) > 0.025]

        candidatas = []
        if alto > 0:
            # arriba de donde llega una cinta que se pasa de los pads de prueba
            candidatas.append(franja(alto + 1.0, alto + 1.6))
            # pegada a ellos (si la tablilla termina poco más arriba)
            candidatas.append(franja(alto + 0.5, alto + 0.75))
        # la orilla de arriba de la foto, como antes, si no hay franja
        sup = slice(0, max(3, int(0.1 * s)))
        candidatas.append(b[sup][~metal[sup]])
        validas = [c for c in candidatas if c.size >= 50]
        return validas[0] if validas else np.empty(0)

    def _kapton(self, f, metal, E, runs, yb, yt, cx, paso_px, s) -> dict:
        m = self.m
        n = m["n_pads"]
        H, W = metal.shape
        tot = f.sum(-1) + 1
        b = f[..., 0] / tot
        out: list[dict] = []
        info: dict = {"hallazgos": out}

        ref = self._ref_mascara(b, metal, yb, runs, s)
        b_mask = float(np.median(ref)) if ref.size else 0.22
        thr = 0.70 * b_mask
        cub = b < thr
        info["b_mascara"] = b_mask

        y_lo = int(np.median(yb) - 0.2 * s)
        gaps = []
        xs_gap = []
        x_prev_end = runs[0][0] - int(0.45 * s)
        for j in range(n + 1):
            xa = (runs[j - 1][1] + 3) if j > 0 else x_prev_end
            xb_ = (runs[j][0] - 3) if j < n else runs[n - 1][1] + int(0.45 * s)
            xa, xb_ = max(0, xa), min(W, xb_)
            if j in range(1, n) and m.get("quiebre"):
                pass
            gaps.append((xa, xb_))
        # falta de cinta entre pads (y a los lados)
        faltan = []
        y_top_gap = np.full(n + 1, np.nan)
        for j, (xa, xb_) in enumerate(gaps):
            if xb_ - xa < 2:
                continue
            vecinos = [k for k in (j - 1, j) if 0 <= k < n]
            y_hi = int(max(yt[k] for k in vecinos) + 0.25 * s)
            # en pads con quiebre el hueco se corre: mira solo la parte de abajo
            if any(k in m.get("quiebre", []) for k in vecinos):
                y_hi = int(np.median(yb) - m["quiebre_y0_mm"] * s + 0.15 * s)
            zona = cub[y_hi:y_lo, xa:xb_]
            nm = ~metal[y_hi:y_lo, xa:xb_]
            if nm.sum() < 10:
                continue
            frac_desc = 1 - zona[nm].mean()
            if frac_desc > 0.2:
                faltan.append(j)
            # borde de arriba de la cinta en este hueco
            colfrac = cub[:y_lo, xa:xb_].mean(1)
            arriba = y_lo - 1
            while arriba > 0 and colfrac[arriba] > 0.5:
                arriba -= 1
            y_top_gap[j] = arriba + 1
        if faltan:
            pads_f = sorted({k for j in faltan for k in (j - 1, j) if 0 <= k < n})
            grupos = []
            for p in pads_f:
                if grupos and p == grupos[-1][1] + 1:
                    grupos[-1][1] = p
                else:
                    grupos.append([p, p])
            info["pads_sin_cinta"] = pads_f
            txt = ", ".join(f"{a}" if a == bb else f"{a}-{bb}" for a, bb in grupos)
            xa = gaps[faltan[0]][0]
            xb_ = gaps[faltan[-1]][1]
            out.append({"tipo": "kapton_faltante", "zona": "tablilla", "pads": txt,
                        "bbox": (int(xa), int(np.min(yt)), int(xb_ - xa), int(y_lo - np.min(yt)))})

        # traslape: cinta sobre el final de cada pad
        tras = []
        for i in range(n):
            vals = [y_top_gap[j] for j in (i, i + 1) if not math.isnan(y_top_gap[j])
                    and j not in faltan]
            if not vals:
                continue
            tras.append(((yt[i] - max(vals)) / s, i))
        if tras:
            v, i = min(tras)
            info["traslape_mm"] = v
            info["traslape_pad"] = i
            info["y_cinta"] = float(np.nanmedian(y_top_gap))
            if v < float(self.receta["kapton"].get("traslape_min_mm", 1.5)):
                out.append({"tipo": "kapton_traslape", "zona": "tablilla", "traslape_mm": v,
                            "pads": str(i),
                            "bbox": (int(cx[i] - paso_px / 2), int(yt[i] - 0.3 * s),
                                     int(paso_px), int(0.6 * s))})

        # pads de prueba tapados
        tapados = []
        for (xi, y0, w, h) in m.get("pads_prueba", []):
            px = cx[0] + xi * paso_px
            yb_m = float(np.median(yb))
            x0, x1 = int(px - (w / 2 + 0.2) * s), int(px + (w / 2 + 0.2) * s)
            ya, yb2 = int(yb_m - (y0 + h + 0.2) * s), int(yb_m - (y0 - 0.2) * s)
            ix0, ix1 = int(px - (w / 2 + 0.06) * s), int(px + (w / 2 + 0.06) * s)
            iya, iyb = int(yb_m - (y0 + h + 0.06) * s), int(yb_m - (y0 - 0.06) * s)
            if x0 < 0 or ya < 0 or x1 > W:
                continue
            anillo = np.zeros((H, W), bool)
            anillo[ya:yb2, x0:x1] = True
            anillo[iya:iyb, ix0:ix1] = False
            anillo &= ~metal
            if anillo.sum() and cub[anillo].mean() > 0.5:
                tapados.append((xi, (x0, ya, x1 - x0, yb2 - ya)))
        if tapados:
            out.append({"tipo": "kapton_cubre_pad", "zona": "tablilla",
                        "pads": ", ".join(f"x={xi:g}" for xi, _ in tapados),
                        "bbox": tapados[0][1]})

        # cinta fuera del borde de la tablilla
        y_borde = float(np.median(yb) + m["gap_borde_mm"] * s)
        abajo = slice(H - 3, H)
        b_mesa = float(np.median(b[abajo, runs[0][0]:runs[-1][1]]))
        info["b_mesa"] = b_mesa
        xa, xb_ = runs[0][0], runs[-1][1]
        y0 = int(y_borde + 0.12 * s)
        filas = (b[y0:H - 3, xa:xb_] < 0.7 * b_mesa).mean(1)
        sobre = 0.0
        for k, fr in enumerate(filas):
            if fr > 0.5:
                sobre = (y0 + k + 1 - y_borde) / s
            else:
                break
        info["sobresale_mm"] = sobre
        lim = float(self.receta["kapton"].get("sobresale_borde_max_mm", 0.0))
        if sobre > lim:
            out.append({"tipo": "kapton_borde", "zona": "tablilla", "sobresale_mm": sobre,
                        "bbox": (int(xa), int(y_borde), int(xb_ - xa), int(sobre * s + 2))})
        return info

    # ── sin ubicar ───────────────────────────────────────────────────────
    def _no_ubicada(self, img, detalle, t0, M=None) -> Resultado:
        h = {"tipo": "no_ubicada", "zona": "tablilla", "detalle": detalle}
        h["ok"], h["motivo"] = GR.evaluar(h, self.receta)
        return Resultado(ok=False, hallazgos=[h], ubicada=False, img=img, M=M,
                         ms=1000 * (time.perf_counter() - t0))


# ── dibujar ──────────────────────────────────────────────────────────────────
ROJO = (60, 60, 235)
VERDE = (90, 200, 90)
AMARILLO = (40, 200, 240)
NARANJA = (0, 140, 255)
CIAN = (230, 210, 60)


def dibujar(res: Resultado, zonas: bool = True) -> np.ndarray:
    """La foto enderezada con zonas, contornos, hallazgos y escala."""
    img = res.img.copy()
    g = res.geom
    if res.ubicada and zonas:
        capa = img.copy()
        E, Zb = g["E"], g["Zb"]
        capa[Zb] = (0.55 * capa[Zb] + 0.45 * np.array([40, 40, 230])).astype(np.uint8)
        nb = (E > 0) & ~Zb
        capa[nb] = (0.7 * capa[nb] + 0.3 * np.array([80, 210, 80])).astype(np.uint8)
        img = cv2.addWeighted(capa, 0.6, img, 0.4, 0)
        for p in g["polys"]:
            cv2.polylines(img, [np.round(p).astype(np.int32)], True, (235, 235, 235), 1,
                          cv2.LINE_AA)
        k = g.get("kapton", {})
        if "y_cinta" in k:
            y = int(k["y_cinta"])
            cv2.line(img, (0, y), (img.shape[1], y), CIAN, 1, cv2.LINE_AA)
    s = res.px_por_mm or 0
    for h in res.hallazgos:
        if "bbox" not in h:
            continue
        x, y, w, hh = h["bbox"]
        col = NARANJA if h.get("dudoso") else (ROJO if not h["ok"] else AMARILLO)
        pad = 6
        cv2.rectangle(img, (x - pad, y - pad), (x + w + pad, y + hh + pad), col, 2)
        etq = GR.DEFECTOS.get(h["tipo"], h["tipo"]).split(" ")[0]
        med = GR.medida_principal(h)
        if med is not None:
            etq += f" {med:.2f}mm"
        cv2.putText(img, etq, (x - pad, max(14, y - pad - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, col, 1, cv2.LINE_AA)
    if s:
        H = img.shape[0]
        cv2.line(img, (10, H - 10), (10 + int(s), H - 10), (255, 255, 255), 3)
        cv2.putText(img, "1 mm", (14 + int(s), H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def lupa(res: Resultado, h: dict, lado: int = 160) -> Optional[np.ndarray]:
    """Recorte ampliado alrededor de un hallazgo (la "lupa" de la pantalla)."""
    if res.img is None or "bbox" not in h:
        return None
    x, y, w, hh = h["bbox"]
    s = res.px_por_mm or 40
    r = int(max(w, hh) / 2 + 0.4 * s)
    cx, cy = x + w // 2, y + hh // 2
    H, W = res.img.shape[:2]
    x0, x1 = max(0, cx - r), min(W, cx + r)
    y0, y1 = max(0, cy - r), min(H, cy + r)
    rec = res.img[y0:y1, x0:x1]
    if rec.size == 0:
        return None
    return cv2.resize(rec, (lado, int(lado * rec.shape[0] / max(1, rec.shape[1]))),
                      interpolation=cv2.INTER_NEAREST)
