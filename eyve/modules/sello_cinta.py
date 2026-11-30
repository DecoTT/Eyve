"""
Sellos de la cinta: las dos franjas donde la cinta cubierta va pegada.

Una revisadora de carretes mira, además de la pieza, que la cinta cubierta
esté sellada a lo largo: una franja entre los agujeros de arrastre y el
pocket, y otra del otro lado del pocket.  Un hueco, un tramo sin sellar o un
brillo donde debe haber sello (la cinta se levantó) es NO OK.

Dónde va cada franja
────────────────────
Se amarra a los AGUJEROS DE ARRASTRE, no a la pieza: la pieza baila dentro
del pocket y el sello es de la cinta.  Los agujeros tienen paso fijo (4 mm
en toda cinta EIA-481) y mucho contraste, así que en cada cuadro dan la
línea de la cinta, su giro y la escala (px por mm sale del paso).  Una franja
se guarda en mm desde la línea de los agujeros, a lo ancho, y su largo.

La segunda franja sale de DUPLICAR la primera: se refleja respecto del eje
del pocket, que también sale del estándar (3.5 mm del agujero en cinta de
8 mm, 5.5 en 12, 7.5 en 16, 11.5 en 24).

Qué es "bueno"
──────────────
No hay umbral a mano.  Se aprende de cuadros buenos: el perfil del sello a
lo ancho de la franja y qué tanto varía a lo largo.  Las marcas del fierro
de sellar se repiten cada pocos px y se promedian a lo largo antes de medir.
Un tramo es malo cuando, a lo ancho, la mayoría de la franja se sale de lo
aprendido por más de `tolerancia` desviaciones, y eso sigue por lo menos
`largo_min` mm.  Lo aprendido se revisa y se aprueba como la máscara; sin
aprobar no juzga.

Si en un cuadro no se ven los agujeros, no se juzga y se dice (mejor no
decir nada que marcar un cuadro entero).
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from eyve.modules.base import InspectionModule, ModuleVerdict
from eyve.modules.mascara import APROBADA, POR_APROBAR, RECHAZADA, SIN_APRENDER

#: paso de los agujeros de arrastre, mm (EIA-481, todas las anchuras)
PASO_MM = 4.0
#: del centro del agujero al eje del pocket, mm, por ancho de cinta
EJE_POCKET_MM = {8: 3.5, 12: 5.5, 16: 7.5, 24: 11.5}

HUECO = "hueco / sin sellar"
BLANCO = "blanco en el sello"


@dataclass
class Franja:
    nombre: str
    #: centro a lo ancho, mm desde la línea de los agujeros (hacia el pocket +)
    v_mm: float
    #: ancho de la franja, mm
    ancho_mm: float = 0.6
    #: tramo a lo largo, mm, desde el centro del cuadro (None = todo lo visible)
    largo_mm: Optional[float] = None

    def to_dict(self) -> dict:
        return dict(nombre=self.nombre, v_mm=self.v_mm, ancho_mm=self.ancho_mm,
                    largo_mm=self.largo_mm)

    @classmethod
    def from_dict(cls, d) -> "Franja":
        return cls(str(d["nombre"]), float(d["v_mm"]), float(d.get("ancho_mm", 0.6)),
                   None if d.get("largo_mm") is None else float(d["largo_mm"]))


@dataclass
class Linea:
    """La línea de los agujeros en un cuadro."""
    p0: np.ndarray          # un punto de la línea (px)
    d: np.ndarray           # dirección a lo largo (unitaria)
    n: np.ndarray           # normal, hacia el pocket
    paso: float             # px entre agujeros
    centros: np.ndarray

    @property
    def mm(self) -> float:
        """px por mm."""
        return self.paso / PASO_MM


@dataclass
class Tramo:
    franja: str
    tipo: str
    #: en px del cuadro: los cuatro vértices del tramo
    poli: np.ndarray
    largo_mm: float


# ── los agujeros ───────────────────────────────────────────────────────────
def buscar_agujeros(frame: np.ndarray, claros: Optional[bool] = None,
                    pocket_abajo: Optional[bool] = None) -> Optional[Linea]:
    """
    La fila de agujeros de arrastre: círculos del mismo tamaño, en línea y a
    paso parejo.  `claros`: True si se ven claros (luz por detrás), False si
    oscuros, None prueba los dos.
    """
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    for pol in ([claros] if claros is not None else [True, False]):
        src = g if pol else 255 - g
        _, b = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, et, st, cen = cv2.connectedComponentsWithStats(b, 8)
        cand = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 30 or w < 5 or h < 5 or abs(w - h) > 0.25 * max(w, h):
                continue
            if x == 0 or y == 0 or x + w >= g.shape[1] or y + h >= g.shape[0]:
                continue                     # cortado por la orilla: centro malo
            # un círculo da 1; un cuadrado (las patas de los IC, que también
            # van en fila y a paso parejo) da 1.27
            circ = a / (math.pi * (max(w, h) / 2.0) ** 2)
            if not 0.7 <= circ <= 1.1:
                continue
            cand.append((cen[i], math.sqrt(a / math.pi)))
        if len(cand) < 2:
            continue
        # el grupo más grande de círculos del mismo radio y en la misma línea
        mejor = None
        for c0, r0 in cand:
            igual = [(c, r) for c, r in cand if abs(r - r0) < 0.2 * r0]
            if len(igual) < 2:
                continue
            en = np.array([c for c, _ in igual], np.float32)
            # se va quitando el que más se sale: un brillo redondo en el sello
            # (cinta levantada) torcía la línea y se perdían los agujeros
            while len(en) >= 2:
                vx, vy, x0, y0 = cv2.fitLine(en, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                dist = np.abs((en[:, 0] - x0) * vy - (en[:, 1] - y0) * vx)
                if dist.max() < 0.5 * r0:
                    break
                en = np.delete(en, int(np.argmax(dist)), axis=0)
            # los agujeros son los círculos grandes de la escena: a igual fila,
            # gana el radio
            if len(en) >= 2 and (mejor is None or len(en) * r0 > len(mejor[0]) * mejor[1]):
                mejor = (en, r0)
        if mejor is None:
            continue
        pts, r0 = mejor
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy], np.float64)
        if d[0] < 0:
            d = -d
        u = np.sort((pts - [x0, y0]) @ d)
        pasos = np.diff(u)
        if not len(pasos):
            continue
        paso = float(np.median(pasos))
        # pasos dobles (un agujero tapado) cuentan como dos
        k = np.maximum(1, np.round(pasos / paso))
        paso = float(np.median(pasos / k))
        if paso < 2.5 * r0:
            continue
        nrm = np.array([-d[1], d[0]])
        if pocket_abajo is None:
            # la cinta queda del lado donde hay más cuadro
            centro = np.array([g.shape[1] / 2.0, g.shape[0] / 2.0])
            if (centro - [x0, y0]) @ nrm < 0:
                nrm = -nrm
        elif (nrm[1] > 0) != bool(pocket_abajo):
            nrm = -nrm
        return Linea(np.array([x0, y0], np.float64), d, nrm, paso, pts)
    return None


# ── el motor ───────────────────────────────────────────────────────────────
class SelloCinta:
    def __init__(self, ancho_cinta: int = 12) -> None:
        self.ancho_cinta = int(ancho_cinta)
        self.franjas: List[Franja] = []
        #: desviaciones (lo aprendido) para que un punto se salga
        self.tolerancia = 4.0
        #: tramo malo mínimo, mm
        self.largo_min = 0.6
        #: fracción del ancho de la franja que tiene que salirse
        self.fraccion = 0.5
        self.estado = SIN_APRENDER
        self.aprobada_por = ""
        self.aprobada_en = ""
        self._huella_aprobada = ""
        self._claros: Optional[bool] = None
        self._abajo: Optional[bool] = None
        #: por franja: (perfil a lo ancho, desviación a lo ancho)
        self._perfil: dict = {}
        self._tramos: List[Tramo] = []
        self._linea: Optional[Linea] = None
        #: px de franja a lo ancho y a lo largo por mm al rectificar
        self._res = 16.0

    # ── franjas ───────────────────────────────────────────────────────────
    @property
    def eje_pocket_mm(self) -> float:
        return EJE_POCKET_MM.get(self.ancho_cinta, 5.5)

    def poner_franja(self, f: Franja) -> None:
        self.franjas = [x for x in self.franjas if x.nombre != f.nombre] + [f]
        self._perfil.pop(f.nombre, None)
        if self.estado == APROBADA:
            self.estado = POR_APROBAR

    def duplicar(self, nombre: str, nuevo: Optional[str] = None) -> Franja:
        """La misma receta del otro lado del pocket (reflejada en su eje)."""
        f = next(x for x in self.franjas if x.nombre == nombre)
        g = copy.deepcopy(f)
        g.nombre = nuevo or (nombre + " (2)")
        g.v_mm = 2 * self.eje_pocket_mm - f.v_mm
        self.poner_franja(g)
        return g

    def franja_de_caja(self, frame, caja, nombre: str) -> Optional[Franja]:
        """Una franja a partir de un rectángulo dibujado en el cuadro (px)."""
        ln = buscar_agujeros(frame, self._claros, self._abajo)
        if ln is None:
            return None
        x0, y0, x1, y1 = caja
        esq = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64) - ln.p0
        v = esq @ ln.n / ln.mm
        u = esq @ ln.d / ln.mm
        f = Franja(nombre, float((v.min() + v.max()) / 2), float(max(0.2, v.max() - v.min())),
                   float(u.max() - u.min()))
        return f

    # ── rectificar una franja ─────────────────────────────────────────────
    def _rect(self, g, ln: Linea, f: Franja):
        """La franja enderezada: filas = a lo ancho, columnas = a lo largo."""
        h, w = g.shape
        mm = ln.mm
        # a lo largo: lo que cae dentro del cuadro sobre el centro de la franja
        c = ln.p0 + ln.n * f.v_mm * mm
        centro = np.array([w / 2.0, h / 2.0])
        u_c = float((centro - c) @ ln.d) / mm
        if f.largo_mm is None:
            # hasta donde la franja sigue dentro del cuadro (con orilla)
            u0, u1 = -1e9, 1e9
            for k, lado in ((0, w), (1, h)):
                if abs(ln.d[k]) < 1e-6:
                    continue
                a, b = sorted(((8 - c[k]) / (ln.d[k] * mm), (lado - 8 - c[k]) / (ln.d[k] * mm)))
                u0, u1 = max(u0, a), min(u1, b)
            u0 += float((c - ln.p0) @ ln.d) / mm
            u1 += float((c - ln.p0) @ ln.d) / mm
        else:
            u0, u1 = u_c - f.largo_mm / 2, u_c + f.largo_mm / 2
        nu = max(8, int((u1 - u0) * self._res))
        nv = max(4, int(round(f.ancho_mm * self._res)))
        us = np.linspace(u0, u1, nu, dtype=np.float32)
        vs = np.linspace(f.v_mm - f.ancho_mm / 2, f.v_mm + f.ancho_mm / 2, nv, dtype=np.float32)
        U, V = np.meshgrid(us, vs)
        X = (ln.p0[0] + (U * ln.d[0] + V * ln.n[0]) * mm).astype(np.float32)
        Y = (ln.p0[1] + (U * ln.d[1] + V * ln.n[1]) * mm).astype(np.float32)
        r = cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        return r, us, (u0, u1)

    def _suave(self, r):
        """Promedio a lo largo: borra las marcas del fierro de sellar."""
        k = max(3, int(round(0.6 * self._res)) | 1)
        return cv2.blur(r, (k, 1))

    def _prep(self, c, ln: Linea):
        """Gris 0..1, suavizado a la resolución de la franja: sin esto las
        marcas del fierro, muestreadas más ralo, dejaban un batido falso."""
        g = self._gris(c)
        sig = 0.5 * ln.mm / self._res
        return cv2.GaussianBlur(g, (0, 0), sig) if sig > 0.6 else g

    # ── aprender ──────────────────────────────────────────────────────────
    def aprender(self, cuadros) -> List[str]:
        """Devuelve avisos; si no hay ninguno grave queda por aprobar."""
        avisos = []
        self._perfil = {}
        self.estado = SIN_APRENDER
        if not self.franjas:
            return ["no hay franjas: dibuja la primera"]
        lineas = []
        for c in cuadros:
            ln = buscar_agujeros(c, self._claros, self._abajo)
            if ln is not None:
                lineas.append((c, ln))
        if len(lineas) < 3:
            return ["no se ven los agujeros de arrastre en los cuadros"]
        if len(lineas) < len(cuadros):
            avisos.append(f"{len(cuadros) - len(lineas)} cuadro(s) sin agujeros, no se usaron")
        # la polaridad de los agujeros y el lado del pocket, fijos de aquí en adelante
        c0, l0 = lineas[0]
        g0 = cv2.cvtColor(c0, cv2.COLOR_BGR2GRAY) if c0.ndim == 3 else c0
        x, y = (int(v) for v in l0.centros[0])
        self._claros = bool(g0[y, x] > np.median(g0))
        self._abajo = bool(l0.n[1] > 0)
        for f in self.franjas:
            rs = []
            for c, ln in lineas:
                g = self._prep(c, ln)
                r, _, _ = self._rect(g, ln, f)
                rs.append(self._suave(r))
            nc = int(np.median([r.shape[1] for r in rs]))
            rs = np.stack([cv2.resize(r, (nc, r.shape[0]), interpolation=cv2.INTER_LINEAR) for r in rs])
            rs = np.where(rs < 0, np.nan, rs)
            # La cámara no se mueve: lo que la luz le hace a la franja (viñeta,
            # una lámpara de un lado) es igual en cada cuadro, punto por punto.
            # Se aprende como mapa; lo que sube o baja todo el cuadro (el
            # parpadeo) se quita con una ganancia por cuadro.
            gan = np.nanmedian(rs, axis=(1, 2))
            rs = rs / (gan / np.nanmedian(gan))[:, None, None]
            mapa = np.nanmedian(rs, axis=0)
            mapa = np.where(np.isfinite(mapa), mapa, np.nanmedian(mapa, axis=1, keepdims=True))
            res = rs - mapa[None]
            dev = 1.4826 * np.nanmedian(np.abs(res), axis=(0, 2))
            # un piso: en una franja muy pareja, el ruido del sensor manda
            dev = np.maximum(dev, 1.5 / 255)
            self._perfil[f.nombre] = (mapa.astype(np.float32), dev.astype(np.float32))
        self.estado = POR_APROBAR
        # control: los mismos cuadros buenos no deben dar tramos
        malos = sum(bool(self._juzgar(c)) for c, _ in lineas)
        if malos:
            avisos.append(f"{malos} de {len(lineas)} cuadros buenos dan tramo malo: sube la tolerancia o revisa las franjas")
        return avisos

    @staticmethod
    def _gris(c):
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
        return g.astype(np.float32) / 255.0

    # ── juzgar ────────────────────────────────────────────────────────────
    def _juzgar(self, frame) -> List[Tramo]:
        ln = buscar_agujeros(frame, self._claros, self._abajo)
        self._linea = ln
        if ln is None:
            return []
        g = self._prep(frame, ln)
        out = []
        for f in self.franjas:
            if f.nombre not in self._perfil:
                continue
            mapa, dev = self._perfil[f.nombre]
            r, us, _ = self._rect(g, ln, f)
            valido = (r >= 0).all(axis=0)
            r = self._suave(r)
            if r.shape[0] != mapa.shape[0]:
                continue
            if r.shape[1] != mapa.shape[1]:
                mapa = cv2.resize(mapa, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_LINEAR)
            # la ganancia del cuadro, sin dejar que un tramo largo sin sello la mueva
            gan = float(np.clip(np.median(r[:, valido] / np.maximum(mapa[:, valido], 1e-3)), 0.8, 1.25)) if valido.any() else 1.0
            z = (r / gan - mapa) / dev[:, None]
            frac_baja = (z < -self.tolerancia).mean(axis=0)
            frac_alta = (z > self.tolerancia).mean(axis=0)
            for tipo, fr in ((HUECO, frac_baja), (BLANCO, frac_alta)):
                malo = (fr >= self.fraccion) & valido
                out += self._tramos_de(malo, us, f, ln, tipo)
        # un hueco con brillo se ve de los dos modos: se queda el más largo
        return out

    def _tramos_de(self, malo, us, f, ln, tipo):
        out = []
        n = len(malo)
        i = 0
        while i < n:
            if not malo[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and malo[j + 1]:
                j += 1
            largo = float(us[j] - us[i])
            if largo >= self.largo_min:
                mm = ln.mm
                v0, v1 = f.v_mm - f.ancho_mm / 2, f.v_mm + f.ancho_mm / 2
                pts = [ln.p0 + (ln.d * u + ln.n * v) * mm
                       for u, v in ((us[i], v0), (us[j], v0), (us[j], v1), (us[i], v1))]
                out.append(Tramo(f.nombre, tipo, np.array(pts, np.float32), largo))
            i = j + 1
        return out

    def analizar(self, frame) -> List[Tramo]:
        self._tramos = []
        if not self.lista or frame is None or frame.size == 0:
            return []
        self._tramos = self._juzgar(frame)
        return list(self._tramos)

    @property
    def ve_agujeros(self) -> bool:
        return self._linea is not None

    # ── aprobar ───────────────────────────────────────────────────────────
    def huella(self) -> str:
        if not self._perfil:
            return ""
        h = hashlib.sha256()
        h.update(json.dumps([f.to_dict() for f in self.franjas], sort_keys=True).encode())
        h.update(repr((self.ancho_cinta, self._claros, self._abajo)).encode())
        for k in sorted(self._perfil):
            for a in self._perfil[k]:
                h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    def aprobar(self, quien: str = "operador") -> None:
        if not self._perfil or self.estado == SIN_APRENDER:
            raise ValueError("no hay sello aprendido que aprobar")
        if any(f.nombre not in self._perfil for f in self.franjas):
            raise ValueError("hay una franja sin aprender: vuelve a aprender")
        self.estado = APROBADA
        self.aprobada_por = quien
        self.aprobada_en = time.strftime("%Y-%m-%d %H:%M:%S")
        self._huella_aprobada = self.huella()

    def rechazar(self) -> None:
        self.estado = RECHAZADA
        self._huella_aprobada = ""

    @property
    def lista(self) -> bool:
        return self.estado == APROBADA and self._huella_aprobada == self.huella()

    # ── lo que el operador ve ─────────────────────────────────────────────
    def dibujar(self, img, tramos: Optional[List[Tramo]] = None) -> np.ndarray:
        ln = self._linea
        if ln is None:
            return img
        h, w = img.shape[:2]
        for f in self.franjas:
            v0, v1 = f.v_mm - f.ancho_mm / 2, f.v_mm + f.ancho_mm / 2
            L = max(w, h) / ln.mm
            pts = [ln.p0 + (ln.d * u + ln.n * v) * ln.mm for u, v in ((-L, v0), (L, v0), (L, v1), (-L, v1))]
            cv2.polylines(img, [np.array(pts, np.int32)], True, (200, 160, 40), 1, cv2.LINE_AA)
        for t in (self._tramos if tramos is None else tramos):
            cv2.polylines(img, [t.poli.astype(np.int32)], True, (40, 40, 255), 2, cv2.LINE_AA)
        return img

    # ── disco ─────────────────────────────────────────────────────────────
    def config(self) -> dict:
        return dict(ancho_cinta=self.ancho_cinta, tolerancia=self.tolerancia,
                    largo_min=self.largo_min, fraccion=self.fraccion,
                    franjas=[f.to_dict() for f in self.franjas])

    def aplicar(self, cfg: dict) -> None:
        if cfg.get("ancho_cinta") in EJE_POCKET_MM:
            self.ancho_cinta = int(cfg["ancho_cinta"])
        for k in ("tolerancia", "largo_min", "fraccion"):
            if cfg.get(k) is not None:
                setattr(self, k, float(cfg[k]))
        if cfg.get("franjas") is not None:
            self.franjas = [Franja.from_dict(d) for d in cfg["franjas"]]

    def a_bytes(self) -> bytes:
        buf = io.BytesIO()
        arr = {}
        nombres = sorted(self._perfil)
        for i, k in enumerate(nombres):
            arr[f"p{i}"], arr[f"d{i}"] = self._perfil[k]
        np.savez_compressed(buf, **arr, meta=json.dumps(dict(
            nombres=nombres, cfg=self.config(), claros=self._claros, abajo=self._abajo,
            estado=self.estado, por=self.aprobada_por, en=self.aprobada_en,
            huella=self._huella_aprobada)))
        return buf.getvalue()

    @classmethod
    def de_bytes(cls, datos: bytes) -> "SelloCinta":
        d = np.load(io.BytesIO(datos), allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        s = cls()
        s.aplicar(meta.get("cfg") or {})
        s._claros, s._abajo = meta.get("claros"), meta.get("abajo")
        for i, k in enumerate(meta.get("nombres", [])):
            s._perfil[k] = (d[f"p{i}"].astype(np.float32), d[f"d{i}"].astype(np.float32))
        s.estado = meta.get("estado", POR_APROBAR) if s._perfil else SIN_APRENDER
        s.aprobada_por, s.aprobada_en = meta.get("por", ""), meta.get("en", "")
        s._huella_aprobada = meta.get("huella", "")
        if s.estado == APROBADA and s._huella_aprobada != s.huella():
            s.estado = POR_APROBAR
            s._huella_aprobada = ""
        return s


# ── el módulo de producción ────────────────────────────────────────────────
class SealModule(InspectionModule):
    """Sello de la cinta (Eyve Pro): las dos franjas, cuadro por cuadro."""

    name = "Sello de cinta"
    key = "sello"
    pro = True

    def __init__(self) -> None:
        super().__init__()
        self.sello = SelloCinta()
        self.ultimo: List[Tramo] = []

    def process(self, frame: np.ndarray, detections: list,
                annotated: np.ndarray) -> ModuleVerdict:
        if not self.enabled or not self.sello.lista:
            return ModuleVerdict()
        try:
            tramos = self.sello.analizar(frame)
        except Exception:
            return ModuleVerdict()      # nunca tumbar el bucle de producción
        self.ultimo = tramos
        self.sello.dibujar(annotated, tramos)
        if not self.sello.ve_agujeros:
            return ModuleVerdict(ok=True, label="sin agujeros: el sello no se revisa")
        if tramos:
            t = max(tramos, key=lambda x: x.largo_mm)
            return ModuleVerdict(ok=False, label=f"sello: {t.tipo} {t.largo_mm:.1f} mm ({t.franja})",
                                 triggered_by=f"sello {t.franja}", analyzed=1,
                                 details=dict(tramos=len(tramos)))
        return ModuleVerdict(ok=True, label="sello OK", analyzed=1)

    @property
    def estado_texto(self) -> str:
        s = self.sello
        if s.estado == SIN_APRENDER:
            return f"{len(s.franjas)} franja(s), sin aprender"
        if s.lista:
            return f"aprobado por {s.aprobada_por}"
        return "por aprobar"

    def config(self) -> dict:
        d = super().config()
        d.update(self.sello.config())
        return d

    def apply_config(self, cfg: dict) -> None:
        super().apply_config(cfg)
        self.sello.aplicar(cfg)

    def adjuntos(self) -> dict:
        return {"sello.npz": self.sello.a_bytes()} if self.sello._perfil else {}

    def cargar_adjuntos(self, adj: dict) -> None:
        datos = adj.get("sello.npz")
        if datos:
            cfg = self.sello.config()
            self.sello = SelloCinta.de_bytes(datos)
            # la config del YAML manda sobre la que viaja en el archivo
            self.sello.aplicar(cfg)

    def reset(self) -> None:
        self.ultimo = []
