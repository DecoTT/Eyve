"""
IC en cinta, sintéticos: para medir Polaridad con máscara y los sellos.

Una cinta de 12 mm vista desde arriba con cámara mono (como la de una
revisadora de carretes): la orilla con los agujeros de arrastre, los pockets
con su IC, la cinta cubierta transparente y sus dos franjas de sello (una
entre los agujeros y el pocket, otra abajo del pocket).

La cara del IC lleva lo que lleva una real, todo inventado:

  - el punto de pin 1: una mancha que cambia de forma, tamaño, brillo y
    posición de pieza en pieza (por eso no sirve solo);
  - un logo (un dibujo, no texto);
  - el número de parte, que NO es de ningún cliente (`XQ7041A`);
  - el date code y el lote, que cambian de pieza en pieza.

De pieza en pieza también cambia lo que cambia en una línea: el láser marca
más o menos fuerte, el texto cae unos píxeles corrido, la pieza baila en el
pocket y gira unos grados, la cinta llega un poco movida, la luz y el foco.

Casos (`caso`):
    "bueno"       la pieza, con la rotación que se pida (0/90/180/270)
    "otro_pn"     mismo fabricante (mismo logo), otro número de parte
    "otra_marca"  otro logo y otro número de parte
    "abajo"       la pieza de cabeza: la cara de abajo, sin marcar
    "vacio"       pocket vacío
    "otro_lote"   la misma pieza, serigrafía de otro año (otra letra y tamaño)

Fallas del sello (`sello=`): "hueco" (tramo sin sellar con brillo, la cinta
cubierta se levanta) y "tenue" (tramo sin sellar sin brillo, la más difícil).

Lo que NO es: no es física de la cinta ni del láser.  Es una escena sintética
honesta; lo que se mida aquí no sustituye a cinta real.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

#: px por mm de la escena
MM = 30.0
W, H = 640, 480
#: la cinta: arriba y abajo (px), agujeros y pockets
CINTA_Y0 = 60
CINTA_ANCHO = 12.0 * MM
AGUJERO_Y = CINTA_Y0 + 1.75 * MM
AGUJERO_R = 0.75 * MM
AGUJERO_PASO = 4.0 * MM
POCKET_Y = AGUJERO_Y + 5.5 * MM
POCKET_LADO = 5.4 * MM
POCKET_PASO = 8.0 * MM
#: las dos franjas de sello (centro y ancho, px)
SELLO_A_Y = AGUJERO_Y + 1.85 * MM
SELLO_B_Y = POCKET_Y + POCKET_LADO / 2 + 1.0 * MM
SELLO_ANCHO = 0.55 * MM
#: el cuerpo del IC (largo x ancho, px) y sus patas
CUERPO = (int(4.6 * MM), int(4.0 * MM))
PATA = (int(0.35 * MM), int(0.45 * MM))

PN_BUENO = "XQ7041A"
PN_OTRO = "XQ7014B"
PN_OTRA_MARCA = "TM2209"

CASOS = ("bueno", "otro_pn", "otra_marca", "abajo", "vacio", "otro_lote")


@dataclass
class Escena:
    img: np.ndarray
    #: caja del IC (con patas) en el cuadro, o la del pocket si está vacío
    caja: tuple
    pocket: tuple
    caso: str
    rot: int
    #: tramos de sello malo: (franja "A" o "B", x0, x1, tipo)
    sello_malo: list = field(default_factory=list)


class CintaIC:
    def __init__(self, seed: int = 0, ruido: float = 3.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.ruido = float(ruido)

    # ── la cara del IC ─────────────────────────────────────────────────────
    def _logo(self, z, cx, cy, r, marca, s, col):
        if marca == 0:          # triángulo dentro de un anillo
            cv2.circle(z, (cx, cy), r, col, max(2, s * 2), cv2.LINE_AA)
            p = np.array([[cx, cy - int(r * 0.62)], [cx - int(r * 0.55), cy + int(r * 0.38)],
                          [cx + int(r * 0.55), cy + int(r * 0.38)]], np.int32)
            cv2.fillPoly(z, [p], col, cv2.LINE_AA)
        else:                   # otra marca: un rombo partido
            p = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], np.int32)
            cv2.polylines(z, [p], True, col, max(2, s * 2), cv2.LINE_AA)
            cv2.line(z, (cx - r, cy), (cx + r, cy), col, max(2, s * 2), cv2.LINE_AA)

    def cara(self, caso: str = "bueno") -> np.ndarray:
        """El cuerpo del IC visto de frente, gris float 0..1, orientación 0."""
        rng = self.rng
        cw, ch = CUERPO
        F = 4                                  # se dibuja a 4x y se reduce: orilla suave
        cuerpo = 0.20 + 0.015 * rng.standard_normal()
        z = np.zeros((ch * F, cw * F), np.uint8)   # putText de OpenCV 5 pide 8 bits
        if caso == "abajo":
            # la cara de abajo: el pad expuesto, sin marcar
            img = np.full((ch, cw), cuerpo, np.float32)
            pad = (int(cw * 0.22), int(ch * 0.2), int(cw * 0.78), int(ch * 0.8))
            img[pad[1]:pad[3], pad[0]:pad[2]] = 0.62 + 0.05 * rng.standard_normal()
            return self._textura(img, rng)
        marca = 1 if caso == "otra_marca" else 0
        pn = {"otro_pn": PN_OTRO, "otra_marca": PN_OTRA_MARCA}.get(caso, PN_BUENO)
        lote = caso == "otro_lote"
        fuente = cv2.FONT_HERSHEY_DUPLEX if lote else cv2.FONT_HERSHEY_SIMPLEX
        # dentro de un lote el láser marca casi del mismo tamaño (~1 %); entre lotes
        # cambia la letra y el tamaño (otro_lote)
        esc = (0.62 if lote else 0.56) * F * (1 + 0.012 * rng.standard_normal())
        grueso = int(rng.integers(4, 7))
        d = lambda: int(rng.normal(0, 1.2) * F)        # el texto cae corrido
        # logo
        self._logo(z, int(cw * F * 0.66) + d(), int(ch * F * 0.27) + d(),
                   int(ch * F * 0.14), marca, grueso // 2, 255)
        # número de parte, centrado
        (tw, th), _ = cv2.getTextSize(pn, fuente, esc, grueso)
        cv2.putText(z, pn, ((cw * F - tw) // 2 + d(), int(ch * F * 0.62) + d()),
                    fuente, esc, 255, grueso, cv2.LINE_AA)
        # date code (AASS) y lote: cambian siempre
        dc = f"{rng.integers(20, 27)}{rng.integers(1, 53):02d} {''.join(rng.choice(list('ABCDEFGHJKLMNPRSTUVWXYZ23456789'), 3))}"
        e2 = esc * 0.82
        (tw, th), _ = cv2.getTextSize(dc, fuente, e2, grueso)
        cv2.putText(z, dc, ((cw * F - tw) // 2 + d() + int(rng.integers(-8, 9)) * F,
                            int(ch * F * 0.86) + d()), fuente, e2, 255, grueso, cv2.LINE_AA)
        tinta = cv2.resize(z, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        # el láser no marca parejo
        fuerza = rng.uniform(0.75, 1.15)
        grano = cv2.GaussianBlur(rng.random((ch, cw)).astype(np.float32), (0, 0), 0.8)
        tinta *= fuerza * (0.75 + 0.5 * grano)
        img = cuerpo + 0.42 * tinta
        # el punto de pin 1: una mancha que cambia mucho
        mz = np.zeros((ch * F, cw * F), np.uint8)
        px = int(cw * F * rng.uniform(0.09, 0.24))
        py = int(ch * F * rng.uniform(0.14, 0.34))
        r = int(F * rng.uniform(3.0, 8.0))
        for _ in range(int(rng.integers(1, 4))):
            ax = (max(F, int(r * rng.uniform(0.6, 1.3))), max(F, int(r * rng.uniform(0.6, 1.3))))
            off = (px + int(rng.normal(0, r * 0.35)), py + int(rng.normal(0, r * 0.35)))
            cv2.ellipse(mz, off, ax, float(rng.uniform(0, 180)), 0, 360, 255, -1, cv2.LINE_AA)
        mancha = cv2.resize(mz, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        # hundido u opaco: más oscuro o más claro que el cuerpo, según el molde
        tono = rng.choice([-1.0, 1.0], p=[0.35, 0.65]) * rng.uniform(0.06, 0.20)
        img = img + tono * mancha
        return self._textura(img, rng)

    @staticmethod
    def _textura(img, rng):
        h, w = img.shape
        t = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 1.5)
        return np.clip(img + 0.012 * t, 0, 1)

    def pieza(self, caso: str = "bueno", rot: int = 0) -> np.ndarray:
        """Cuerpo + patas, RGBA-ish: (gris, alfa), rotada 0/90/180/270."""
        cw, ch = CUERPO
        pl, pa = PATA
        g = np.zeros((ch + 2 * pl, cw), np.float32)
        a = np.zeros_like(g)
        g[pl:pl + ch] = self.cara(caso)
        a[pl:pl + ch] = 1.0
        # 4 patas arriba y 4 abajo (gull-wing), metal claro
        n = 4
        for i in range(n):
            x = int(cw * (0.14 + 0.72 * i / (n - 1))) - pa // 2
            for y0 in (0, pl + ch):
                g[y0:y0 + pl, x:x + pa] = 0.72 + 0.04 * self.rng.standard_normal()
                a[y0:y0 + pl, x:x + pa] = 1.0
        k = (rot // 90) % 4
        # rot = cuánto giró la pieza en el sentido del reloj, vista desde arriba
        return np.rot90(g, -k).copy(), np.rot90(a, -k).copy()

    # ── la cinta ───────────────────────────────────────────────────────────
    def escena(self, caso: str = "bueno", rot: int = 0,
               sello: Optional[str] = None, franja: str = "A",
               vecinos: bool = True) -> Escena:
        rng = self.rng
        img = np.full((H, W), 0.30, np.float32)                    # la mesa
        dy = rng.normal(0, 2.0)
        dx = rng.normal(0, 6.0)
        y0 = CINTA_Y0 + dy
        img[int(y0):int(y0 + CINTA_ANCHO)] = 0.10                 # cinta negra
        # agujeros de arrastre: se ve la luz de abajo
        fase = dx % AGUJERO_PASO
        for k in range(-1, int(W / AGUJERO_PASO) + 2):
            cx = fase + k * AGUJERO_PASO
            cv2.circle(img, (int(round(cx * 4)), int(round((AGUJERO_Y + dy) * 4))),
                       int(AGUJERO_R * 4), 0.92, -1, cv2.LINE_AA, shift=2)
        # pockets: el del centro y sus vecinos
        cxp = W / 2 + dx
        cyp = POCKET_Y + dy
        pockets = [cxp + k * POCKET_PASO for k in (-1, 0, 1)]
        for px in pockets:
            x0, x1 = int(px - POCKET_LADO / 2), int(px + POCKET_LADO / 2)
            y0p, y1p = int(cyp - POCKET_LADO / 2), int(cyp + POCKET_LADO / 2)
            img[max(0, y0p):y1p, max(0, x0):min(W, x1)] = 0.06
            cv2.rectangle(img, (x0, y0p), (x1, y1p), 0.16, 2)
        caja = None
        for k, px in enumerate(pockets):
            c, r = (caso, rot) if k == 1 else (("bueno", 0) if vecinos else ("vacio", 0))
            if c == "vacio":
                if k == 1:
                    caja = (int(cxp - POCKET_LADO / 2), int(cyp - POCKET_LADO / 2),
                            int(cxp + POCKET_LADO / 2), int(cyp + POCKET_LADO / 2))
                continue
            g, a = self.pieza(c, r)
            # la pieza baila en el pocket y gira unos grados
            ang = rng.normal(0, 1.8)
            ox, oy = rng.normal(0, 3.0), rng.normal(0, 3.0)
            h, w = g.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            M[0, 2] += px + ox - w / 2
            M[1, 2] += cyp + oy - h / 2
            gw = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR)
            aw = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
            img = img * (1 - aw) + gw * aw
            if k == 1:
                ys, xs = np.nonzero(aw > 0.5)
                caja = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        # la cinta cubierta: un velo y sus dos franjas de sello
        img = img * 0.94 + 0.04
        malo = []
        for nombre, yc in (("A", SELLO_A_Y + dy), ("B", SELLO_B_Y + dy)):
            band = np.zeros((H, W), np.float32)
            y1, y2 = int(yc - SELLO_ANCHO / 2), int(yc + SELLO_ANCHO / 2)
            band[y1:y2] = 1.0
            # el fierro de sellar deja marcas: rayitas a lo ancho
            xs = np.arange(W, dtype=np.float32)
            marcas = 0.55 + 0.45 * (np.sin((xs + dx) * 2 * np.pi / 9.0) > 0.2)
            band *= marcas[None, :]
            if sello and nombre == franja:
                largo = int(rng.uniform(35, 90) if sello == "hueco" else rng.uniform(120, 260))
                xa = int(rng.uniform(40, W - 40 - largo))
                band[:, xa:xa + largo] = 0.0
                if sello == "hueco":
                    # la cinta levantada brilla, en manchas
                    brillo = np.zeros((H, W), np.float32)
                    for _ in range(int(rng.integers(2, 5))):
                        cv2.ellipse(brillo, (int(xa + rng.uniform(0.2, 0.8) * largo), int(yc + rng.normal(0, 3))),
                                    (int(largo * rng.uniform(0.15, 0.4)), int(SELLO_ANCHO * rng.uniform(0.5, 1.2))),
                                    0, 0, 360, 1.0, -1, cv2.LINE_AA)
                    img = img + 0.45 * cv2.GaussianBlur(brillo, (0, 0), 2.0)
                malo.append((nombre, xa, xa + largo, sello))
            img = img + 0.16 * cv2.GaussianBlur(band, (0, 0), 0.8)
        # la cámara: luz desigual, foco, ruido
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        vin = 1.0 - 0.18 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 2
        img = img * vin * rng.uniform(0.9, 1.1) + rng.normal(0, 0.01)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 0.9))
        img = img * 255 + rng.normal(0, self.ruido, img.shape)
        g8 = np.clip(img, 0, 255).astype(np.uint8)
        return Escena(cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR), caja,
                      (int(cxp - POCKET_LADO / 2), int(cyp - POCKET_LADO / 2),
                       int(cxp + POCKET_LADO / 2), int(cyp + POCKET_LADO / 2)),
                      caso, rot, malo)


def recorte(img: np.ndarray, caja, margen: int = 4, jitter: float = 0.0,
            rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """El recorte que daría el detector: la caja, con margen y algo de error."""
    x1, y1, x2, y2 = caja
    if jitter and rng is not None:
        x1, y1, x2, y2 = (int(round(v + rng.normal(0, jitter))) for v in (x1, y1, x2, y2))
    h, w = img.shape[:2]
    x1, y1 = max(0, x1 - margen), max(0, y1 - margen)
    x2, y2 = min(w, x2 + margen), min(h, y2 + margen)
    return img[y1:y2, x1:x2].copy()
