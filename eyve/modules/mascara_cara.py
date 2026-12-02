"""
Máscara de la cara de un IC: polaridad con varias anclas.

El punto de pin 1 de muchos IC es una mancha: cambia de forma, de tamaño, de
brillo y de lugar de pieza en pieza.  Decidir la polaridad solo con él es lo
que dejó pasar un carrete con una pieza al revés.  Aquí la pieza se reconoce
por lo que SÍ es estable, y el punto es un voto más:

    anclas de impresión   el logo y el número de parte (lo impreso que no
                          cambia dentro de una versión de la serigrafía)
    ancla de punto        la mancha de pin 1: se busca en su zona con mucha
                          holgura; si no se ve, no tumba el resultado
    lo demás              neutral: el date code, el lote, lo que sea.  No se
                          marca ni se juzga; queda libre para leerlo después.

Dos respuestas que tienen que coincidir:

  - CUADRANTE: la cara se pone en 0, 90, 180 y 270 y en cada una se buscan
    las anclas donde se aprendieron.  Gana la orientación donde calzan.
  - VECTOR: cada ancla se busca LIBRE en todo el recorte, en sus cuatro
    giros, sin suponer orientación.  De dónde cayeron unas respecto de otras
    sale un ángulo, y de cómo calzó cada una, su giro.

Si las dos dicen lo mismo, se da el veredicto: OK, "al revés" (180°),
"girada 90°".  Si ninguna orientación calza: "no calza con esta pieza" (otra
pieza, la cara de abajo, pocket vacío, otra serigrafía).  Si no coinciden:
"revisar", que tampoco es OK.

Además del parecido, cada ancla de impresión se compara contra su máscara de
tinta con `holgura` en px: la orilla de lo impreso se puede mover eso, ni un
píxel más.  Es lo que separa XQ7041A de XQ7014B, que se parecen mucho.

El flujo es el de la máscara de impresión: aprender de piezas buenas,
revisar lo que aprendió, una persona la aprueba (queda la huella del
contenido) y sin aprobar no juzga.  Una cara puede tener varias versiones
(`CaraSKU`): la serigrafía cambia con los años y con el fabricante; se
compara contra todas las aprobadas, empezando por la que calzó la última vez.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from eyve.modules.mascara import APROBADA, POR_APROBAR, RECHAZADA, SIN_APRENDER

#: tipos de ancla
IMPRESION = "impresion"
PUNTO = "punto"

#: veredictos
OK = "ok"
AL_REVES = "al_reves"
GIRADA_90 = "girada_90"
NO_CALZA = "no_calza"
REVISAR = "revisar"
SIN_MASCARA = "sin_mascara"

#: lo que ve el operador (comillas rectas)
TEXTO = {
    OK: "OK",
    AL_REVES: "al revés (180 grados)",
    GIRADA_90: "girada 90 grados",
    NO_CALZA: "no calza con esta pieza",
    REVISAR: "revisar: cuadrante y vector no coinciden",
    SIN_MASCARA: "sin máscara aprobada",
}

#: parecido mínimo (TM_CCOEFF_NORMED) de un ancla de impresión
_PARECIDO_MIN = 0.55
#: cuánto debajo del peor cuadro bueno puede quedar un ancla sin dejar de calzar
_PARECIDO_MARGEN = 0.25
#: búsqueda alrededor de donde se aprendió el ancla, fracción del lado mayor
_BUSCA = 0.12
#: el ángulo del vector puede apartarse esto del cuadrante (grados)
_ANGULO_TOL = 40.0
#: tinta: fracción de la tinta típica del ancla que ya cuenta como tinta
_TINTA_MIN = 0.45
#: área mínima (px de la cara) de tinta de más o de menos para tumbar un ancla
_AREA_MIN = 10
#: lo que se parece menos que esto a sí mismo de pieza en pieza no es ancla
_ESTABLE_MIN = 0.80
#: banda de la orilla del recorte (fracción del lado) donde no puede haber
#: ancla.  El recorte es la caja de YOLO más 1/10 por lado (~8 % del recorte):
#: lo que cae ahí está fuera de la caja (patas, pared del pocket).  Tampoco
#: la impresión, que va dentro de la cara.
_ORILLA = 0.075
#: ancho/alto de lo que puede ser logo o punto de pin 1
_COMPACTO = (0.6, 1.6)
#: al aprender, las mismas piezas buenas juzgadas con la máscara nueva: menos
#: de esta fracción bien (OK derechas, al revés giradas 180) es una máscara mala
_AUTOPRUEBA_MIN = 0.8
#: parecido mínimo de la peor letra (ventana del alto del ancla)
_LETRA_MIN = 0.60
_LETRA_MARGEN = 0.12


@dataclass
class Ancla:
    nombre: str
    tipo: str
    #: (x0, y0, x1, y1) en px de la cara aprendida
    caja: Tuple[int, int, int, int]
    activa: bool = True

    def __post_init__(self) -> None:
        self.caja = tuple(int(v) for v in self.caja)

    def to_dict(self) -> dict:
        return dict(nombre=self.nombre, tipo=self.tipo, caja=list(self.caja),
                    activa=self.activa)

    @classmethod
    def from_dict(cls, d) -> "Ancla":
        return cls(str(d["nombre"]), str(d["tipo"]),
                   tuple(int(v) for v in d["caja"]), bool(d.get("activa", True)))


@dataclass
class InformeCara:
    piezas: int = 0
    descartadas: int = 0
    tam: Tuple[int, int] = (0, 0)
    #: parecido típico de las piezas usadas con la cara promedio
    parecido: float = 0.0
    avisos: List[str] = field(default_factory=list)
    #: lo que hace que esta máscara NO se deba aprobar así (ver _autoprobar)
    alertas: List[str] = field(default_factory=list)
    #: las mismas piezas buenas juzgadas con la máscara nueva, derechas y giradas
    autoprueba: dict = field(default_factory=dict)


@dataclass
class ResultadoCara:
    veredicto: str = SIN_MASCARA
    #: giro de la pieza en el sentido del reloj (0/90/180/270) según el cuadrante
    giro: Optional[int] = None
    #: según el vector (grados, continuo) y su cuadrante
    angulo: Optional[float] = None
    giro_vector: Optional[int] = None
    #: parecido por ancla en la orientación ganadora
    parecidos: dict = field(default_factory=dict)
    #: tinta de más / de menos por ancla (px)
    fuera: dict = field(default_factory=dict)
    #: parecido de la peor letra por ancla
    letras: dict = field(default_factory=dict)
    punto_visto: Optional[bool] = None
    version: str = ""
    detalle: str = ""

    @property
    def ok(self) -> bool:
        return self.veredicto == OK

    @property
    def texto(self) -> str:
        t = TEXTO.get(self.veredicto, self.veredicto)
        if self.veredicto == GIRADA_90 and self.giro in (90, 270):
            t += " a la " + ("derecha" if self.giro == 90 else "izquierda")
        return t


# ── utilidades ─────────────────────────────────────────────────────────────
def _gris(img) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32) / 255.0


def _deshacer(g: np.ndarray, giro: int) -> np.ndarray:
    """Endereza un recorte de una pieza girada `giro` grados (reloj)."""
    return np.ascontiguousarray(np.rot90(g, (giro // 90) % 4))


def _match(img, tpl):
    th, tw = tpl.shape
    if img.shape[0] < th or img.shape[1] < tw:
        return -1.0, (0, 0)
    r = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return float(mx), loc


def _picos(img, tpl, k: int = 3):
    """Los `k` mejores lugares (puntaje, (x, y)), separados al menos media plantilla."""
    th, tw = tpl.shape
    if img.shape[0] < th or img.shape[1] < tw:
        return []
    r = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    out = []
    for _ in range(k):
        _, mx, _, loc = cv2.minMaxLoc(r)
        if not np.isfinite(mx) or mx <= -1.0:
            break
        out.append((float(mx), loc))
        x, y = loc
        r[max(0, y - th // 2):y + th // 2 + 1, max(0, x - tw // 2):x + tw // 2 + 1] = -2.0
    return out


def _sin(img, quita):
    """La zona que cambia, rellena con el tono de lo demás: no jala."""
    if quita is None or not quita.any():
        return img
    out = img.copy()
    out[quita > 0] = float(np.median(img[quita == 0]))
    return out


def _alinear(ref, g, quita=None):
    """
    Corrimiento + giro chico de g sobre ref (ECC); identidad si no converge.

    `quita`: lo que cambia de pieza en pieza (la mancha de marcado, el date
    code).  Sin quitarlo, la mancha —lo más brillante de la cara— jalaba la
    alineación y la cara promedio salía borrosa (cinta real, 30-nov).
    """
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(cv2.GaussianBlur(_sin(ref, quita), (0, 0), 1.0),
                                    cv2.GaussianBlur(_sin(g, quita), (0, 0), 1.0), W,
                                    cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4),
                                    None, 3)
    except cv2.error:
        sh, _ = cv2.phaseCorrelate(ref, g)
        W[0, 2], W[1, 2] = sh
    # una caja de detector cambia la escala unos %, y la pieza gira unos
    # grados; más que eso no es alinear, es deformar
    if np.abs(W[:, :2] - np.eye(2)).max() > 0.2:
        W = np.eye(2, 3, dtype=np.float32)
        sh, _ = cv2.phaseCorrelate(ref, g)
        W[0, 2], W[1, 2] = sh
    h, w = ref.shape
    return cv2.warpAffine(g, W, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _tinta_parche(p, signo) -> np.ndarray:
    """Tinta 0..1 de un parche, relativa a su propio contraste (láser fuerte o débil)."""
    dev = signo * (p - float(np.median(p)))
    c = max(float(np.percentile(dev, 97)), 0.03)
    return np.clip(dev / c, 0, 1.5).astype(np.float32)


def _mayor(z) -> int:
    """Área de la mancha más grande (8-vecinos) de una máscara 0/1."""
    if not z.any():
        return 0
    n, _, st, _ = cv2.connectedComponentsWithStats(z, 8)
    return int(st[1:, 4].max()) if n > 1 else 0


def _ncc(a, b) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


# ── una versión de la cara ─────────────────────────────────────────────────
class MascaraCara:
    def __init__(self, holgura: float = 2.0, nombre: str = "") -> None:
        self.holgura = float(holgura)
        self.nombre = nombre
        self.estado = SIN_APRENDER
        self.aprobada_por = ""
        self.aprobada_en = ""
        self.creada_en = ""
        self._huella_aprobada = ""
        self.anclas: List[Ancla] = []
        self.informe = InformeCara()
        self._media: Optional[np.ndarray] = None      # cara promedio (gris)
        self._tinta: Optional[np.ndarray] = None      # tinta promedio 0..1
        self._signo = 1.0
        self._umbral: dict = {}                       # nombre -> parecido mínimo
        #: nombre -> área máxima (px) de tinta de más o de menos en piezas buenas
        self._area: dict = {}
        #: nombre -> (plantilla gris, tinta 0..1) de cada ancla, alineada ancla por ancla
        self._anc: dict = {}
        #: nombre -> parecido mínimo de la peor letra
        self._letra: dict = {}
        #: nombre -> qué tanto se repite el ancla de pieza en pieza (al aprender)
        self.estabilidad: dict = {}
        self._punto_nivel = 0.0
        #: lo que cambia de pieza en pieza (mancha de marcado, date code), 0/1
        self._quita: Optional[np.ndarray] = None
        #: lo LLENO que tiene la cara aprendida (un logo relleno), 0/1
        self._lleno_ref: Optional[np.ndarray] = None
        #: la mancha de la pieza que se está juzgando (cae donde quiere)
        self._quita_pieza: Optional[np.ndarray] = None
        #: anclas que se ven igual giradas (un punto redondo): su giro no vota
        self._simetrica: set = set()

    @property
    def tam(self) -> Tuple[int, int]:
        h, w = self._media.shape
        return w, h

    # ── aprender ──────────────────────────────────────────────────────────
    def aprender(self, recortes: Sequence[np.ndarray]) -> InformeCara:
        nombre, holgura = self.nombre, self.holgura
        self.__init__(holgura, nombre)
        inf = self.informe
        orig = [r for r in recortes if r is not None and r.size > 0]
        gs = [_gris(r) for r in orig]
        if len(gs) < 4:
            inf.avisos.append("hacen falta al menos 4 piezas buenas")
            return inf
        w0 = int(np.median([g.shape[1] for g in gs]))
        h0 = int(np.median([g.shape[0] for g in gs]))
        gs = [cv2.resize(g, (w0, h0), interpolation=cv2.INTER_AREA) for g in gs]
        # la referencia es la pieza que más se parece a las demás: si entre las
        # buenas se coló una al revés, no se vuelve la referencia
        sim = np.array([[_ncc(a, b) for b in gs] for a in gs])
        ref = gs[int(np.argmax(np.median(sim, axis=1)))]
        fuera = (~self._interior(ref)).astype(np.uint8)    # la orilla del pocket no cuenta
        al = [_alinear(ref, g, fuera) for g in gs]
        # de qué lado es la impresión (clara u oscura), antes de todo lo demás
        self._signo = self._elegir_signo(np.mean(al, axis=0))
        quita = None
        for _ in range(3):
            media = np.mean(al, axis=0)
            quita = self._variable(al, media)
            al = [_alinear(media, g, quita | fuera) for g in gs]
        self._quita = quita
        pare = np.array([_ncc(media, a) for a in al])
        buenas = pare >= np.median(pare) - max(0.08, 3 * 1.48 * np.median(np.abs(pare - np.median(pare))))
        inf.descartadas = int((~buenas).sum())
        if inf.descartadas:
            inf.avisos.append(f"{inf.descartadas} pieza(s) no se parecen al resto y no se usaron (¿una al revés u otra pieza?)")
        al = [a for a, b in zip(al, buenas) if b]
        orig = [o for o, b in zip(orig, buenas) if b]
        if len(al) < 4:
            inf.avisos.append("las piezas no se parecen entre sí")
            return inf
        media = np.mean(al, axis=0).astype(np.float32)
        self._media = media
        inf.piezas, inf.tam = len(al), (w0, h0)
        inf.parecido = float(np.median(pare[buenas]))
        # tinta: lo que se aparta del cuerpo, del lado de la impresión
        self._signo = self._elegir_signo(media)
        tintas = [self._tinta_de(a) for a in al]
        self._tinta = np.mean(tintas, axis=0).astype(np.float32)
        self.anclas = self._proponer(al, tintas)
        if not any(a.tipo == IMPRESION for a in self.anclas):
            inf.avisos.append("no se encontró impresión estable: marca las anclas a mano")
            return inf
        # Lo que cambia de forma de pieza en pieza no es ancla, aunque esté
        # siempre ahí: la mancha de marcado de algunos IC tapa el centro de
        # todas las piezas, cada vez con otra forma (cinta real, 30-nov).
        self._lleno_ref = cv2.dilate(self._lleno(self._media), np.ones((7, 7), np.uint8))
        self._depurar(al)
        if not self._activas():
            inf.avisos.append("no se encontró impresión estable: marca las anclas a mano")
            return inf
        # Segundo filtro, ya con anclas: una pieza al revés se parece a las
        # buenas por fuera (cuerpo, patas) y a veces pasa el primero; en sus
        # anclas no se parece.  Fuera antes de afinar plantillas y umbrales.
        imp = [a for a in self.anclas if a.tipo == IMPRESION and a.activa]
        sc = np.array([np.mean([self._en_su_lugar(g, a)[0] for a in imp]) for g in al])
        fuera = sc < np.median(sc) - 0.15
        if fuera.any() and (~fuera).sum() >= 4:
            n = int(fuera.sum())
            al = [g for g, f in zip(al, fuera) if not f]
            orig = [o for o, f in zip(orig, fuera) if not f]
            inf.descartadas += n
            inf.piezas = len(al)
            inf.avisos.append(f"{n} pieza(s) no calzan en sus anclas y no se usaron (¿una al revés u otra pieza?)")
            self._media = np.mean(al, axis=0).astype(np.float32)
            self._tinta = np.mean([self._tinta_de(g) for g in al], axis=0).astype(np.float32)
        for a in self.anclas:
            if a.tipo == IMPRESION:
                self._afinar(a, al)
        self._calibrar(al)
        self._autoprobar(orig)
        self.creada_en = time.strftime("%Y-%m-%d %H:%M:%S")
        self.estado = POR_APROBAR
        return inf

    def _autoprobar(self, recortes) -> None:
        """
        Las mismas piezas buenas con las que aprendió, juzgadas con la máscara
        nueva: derechas tienen que salir OK, giradas 180 "al revés" y giradas
        90 "girada".  Si no, la máscara no sirve así, y la ventana de revisar
        lo dice antes de que alguien la apruebe (toma del video 26: con
        recortes movidos salió una máscara cuya propia muestra decía
        "revisar", y se aprobó sin un aviso claro).
        """
        inf = self.informe
        n = len(recortes)
        if not n:
            return
        rot = lambda r, k: np.ascontiguousarray(np.rot90(r, k))
        ok = sum(self.juzgar(r).veredicto == OK for r in recortes)
        rev = sum(self.juzgar(rot(r, 2)).veredicto == AL_REVES for r in recortes)
        gir = sum(self.juzgar(rot(r, -1)).veredicto == GIRADA_90 for r in recortes)
        inf.autoprueba = dict(piezas=n, ok=ok, al_reves=rev, girada=gir)
        minimo = _AUTOPRUEBA_MIN * n
        if ok < minimo:
            inf.alertas.append(f"De las mismas {n} piezas buenas, solo {ok} salen OK.")
        if rev < minimo or gir < minimo:
            inf.alertas.append(f"Las mismas piezas giradas: solo {rev} de {n} salen al revés "
                               f"y {gir} de {n} giradas. Esta máscara no distingue la orientación.")
        if len(self._activas()) < 2:
            inf.alertas.append("Una sola ancla de impresión: con una no se sabe bien hacia dónde "
                               "está la pieza.")
        total = inf.piezas + inf.descartadas
        if inf.descartadas > 0.25 * total:
            inf.alertas.append(f"Se descartaron {inf.descartadas} de {total} piezas: "
                               "¿piezas movidas, mal recortadas o de otro número?")

    def _variable(self, al, media) -> np.ndarray:
        """Lo que cambia de pieza en pieza ya alineadas: no cuenta para nada."""
        dentro = self._interior(media)
        # Cuánto se sale cada pieza de lo que la cara promedio tiene a ±2 px:
        # una letra que tiembla un píxel (o que el láser marcó 1 % más grande)
        # se queda dentro; un date code distinto o la mancha, no.  Con la
        # desviación a secas, el temblor de la orilla del número de parte lo
        # volvía "variable" y se perdía lo que lo distingue de otro (30-nov).
        k = np.ones((5, 5), np.uint8)
        alto, bajo = cv2.dilate(media.astype(np.float32), k), cv2.erode(media.astype(np.float32), k)
        # Cada pieza con el brillo y el contraste de la cara promedio: con la
        # lámpara, una pieza sale más clara que otra, toda la cara "variaba"
        # y la mancha ya no destacaba (cinta real, 1-dic)
        mv = media[dentro].astype(np.float64)

        def igual_luz(a):
            av = a[dentro].astype(np.float64)
            A = np.vstack([av, np.ones_like(av)]).T
            (g, b), *_ = np.linalg.lstsq(A, mv, rcond=None)
            return (a * g + b).astype(np.float32) if g > 0.2 else a
        # La mancha de CADA pieza no cuenta en esa pieza: tapa el número de
        # parte en unas sí y en otras no, y así toda la línea salía "variable"
        # (cinta real, 1-dic).  Cada píxel se mide en las piezas donde no hay
        # mancha; donde casi siempre hay, es zona variable.
        suma = np.zeros(media.shape, np.float32)
        cuenta = np.zeros(media.shape, np.float32)
        for a in al:
            b = igual_luz(a)
            libre = (cv2.dilate(self._lleno(b), np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
            suma += np.maximum(np.maximum(b - alto, bajo - b), 0) * libre
            cuenta += libre
        sale = suma / np.maximum(cuenta, 1)
        tapado = cuenta < 0.5 * len(al)
        sd = cv2.GaussianBlur(sale.astype(np.float32), (0, 0), 1.5)
        umb = max(0.012, 4.0 * float(np.median(sd[dentro])))
        q = (((sd > umb) | tapado) & dentro).astype(np.uint8)
        # lo chico (una orilla de letra que tiembla) no es una zona que cambie
        n, et, st, _ = cv2.connectedComponentsWithStats(q, 8)
        for i in range(1, n):
            if st[i, 4] < 0.004 * q.size:
                q[et == i] = 0
        q = cv2.dilate(q, np.ones((5, 5), np.uint8))
        # La mancha de marcado tiene un centro que sale en todas las piezas (no
        # varía ahí) y una orilla que sí.  Lo LLENO que toca lo que varía es la
        # misma mancha: una letra es un trazo delgado y no sobrevive a abrir
        # con un disco; un logo lleno sí, pero no toca lo que varía.
        dev = media - float(np.median(media[dentro]))
        lado = self._signo * dev
        c = max(float(np.percentile(lado[dentro], 99)), 0.03)
        k = max(5, int(round(0.06 * min(media.shape))) | 1)
        lleno = cv2.morphologyEx(((lado / c) > 0.5).astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, et = cv2.connectedComponents(lleno, connectivity=8)
        for i in range(1, n):
            parte = et == i
            if (q[parte] > 0).any():
                q[cv2.dilate(parte.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 1
        return q

    def _elegir_signo(self, media) -> float:
        """
        +1 si la impresión es clara sobre el cuerpo (IC), -1 si es oscura
        (capacitor electrolítico: letras negras sobre el bote plateado).  Gana
        el lado con más trazos delgados sueltos (letras), no el más extremo:
        en el capacitor lo más extremo eran los reflejos del bote, y las anclas
        salían en los reflejos (videos de 2.0, 1-dic).
        """
        dentro = self._interior(media)
        dev = media - float(np.median(media[dentro]))
        k = max(5, int(round(0.06 * min(media.shape))) | 1)
        disco = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        cuenta = {}
        for s in (1.0, -1.0):
            d = s * dev
            c = max(float(np.percentile(d[dentro], 99)), 0.03)
            z = ((d / c) > 0.35).astype(np.uint8)
            z[~dentro] = 0
            delgado = z & (cv2.morphologyEx(z, cv2.MORPH_OPEN, disco) == 0)
            n, _, st, _ = cv2.connectedComponentsWithStats(delgado.astype(np.uint8), 8)
            cuenta[s] = int(sum(1 for i in range(1, n) if st[i, 4] >= 10))
        return 1.0 if cuenta[1.0] >= cuenta[-1.0] else -1.0

    @staticmethod
    def _interior(g) -> np.ndarray:
        h, w = g.shape
        m = np.zeros((h, w), bool)
        m[int(h * 0.12):int(h * 0.88), int(w * 0.06):int(w * 0.94)] = True
        return m

    def _tinta_de(self, g) -> np.ndarray:
        """Tinta 0..1 del recorte enderezado: relativa a SU propio contraste."""
        dentro = self._interior(g)
        dev = self._signo * (g - float(np.median(g[dentro])))
        # La escala sale de la impresión, no de la mancha de marcado: es lo más
        # brillante de la cara y, con ella, el texto y el punto de pin 1 no
        # llegaban a "tinta" (cinta real, 1-dic)
        ref = dentro
        if self._quita is not None and self._quita.shape == g.shape:
            sin = dentro & (self._quita == 0)
            if sin.sum() > 0.3 * dentro.sum():
                ref = sin
        c = max(float(np.percentile(dev[ref], 98)), 0.03)
        return np.clip(dev / c, 0, 1.5).astype(np.float32)

    def _proponer(self, al, tintas) -> List[Ancla]:
        """Anclas propuestas: lo impreso estable más grande y un logo; el punto."""
        h, w = self._media.shape
        estable = np.mean([t > _TINTA_MIN for t in tintas], axis=0)
        fija = (estable > 0.8).astype(np.uint8)
        # una línea de texto es una ancla: se juntan las letras a lo ancho
        k = max(3, int(round(w * 0.05)))
        # con lo que en promedio es tinta: un trazo fino (el anillo del logo)
        # no sale estable en cada pieza, pero es del logo
        base = fija | (self._tinta > 0.35).astype(np.uint8)
        if self._quita is not None:
            base[self._quita > 0] = 0
        unida = cv2.morphologyEx(base, cv2.MORPH_CLOSE, np.ones((3, k), np.uint8))
        n, et, st, _ = cv2.connectedComponentsWithStats(unida, 8)
        dentro = self._interior(self._media)
        cajas = []
        bx, by = _ORILLA * w, _ORILLA * h
        for i in range(1, n):
            x, y, ww, hh, area = st[i]
            cx, cy = x + ww // 2, y + hh // 2
            if area < 12 or not dentro[cy, cx]:
                continue        # las patas quedan fuera de la cara
            if ww < 0.03 * w and hh < 0.03 * h:
                continue        # el hoyito de pin 1 mide ~7 % del lado
            if x < bx or y < by or x + ww > w - bx or y + hh > h - by:
                # llega a la orilla del recorte: es el pocket (su pared
                # brillante), no la impresión, que va dentro de la cara
                # (toma del video 26: la pared del pocket salió de "logo")
                continue
            cajas.append([x, y, x + ww, y + hh])
        def misma_linea(a, b):
            # Dos pedazos de la MISMA línea de texto que la mancha partió: a la
            # misma altura, del mismo alto, y entre ellos lo que varía.  Sin
            # esto, el número de parte se perdía y un pedazo del date code
            # (los dígitos que no cambiaban) quedaba de "logo" (cinta real, 1-dic)
            if self._quita is None:
                return False
            ha, hb = a[3] - a[1], b[3] - b[1]
            enc = min(a[3], b[3]) - max(a[1], b[1])
            if enc < 0.6 * min(ha, hb) or max(ha, hb) > 1.6 * min(ha, hb):
                return False
            x0, x1 = (a[2], b[0]) if a[2] <= b[0] else (b[2], a[0])
            if x1 <= x0:
                return True
            hueco = self._quita[max(a[1], b[1]):min(a[3], b[3]), x0:x1]
            return hueco.size > 0 and float(hueco.mean()) >= 0.5

        def es_linea(c):
            return (c[2] - c[0]) >= 1.6 * max(1, c[3] - c[1])

        def encimado(a, b):
            ix = min(a[2], b[2]) - max(a[0], b[0])
            iy = min(a[3], b[3]) - max(a[1], b[1])
            menor = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            return max(0, ix) * max(0, iy) / max(1, menor)

        # lo que se encima o casi es una sola cosa (el anillo y el triángulo del logo)
        juntas = True
        while juntas:
            juntas = False
            for i in range(len(cajas)):
                for j in range(i + 1, len(cajas)):
                    a, b = cajas[i], cajas[j]
                    cerca = a[0] <= b[2] + 3 and b[0] <= a[2] + 3 and a[1] <= b[3] + 3 and b[1] <= a[3] + 3
                    if cerca and es_linea(a) != es_linea(b):
                        # una línea de texto y algo compacto (el logo) que
                        # apenas se rozan son dos cosas: juntos, el logo se
                        # tragaba el número de parte (cinta real, 1-dic)
                        cerca = encimado(a, b) >= 0.3
                    if cerca or misma_linea(a, b):
                        cajas[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        del cajas[j]
                        juntas = True
                        break
                if juntas:
                    break
        cand = []
        for x0, y0, x1, y1 in cajas:
            cand.append((int(fija[y0:y1, x0:x1].sum()), (x0, y0, x1, y1), (x1 - x0) / max(y1 - y0, 1)))
        cand.sort(key=lambda c: -c[0])
        anclas, n_txt = [], 0
        # el logo es compacto: una franja alta y angosta no es logo
        logo = next((c for c in cand if _COMPACTO[0] <= c[2] < _COMPACTO[1]), None)
        for c in cand:
            _, caja, asp = c
            p = 4
            caja = (max(0, caja[0] - p), max(0, caja[1] - p), min(w, caja[2] + p), min(h, caja[3] + p))
            if c is logo:
                anclas.append(Ancla("logo", IMPRESION, caja))
            elif asp >= 1.6:
                n_txt += 1
                # la línea más grande es el número de parte; las demás (date
                # code, lote) quedan propuestas pero apagadas: cambian
                anclas.append(Ancla("número de parte" if n_txt == 1 else f"texto {n_txt}",
                                    IMPRESION, caja, activa=(n_txt == 1)))
            else:
                anclas.append(Ancla(f"marca {len(anclas) + 1}", IMPRESION, caja, activa=False))
        p = self._zona_punto(al, fija, [a.caja for a in anclas])
        if p is not None:
            anclas.append(Ancla("punto", PUNTO, p, activa=False))   # apagado: deciden logo y texto
        return anclas

    @staticmethod
    def _separar(anclas: List[Ancla]) -> List[Ancla]:
        """
        Las cajas para DIBUJAR, sin encimarse: el margen de 4 px de cada caja
        hacía que el número de parte entrara en la del logo.  Se recorta la
        más chica, del lado donde se enciman menos.  Solo en la vista: para
        juzgar, ese margen le da contexto al logo (recortado, la simulación de
        Producción bajó de 135 a 125 piezas OK, 1-dic).
        """
        cajas = [list(a.caja) for a in anclas]
        area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
        for i in range(len(cajas)):
            for j in range(i + 1, len(cajas)):
                a, b = cajas[i], cajas[j]
                ix = min(a[2], b[2]) - max(a[0], b[0])
                iy = min(a[3], b[3]) - max(a[1], b[1])
                if ix <= 0 or iy <= 0:
                    continue
                chica, otra = (a, b) if area(a) <= area(b) else (b, a)
                if ix <= iy:
                    if chica[0] < otra[0]:
                        chica[2] = otra[0]
                    else:
                        chica[0] = otra[2]
                else:
                    if chica[1] < otra[1]:
                        chica[3] = otra[1]
                    else:
                        chica[1] = otra[3]
        return [Ancla(a.nombre, a.tipo, tuple(c), a.activa) for a, c in zip(anclas, cajas)]

    def _zona_punto(self, al, fija, cajas=()):
        """La zona donde cae la mancha de pin 1 en las piezas buenas."""
        h, w = self._media.shape
        lejos = cv2.dilate(fija, np.ones((5, 5), np.uint8)) == 0
        # lejos también de lo impreso (logo, número de parte, date code): el
        # punto nunca va encima del texto
        for x0, y0, x1, y1 in cajas:
            lejos[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = False
        lejos &= self._interior(self._media)
        if self._quita is not None:
            lejos &= self._quita == 0      # la mancha de marcado no es el punto
        cs, rs, nivel = [], [], []
        for g in al:
            d = np.abs(cv2.GaussianBlur(g, (0, 0), 1.0) - float(np.median(g[lejos])))
            d[~lejos] = 0
            # sobre el ruido del cuerpo, no sobre lo más fuerte: un punto tenue
            # junto a un date code fuerte se perdía
            dl = d[lejos]
            umb = max(0.03, 5.0 * 1.48 * float(np.median(np.abs(dl - np.median(dl)))))
            z = (d > umb).astype(np.uint8)
            n, et, st, cen = cv2.connectedComponentsWithStats(z, 8)
            # el texto que cambia (date code) son varias letras juntas; el punto
            # es una sola mancha aislada
            ng, eg = cv2.connectedComponents(cv2.dilate(z, np.ones((7, 7), np.uint8)), connectivity=8)
            por_grupo = np.bincount([eg[int(cen[i][1]), int(cen[i][0])] for i in range(1, n)] or [0],
                                    minlength=ng)
            mejor = None
            for i in range(1, n):
                area = st[i, 4]
                if area < 4 or area > 0.04 * h * w:
                    continue
                if por_grupo[eg[int(cen[i][1]), int(cen[i][0])]] > 1:
                    continue
                if max(st[i, 2], st[i, 3]) > 2.5 * min(st[i, 2], st[i, 3]):
                    continue
                # una mancha es llena; un anillo (lo que asoma de un logo) no
                cn, _ = cv2.findContours((et == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
                casco = cv2.contourArea(cv2.convexHull(cn[0])) if cn else 0
                if casco > 0 and area / casco < 0.75:
                    continue
                fuerza = float(d[et == i].sum())
                if mejor is None or fuerza > mejor[0]:
                    mejor = (fuerza, cen[i], math.sqrt(area / math.pi), float(d[et == i].max()))
            if mejor is not None:
                cs.append(mejor[1]); rs.append(mejor[2]); nivel.append(mejor[3])
        if len(cs) < 0.5 * len(al):
            return None
        cs = np.array(cs)
        med = np.median(cs, axis=0)
        cerca = np.linalg.norm(cs - med, axis=1) < 0.18 * max(h, w)
        if cerca.sum() < 0.5 * len(al):
            return None
        c = cs[cerca]
        r = float(np.median(rs)) * 2.0 + 2
        self._punto_nivel = float(np.median(np.array(nivel)[cerca]))
        return (max(0, int(c[:, 0].min() - r)), max(0, int(c[:, 1].min() - r)),
                min(w, int(c[:, 0].max() + r) + 1), min(h, int(c[:, 1].max() + r) + 1))

    def _depurar(self, al) -> None:
        """Quita lo variable y nombra lo estable: logo, número de parte, texto."""
        est = {}
        for a in self.anclas:
            if a.tipo == IMPRESION:
                est[a.nombre] = self._afinar(a, al)
        h, w = self._media.shape
        estables, variables = [], []
        for a in self.anclas:
            if a.tipo != IMPRESION:
                continue
            (estables if est.get(a.nombre, 0.0) >= _ESTABLE_MIN else variables).append(a)
        area = lambda a: (a.caja[2] - a.caja[0]) * (a.caja[3] - a.caja[1])
        asp = lambda a: (a.caja[2] - a.caja[0]) / max(1, a.caja[3] - a.caja[1])
        # El punto de pin 1 cuando es un hoyito del molde: chico, redondo,
        # igual en todas las piezas y cerca de una esquina.  Es ancla.
        def esquina(a):
            cx, cy = (a.caja[0] + a.caja[2]) / 2.0, (a.caja[1] + a.caja[3]) / 2.0
            return min(np.hypot(cx - x, cy - y) for x in (0, w) for y in (0, h))
        compacto = lambda a: _COMPACTO[0] <= asp(a) < _COMPACTO[1]

        def en_fila(a):
            # una pata (o una letra) tiene vecinas iguales en la misma fila o
            # columna; el punto de pin 1 es una marca sola
            x0, y0, x1, y1 = a.caja
            n = 0
            for b in self.anclas:
                if b is a or b.tipo != IMPRESION or not 0.5 <= area(b) / max(1, area(a)) <= 2.0:
                    continue
                bx0, by0, bx1, by1 = b.caja
                if (abs((by0 + by1) - (y0 + y1)) < (y1 - y0)
                        or abs((bx0 + bx1) - (x0 + x1)) < (x1 - x0)):
                    n += 1
            return n >= 2
        chicos = [a for a in estables if compacto(a) and area(a) < 0.02 * w * h
                  and esquina(a) < 0.4 * max(w, h) and not en_fila(a)]
        hoyo = min(chicos, key=esquina, default=None)
        logo = max((a for a in estables if compacto(a) and a is not hoyo), key=area, default=None)
        # el número de parte es la PRIMERA línea de texto: abajo van el lote y
        # el date code, que cambian de lote en lote aunque al aprender no
        # hayan cambiado (y a veces son la línea más ancha)
        lineas = [a for a in estables if asp(a) >= 1.6]
        ancho = max((a.caja[2] - a.caja[0] for a in lineas), default=0)
        pn = min((a for a in lineas if a.caja[2] - a.caja[0] >= 0.35 * ancho),
                 key=lambda a: a.caja[1], default=None)
        nuevas, anc, n = [], {}, 0
        for a in self.anclas:
            if a.tipo != IMPRESION:
                nuevas.append(a)
                continue
            n += 1
            if a is hoyo:
                nombre, activa = "punto de pin 1", False   # se propone, apagado: deciden logo y texto
            elif a is logo:
                nombre, activa = "logo", True
            elif a is pn:
                nombre, activa = "número de parte", True
            elif a in estables:
                nombre, activa = f"texto {n}", False
            else:
                nombre, activa = f"variable {n}", False
            if a.nombre in self._anc:
                anc[nombre] = self._anc[a.nombre]
            self.estabilidad[nombre] = round(float(est.get(a.nombre, 0.0)), 3)
            nuevas.append(Ancla(nombre, IMPRESION, a.caja, activa))
        self.anclas, self._anc = nuevas, anc
        self._simetrica = set()
        for a in self.anclas:
            if a.tipo != IMPRESION:
                continue
            t = self._plantilla(a)
            ks = (1, 2, 3) if abs(t.shape[0] - t.shape[1]) <= 2 else (2,)
            sim = max(_ncc(t, cv2.resize(np.rot90(t, k), (t.shape[1], t.shape[0]))) for k in ks)
            if sim > 0.85:
                self._simetrica.add(a.nombre)

    def _afinar(self, a: Ancla, al) -> float:
        """
        Plantilla y tinta del ancla, alineando CADA pieza en esa ancla.

        El láser no pone el logo y el número de parte siempre a la misma
        distancia: alineadas por la cara entera, las letras quedaban gordas
        en el promedio, y una letra gorda se traga la diferencia entre un 4 y
        un 1.
        """
        x0, y0, x1, y1 = a.caja
        ww, hh = x1 - x0, y1 - y0
        plant = self._media[y0:y1, x0:x1].copy()
        parches = []
        for vuelta in range(3):
            parches = []
            for g in al:
                _, (X, Y) = self._buscar(g, a.caja, plant)
                p = g[Y:Y + hh, X:X + ww]
                if p.shape == (hh, ww):
                    parches.append(self._fino(g, plant, X, Y, p) if vuelta else p)
            if len(parches) < 3:
                return 0.0
            plant = np.mean(parches, axis=0).astype(np.float32)
        tinta = np.mean([_tinta_parche(p, self._signo) for p in parches], axis=0)
        self._anc[a.nombre] = (plant, tinta.astype(np.float32))
        # qué tanto se parece cada pieza a la plantilla, ya alineada, sin lo
        # que varía (si una orilla de la mancha roza el número de parte, eso
        # no lo vuelve variable)
        q = self._quita_en(a)
        sel = np.ones(plant.shape, bool) if q is None else (q == 0)
        if sel.mean() < 0.4:
            return 0.0          # el ancla es casi toda zona variable
        return float(np.median([_ncc(p[sel], plant[sel]) for p in parches]))

    def _parche(self, g, a: Ancla, pos):
        """El ancla recortada donde se encontró, afinada sobre su plantilla."""
        x0, y0, x1, y1 = a.caja
        ww, hh = x1 - x0, y1 - y0
        X, Y = pos
        p = g[Y:Y + hh, X:X + ww]
        if p.shape != (hh, ww):
            return None
        return self._fino(g, self._plantilla(a), X, Y, p)

    def _peor_letra(self, parche, a: Ancla) -> float:
        """
        El parecido de la letra que menos se parece.

        Un número de parte de la misma familia (XQ7041A / XQ7014B) se parece
        casi entero a la plantilla: el parecido global no lo separa.  Letra
        por letra sí: la ventana donde va un 4 y hay un 1 se parece poco.
        """
        if parche is None:
            return -1.0
        T = self._plantilla(a)
        hh, ww = T.shape
        wv = max(4, min(ww, int(round(hh * 0.8))))
        ref = float(T.std())
        q = self._quita_en(a)
        peor = 1.0
        for x in range(0, ww - wv + 1, 2):
            t = T[:, x:x + wv]
            if t.std() < 0.5 * ref:
                continue        # una ventana sin impresión no dice nada
            if q is not None and q[:, x:x + wv].mean() > 0.15:
                continue        # lo que la mancha tapa no se juzga
            peor = min(peor, _ncc(parche[:, x:x + wv], t))
        return peor

    def _calibrar(self, al) -> None:
        """Parecido mínimo y área de diferencia de cada ancla, en las piezas buenas."""
        self._umbral, self._area = {}, {}
        for a in self.anclas:
            if a.tipo != IMPRESION:
                continue
            ps, ar, le = [], [], []
            for g in al:
                self._quita_pieza = self._mancha_pieza(g)
                sc, pos = self._en_su_lugar(g, a)
                parche = self._parche(g, a, pos)
                ps.append(sc)
                ar.append(max(self._fuera(parche, a)))
                le.append(self._peor_letra(parche, a))
            # por lo típico y no por la peor: una pieza rara entre las buenas
            # bajaba el umbral hasta dejar pasar otro número de parte
            # el parecido global es solo una puerta: depende de la escala y del
            # giro que trae la pieza; lo fino lo deciden la letra y la tinta
            self._umbral[a.nombre] = float(np.clip(np.percentile(ps, 10) - _PARECIDO_MARGEN, _PARECIDO_MIN, 0.65))
            self._area[a.nombre] = int(max(_AREA_MIN, 1.5 * np.percentile(ar, 90) + 2))
            # percentil 25: con la mancha encima, la peor letra de una pieza
            # buena varía más que en una impresión limpia (cinta real, 1-dic)
            self._letra[a.nombre] = float(np.clip(np.percentile(le, 25) - _LETRA_MARGEN, _LETRA_MIN, 0.85))

    # ── anclas: plantilla y máscara ───────────────────────────────────────
    def _quita_en(self, a: Ancla):
        x0, y0, x1, y1 = a.caja
        q = None
        for z in (self._quita, self._quita_pieza):
            if z is not None:
                q = z[y0:y1, x0:x1] if q is None else (q | z[y0:y1, x0:x1])
        return q if q is not None and q.any() else None

    def _lleno(self, g) -> np.ndarray:
        """Lo lleno del lado de la impresión: una letra no sobrevive a abrir con un disco."""
        dentro = self._interior(g)
        dev = self._signo * (g - float(np.median(g[dentro])))
        c = max(float(np.percentile(dev[dentro], 99)), 0.03)
        k = max(5, int(round(0.06 * min(g.shape))) | 1)
        z = cv2.morphologyEx(((dev / c) > 0.5).astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        z[~dentro] = 0
        return z

    def _mancha_pieza(self, e) -> Optional[np.ndarray]:
        """
        La mancha de marcado de ESTA pieza.  Cae donde quiere: lo que tapa en
        esta pieza no se juzga, aunque al aprender ahí hubiera letra.  Lo que
        la cara aprendida ya tenía lleno (un logo) no cuenta como mancha.
        """
        if self._lleno_ref is None:
            return None
        z = self._lleno(e) & (self._lleno_ref == 0)
        # ancha: alrededor de la mancha hay brillo suelto que pisa las letras
        # (cinta real, 1-dic: la peor letra daba 0.47 junto a la mancha)
        return cv2.dilate(z, np.ones((9, 9), np.uint8)) if z.any() else None

    def _plantilla(self, a: Ancla):
        if a.nombre in self._anc:
            return self._anc[a.nombre][0]
        x0, y0, x1, y1 = a.caja
        return self._media[y0:y1, x0:x1]

    def _mascara(self, a: Ancla):
        if a.nombre in self._anc:
            t = self._anc[a.nombre][1]
        else:
            x0, y0, x1, y1 = a.caja
            t = _tinta_parche(self._media[y0:y1, x0:x1], self._signo)
        return (t > _TINTA_MIN).astype(np.uint8)

    def _buscar(self, g, caja, plant):
        h, w = g.shape
        b = int(round(_BUSCA * max(h, w)))
        x0, y0, x1, y1 = caja
        X0, Y0 = max(0, x0 - b), max(0, y0 - b)
        zona = g[Y0:min(h, y1 + b), X0:min(w, x1 + b)]
        sc, loc = _match(zona, plant)
        return sc, (X0 + loc[0], Y0 + loc[1])

    def _en_su_lugar(self, g, a: Ancla):
        """Parecido del ancla buscándola cerca de donde se aprendió."""
        return self._buscar(g, a.caja, self._plantilla(a))

    def _fuera(self, parche, a: Ancla) -> Tuple[int, int]:
        """(tinta de más, tinta de menos) en px, más allá de la holgura."""
        if parche is None:
            return 999, 999
        tinta = _tinta_parche(parche, self._signo)
        # dos umbrales: tinta de más tiene que ser tinta clara; para decir que
        # FALTA tinta basta con un poco (un trazo fino marcado débil, como el
        # anillo de un logo, no es un trazo que falte)
        alta = (tinta > _TINTA_MIN).astype(np.uint8)
        baja = (tinta > 0.5 * _TINTA_MIN).astype(np.uint8)
        m = self._mascara(a)
        r = max(0, int(math.ceil(self.holgura)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        de_mas = (alta & (cv2.dilate(m, k) == 0)).astype(np.uint8)
        de_menos = (m & (cv2.dilate(baja, k) == 0)).astype(np.uint8)
        q = self._quita_en(a)
        if q is not None:
            de_mas[q > 0] = 0
            de_menos[q > 0] = 0
        # cuenta la mancha más grande, no los píxeles sueltos: una letra que
        # adelgaza en toda su orilla no es una letra distinta
        return _mayor(de_mas), _mayor(de_menos)

    @staticmethod
    def _fino(g, plant, X, Y, parche):
        """
        El parche puesto sobre la plantilla a fracción de píxel y con su escala.

        El láser marca un poco más grande o más chico de pieza en pieza y la
        búsqueda va de píxel en píxel: sin esto, la holgura se gastaba en
        perdonar eso y ya no alcanzaba a ver un 4 donde va un 1.
        """
        hh, ww = plant.shape
        W = np.eye(2, 3, dtype=np.float32)
        try:
            _, W = cv2.findTransformECC(plant, parche, W, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4),
                                        None, 1)
        except cv2.error:
            return parche
        A = W[:, :2]
        # solo lo que un láser hace: escala de unos %, giro chico, corrimiento chico
        if (np.abs(A - np.eye(2)).max() > 0.15 or np.abs(W[:, 2]).max() > 4.0):
            return parche
        W[0, 2] += X
        W[1, 2] += Y
        return cv2.warpAffine(g, W, (ww, hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def _punto(self, g, a: Ancla) -> bool:
        x0, y0, x1, y1 = a.caja
        z = cv2.GaussianBlur(g, (0, 0), 1.0)
        d = np.abs(z[y0:y1, x0:x1] - float(np.median(g[self._interior(g)])))
        return bool(d.size) and float(d.max()) >= 0.45 * self._punto_nivel

    # ── juzgar ────────────────────────────────────────────────────────────
    def _activas(self, tipo=IMPRESION):
        return [a for a in self.anclas if a.activa and a.tipo == tipo]

    def _cuadrante(self, g):
        """Por cada giro: (puntaje, parecidos, posiciones) con la cara enderezada."""
        w0, h0 = self.tam
        out = {}
        for giro in (0, 90, 180, 270):
            e = _deshacer(g, giro)
            eh, ew = e.shape
            # si la caja no tiene la forma de la pieza en ese giro, no es ese
            forma = abs(math.log((ew / eh) / (w0 / h0)))
            e = cv2.resize(e, (w0, h0), interpolation=cv2.INTER_AREA)
            par, pos = {}, {}
            for a in self._activas():
                s, p = self._en_su_lugar(e, a)
                par[a.nombre], pos[a.nombre] = s, p
            sc = float(np.mean(list(par.values()))) - max(0.0, forma - 0.12)
            out[giro] = (sc, par, pos, e)
        return out

    def _vector(self, g):
        """Cada ancla, libre, en sus cuatro giros: ángulo y giro de cada una."""
        w0, h0 = self.tam
        h, w = g.shape
        s = math.sqrt((w0 * h0) / float(w * h))
        e = cv2.resize(g, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        # Cada ancla, sus mejores lugares (no solo el mejor): en cinta real el
        # número de parte a veces calzaba mejor en la línea del date code, que
        # se le parece, y el ángulo salía de 231° en una pieza buena (1-dic).
        # Se elige la combinación cuyas distancias entre anclas son las
        # aprendidas; la distancia no depende del giro.
        cands = []
        for a in self._activas():
            t = self._plantilla(a)
            umbral = self._umbral.get(a.nombre, _PARECIDO_MIN)
            cs = []
            for giro in (0, 90, 180, 270):
                tr = np.ascontiguousarray(np.rot90(t, -(giro // 90)))
                th, tw = tr.shape
                for sc, loc in _picos(e, tr, 3):
                    # solo vota lo que de veras se encontró: en cinta real, con
                    # la mancha encima, un número de parte borroso caía en
                    # cualquier lado
                    if sc >= umbral:
                        cs.append((sc, (loc[0] + tw / 2.0, loc[1] + th / 2.0), giro))
            cs.sort(key=lambda c: -c[0])
            if cs:
                x0, y0, x1, y1 = a.caja
                cands.append((a, cs[:4], np.array(((x0 + x1) / 2.0, (y0 + y1) / 2.0))))
        elegidos = [c[1][0] for c in cands]
        if len(cands) >= 2:
            import itertools
            mejor = None
            for combo in itertools.product(*[c[1] for c in cands]):
                err = 0.0
                for i in range(len(cands)):
                    for j in range(i + 1, len(cands)):
                        d = math.dist(combo[i][1], combo[j][1])
                        d0 = float(np.linalg.norm(cands[j][2] - cands[i][2]))
                        err += abs(d - d0) / max(d0, 1.0)
                clave = (round(err, 2) > 0.15, err - 0.01 * sum(c[0] for c in combo))
                if mejor is None or clave < mejor[0]:
                    mejor = (clave, combo)
            elegidos = list(mejor[1])
        pts, giros = [], []
        for (a, _, centro), m in zip(cands, elegidos):
            pts.append((np.array(m[1]), centro))
            if a.nombre not in self._simetrica:   # un punto redondo da posición, no giro
                giros.append(m[2])
        if not pts:
            return None, None, []
        eh, ew = e.shape
        if len(pts) < 2:        # una sola ancla: contra el centro de la pieza
            pts.append((np.array((ew / 2.0, eh / 2.0)), np.array((w0 / 2.0, h0 / 2.0))))
        # el giro que lleva los vectores aprendidos a los medidos (mínimos cuadrados)
        num = den = 0.0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                v = pts[j][0] - pts[i][0]
                v0 = pts[j][1] - pts[i][1]
                num += v0[0] * v[1] - v0[1] * v[0]
                den += v0[0] * v[0] + v0[1] * v[1]
        ang = math.degrees(math.atan2(num, den)) % 360.0     # reloj (y hacia abajo)
        return ang, int(round(ang / 90.0)) % 4 * 90, giros

    def juzgar(self, recorte: np.ndarray) -> ResultadoCara:
        """Sin mirar si está aprobada (eso lo hace `analizar`)."""
        r = ResultadoCara(version=self.nombre)
        if self._media is None or recorte is None or recorte.size == 0:
            return r
        g = _gris(recorte)
        cuad = self._cuadrante(g)
        giro = max(cuad, key=lambda k: cuad[k][0])
        # la pieza gira unos grados en el pocket: se endereza contra la cara
        # aprendida antes de mirar letra por letra
        no = (~self._interior(self._media)).astype(np.uint8)
        if self._quita is not None:
            no |= self._quita
        e = _alinear(self._media, cuad[giro][3], no)
        self._quita_pieza = self._mancha_pieza(e)
        par, pos = {}, {}
        for a in self._activas():
            par[a.nombre], pos[a.nombre] = self._en_su_lugar(e, a)
        r.giro, r.parecidos = giro, {k: round(v, 3) for k, v in par.items()}
        mal = []
        for a in self._activas():
            n = a.nombre
            parche = self._parche(e, a, pos[n])
            mas, menos = self._fuera(parche, a)
            r.fuera[n] = (mas, menos)
            r.letras[n] = round(self._peor_letra(parche, a), 3)
            if (par[n] < self._umbral.get(n, _PARECIDO_MIN)
                    or max(mas, menos) > self._area.get(n, _AREA_MIN)
                    or r.letras[n] < self._letra.get(n, _LETRA_MIN)):
                mal.append(n)
        if mal:
            r.veredicto = NO_CALZA
            r.detalle = "no calza: " + ", ".join(mal)
            return r
        for a in self._activas(PUNTO):
            r.punto_visto = self._punto(e, a)
        r.angulo, r.giro_vector, giros = self._vector(g)
        dif = None if r.angulo is None else abs((r.angulo - giro + 180) % 360 - 180)
        # Las dos respuestas son el cuadrante y el ángulo del vector.  El giro
        # con el que calzó cada plantilla por separado NO es requisito: en
        # cinta real, un logo borroso se ve casi igual girado y un número de
        # parte tapado por la mancha calza en cualquier giro (30-nov).
        if r.giro_vector != giro or dif is None or dif > _ANGULO_TOL:
            r.veredicto = REVISAR
            r.detalle = f"cuadrante {giro}°, vector {r.angulo:.0f}°" if r.angulo is not None else "sin vector"
            return r
        r.veredicto = {0: OK, 180: AL_REVES}.get(giro, GIRADA_90)
        if r.punto_visto is False:
            r.detalle = "punto no visto"
        return r

    # ── aprobar ───────────────────────────────────────────────────────────
    def huella(self) -> str:
        """Del contenido aprendido y de qué anclas cuentan; la holgura no."""
        if self._media is None:
            return ""
        h = hashlib.sha256()
        for a in (self._media, self._tinta):
            h.update(np.ascontiguousarray(a).tobytes())
        for z in (self._quita, self._lleno_ref):
            if z is not None:
                h.update(np.ascontiguousarray(z).tobytes())
        h.update(repr(sorted(self._simetrica)).encode())
        h.update(json.dumps([a.to_dict() for a in self.anclas], sort_keys=True).encode())
        h.update(json.dumps([self._umbral, self._area, self._letra], sort_keys=True).encode())
        for k in sorted(self._anc):
            for x in self._anc[k]:
                h.update(np.ascontiguousarray(x).tobytes())
        h.update(repr((self._signo, round(self._punto_nivel, 6))).encode())
        return h.hexdigest()[:16]

    def aprobar(self, quien: str = "operador") -> None:
        if self._media is None or self.estado == SIN_APRENDER:
            raise ValueError("no hay máscara que aprobar")
        if not self._activas():
            raise ValueError("hace falta al menos un ancla de impresión activa")
        self._calibrar_si_cambio()
        self.estado = APROBADA
        self.aprobada_por = quien
        self.aprobada_en = time.strftime("%Y-%m-%d %H:%M:%S")
        self._huella_aprobada = self.huella()

    def _calibrar_si_cambio(self):
        # si el operador movió o agregó un ancla, su umbral se recalcula con la
        # cara promedio (la única pieza buena que queda en memoria)
        for a in self._activas():
            if a.nombre not in self._umbral:
                s = self._en_su_lugar(self._media, a)[0]
                self._umbral[a.nombre] = float(max(_PARECIDO_MIN, s - 2 * _PARECIDO_MARGEN))

    def rechazar(self) -> None:
        self.estado = RECHAZADA
        self._huella_aprobada = ""

    @property
    def lista(self) -> bool:
        """Aprobada y sin tocar desde que se aprobó."""
        return self.estado == APROBADA and self._huella_aprobada == self.huella()

    def poner_ancla(self, ancla: Ancla) -> None:
        """Agregar o cambiar un ancla a mano. Quita la aprobación."""
        self.anclas = [a for a in self.anclas if a.nombre != ancla.nombre] + [ancla]
        self._umbral.pop(ancla.nombre, None)
        self._area.pop(ancla.nombre, None)
        self._letra.pop(ancla.nombre, None)
        self._anc.pop(ancla.nombre, None)
        if self.estado == APROBADA:
            self.estado = POR_APROBAR

    def activar(self, nombre: str, activa: bool) -> None:
        for a in self.anclas:
            if a.nombre == nombre:
                a.activa = bool(activa)
        if self.estado == APROBADA and self.huella() != self._huella_aprobada:
            self.estado = POR_APROBAR

    def analizar(self, recorte) -> ResultadoCara:
        if not self.lista:
            return ResultadoCara(version=self.nombre)
        return self.juzgar(recorte)

    # ── lo que el operador ve ─────────────────────────────────────────────
    def vista(self, recorte=None, lado: int = 260) -> np.ndarray:
        """Cara aprendida con sus anclas | tinta con holgura | la pieza contra ella."""
        w0, h0 = self.tam
        esc = lado / float(max(w0, h0))
        tam = (int(w0 * esc), int(h0 * esc))
        izq = cv2.cvtColor((np.clip(self._media, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        izq = cv2.resize(izq, tam, interpolation=cv2.INTER_CUBIC)
        if self._quita is not None:
            # lo que varía (mancha de marcado, date code): no se juzga
            q = cv2.resize(self._quita, tam, interpolation=cv2.INTER_NEAREST) > 0
            izq[q] = (0.55 * izq[q] + 0.45 * np.array([60, 60, 200])).astype(np.uint8)
        col = {IMPRESION: (60, 200, 90), PUNTO: (0, 170, 255)}
        for a in self._separar(self.anclas):
            x0, y0, x1, y1 = (int(v * esc) for v in a.caja)
            c = col[a.tipo] if a.activa else (110, 110, 110)
            cv2.rectangle(izq, (x0, y0), (x1, y1), c, 1 if not a.activa else 2)
        # la tinta que cuenta y su holgura
        cen = np.full((h0, w0, 3), 30, np.uint8)
        r = max(0, int(math.ceil(self.holgura)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        for a in self._activas():
            x0, y0, x1, y1 = a.caja
            m = self._mascara(a)
            cen[y0:y1, x0:x1][cv2.dilate(m, k) > 0] = (90, 150, 100)
            cen[y0:y1, x0:x1][m > 0] = (230, 230, 230)
        cen = cv2.resize(cen, tam, interpolation=cv2.INTER_NEAREST)
        der = np.full_like(izq, 40)
        if recorte is not None and recorte.size:
            res = self.juzgar(recorte)
            e = _deshacer(_gris(recorte), res.giro or 0)
            e = cv2.resize(e, (w0, h0), interpolation=cv2.INTER_AREA)
            der = cv2.resize(cv2.cvtColor((e * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                             tam, interpolation=cv2.INTER_CUBIC)
            c = (60, 200, 90) if res.ok else (40, 40, 230)
            cv2.rectangle(der, (0, 0), (tam[0] - 1, tam[1] - 1), c, 3)
            from eyve.core.texto_cv import put_text
            cv2.rectangle(der, (3, tam[1] - 24), (tam[0] - 4, tam[1] - 4), (20, 20, 20), -1)
            put_text(der, res.texto, (8, tam[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        return np.hstack([izq, cen, der])

    # ── disco ─────────────────────────────────────────────────────────────
    def a_bytes(self) -> bytes:
        if self._media is None:
            raise ValueError("no hay máscara")
        buf = io.BytesIO()
        anc = {}
        for i, k in enumerate(sorted(self._anc)):
            anc[f"anc{i}_p"], anc[f"anc{i}_t"] = self._anc[k]
        if self._quita is not None:
            anc["quita"] = self._quita
        if self._lleno_ref is not None:
            anc["lleno"] = self._lleno_ref
        np.savez_compressed(buf, media=self._media, tinta=self._tinta, **anc, meta=json.dumps(dict(
            anc=sorted(self._anc), area=self._area, letra=self._letra,
            simetrica=sorted(self._simetrica),
            nombre=self.nombre, holgura=self.holgura, signo=self._signo,
            punto_nivel=self._punto_nivel, umbral=self._umbral,
            anclas=[a.to_dict() for a in self.anclas], estado=self.estado,
            por=self.aprobada_por, en=self.aprobada_en, creada=self.creada_en,
            huella=self._huella_aprobada,
            informe=dict(piezas=self.informe.piezas, descartadas=self.informe.descartadas,
                         parecido=self.informe.parecido))))
        return buf.getvalue()

    @classmethod
    def de_bytes(cls, datos: bytes) -> "MascaraCara":
        d = np.load(io.BytesIO(datos), allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        m = cls(float(meta.get("holgura", 2.0)), str(meta.get("nombre", "")))
        m._media = d["media"].astype(np.float32)
        m._tinta = d["tinta"].astype(np.float32)
        m._quita = d["quita"].astype(np.uint8) if "quita" in d.files else None
        m._lleno_ref = d["lleno"].astype(np.uint8) if "lleno" in d.files else None
        m._simetrica = set(meta.get("simetrica", []))
        m._signo = float(meta["signo"])
        m._punto_nivel = float(meta.get("punto_nivel", 0.0))
        m._umbral = {str(k): float(v) for k, v in meta.get("umbral", {}).items()}
        m._area = {str(k): int(v) for k, v in meta.get("area", {}).items()}
        m._letra = {str(k): float(v) for k, v in meta.get("letra", {}).items()}
        for i, k in enumerate(meta.get("anc", [])):
            m._anc[str(k)] = (d[f"anc{i}_p"].astype(np.float32), d[f"anc{i}_t"].astype(np.float32))
        m.anclas = [Ancla.from_dict(a) for a in meta.get("anclas", [])]
        m.estado = meta.get("estado", POR_APROBAR)
        m.aprobada_por, m.aprobada_en = meta.get("por", ""), meta.get("en", "")
        m.creada_en = meta.get("creada", "")
        m._huella_aprobada = meta.get("huella", "")
        inf = meta.get("informe") or {}
        m.informe = InformeCara(piezas=int(inf.get("piezas", 0)),
                                descartadas=int(inf.get("descartadas", 0)),
                                tam=m.tam, parecido=float(inf.get("parecido", 0.0)))
        # si alguien tocó el archivo, la aprobación no le toca
        if m.estado == APROBADA and m._huella_aprobada != m.huella():
            m.estado = POR_APROBAR
            m._huella_aprobada = ""
        return m


# ── las versiones de la cara de un SKU ─────────────────────────────────────
class CaraSKU:
    """
    Las versiones aprobadas de la cara de un SKU (una por serigrafía).

    En producción se compara contra todas las aprobadas, empezando por la que
    calzó la última vez: con un carrete de una sola versión, eso es UNA
    comparación por pieza aunque el job tenga diez versiones.
    """

    def __init__(self) -> None:
        self.versiones: List[MascaraCara] = []
        self._ultima = 0

    def nueva(self) -> MascaraCara:
        n = len(self.versiones) + 1
        nombres = {v.nombre for v in self.versiones}
        while f"v{n}" in nombres:
            n += 1
        m = MascaraCara(nombre=f"v{n}")
        self.versiones.append(m)
        return m

    def quitar(self, nombre: str) -> None:
        self.versiones = [v for v in self.versiones if v.nombre != nombre]
        self._ultima = 0

    @property
    def listas(self) -> List[MascaraCara]:
        return [v for v in self.versiones if v.lista]

    def analizar(self, recorte) -> ResultadoCara:
        listas = self.listas
        if not listas:
            return ResultadoCara()
        orden = list(range(len(listas)))
        i0 = min(self._ultima, len(listas) - 1)
        orden.remove(i0)
        orden.insert(0, i0)
        primero = None
        for i in orden:
            r = listas[i].juzgar(recorte)
            if r.veredicto != NO_CALZA:
                self._ultima = i
                return r
            primero = primero or r
        return primero

    def a_bytes(self) -> bytes:
        buf = io.BytesIO()
        arr = {f"v{i}": np.frombuffer(v.a_bytes(), np.uint8)
               for i, v in enumerate(self.versiones) if v._media is not None}
        np.savez(buf, **arr)
        return buf.getvalue()

    @classmethod
    def de_bytes(cls, datos: bytes) -> "CaraSKU":
        c = cls()
        d = np.load(io.BytesIO(datos), allow_pickle=False)
        for k in sorted(d.files, key=lambda s: int(s[1:])):
            c.versiones.append(MascaraCara.de_bytes(d[k].tobytes()))
        return c
