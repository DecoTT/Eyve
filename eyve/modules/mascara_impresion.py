"""
Máscara de impresión: SOLO la tinta, limpia, y qué tanto se puede mover.

La máscara es binaria: aquí va tinta, aquí no.  El hilo no es parte de ella: se
quita antes de comparar.  Lo que se juzga son dos cosas, cada una en píxeles:

  - tinta de más: hay tinta a más de `holgura` px de donde debe haberla;
  - falta tinta: no hay tinta a más de `holgura` px hacia adentro de donde va.

`holgura` es el deslizador: qué tanto se puede acercar o alejar la orilla.  No
se reaprende al moverlo: la máscara se guarda como distancia con signo a la
orilla (negativa adentro de la tinta).  Lo que la tela se estira de un rollo a
otro se perdona con la holgura, a la vista, en vez de con un umbral escondido.

`tinta_min` es el otro: cuánta tinta cuenta (0 a 1, donde 1 es la tinta del
estampado).  Bajo, para ver un eco tenue; alto, para no ver una sombra.

La retícula y la pose son las de MascaraAprendida; lo demás es propio y va a la
resolución completa del cuadro.
"""
from __future__ import annotations

import hashlib
from typing import Optional, Sequence

import cv2
import numpy as np

from eyve.modules import mascara as _m
from eyve.modules.mascara import APROBADA, POR_APROBAR, RECHAZADA, SIN_APRENDER

#: puntos de celda por píxel del cuadro
_SOBRE = 4
#: desenfoque (px del cuadro) que borra el hilo antes de buscar tinta
_SIGMA_HILO = 2.0
#: al aprender no hace falta tanto: promediar cuadros ya quita el hilo, y con más
#: desenfoque se cierran los detalles finos del dibujo
_SIGMA_APRENDER = 0.7
#: orilla del cuadro que no se juzga (px)
_ORILLA = 24
#: banda de tinta faltante: escala a la que se busca, largo y alto de la ventana
#: (px a esa escala) y lo que tiene que faltar, promediado, para marcarla
_BANDA_ESC = 4
_BANDA_LARGO, _BANDA_ALTO = 60, 3
_BANDA_MIN = 0.23
KIND_EXTRA, KIND_FALTA = _m.KIND_EXTRA, _m.KIND_FALTA


class MascaraImpresion:
    ANOMALY_LABEL = _m.MascaraAprendida.ANOMALY_LABEL

    def __init__(self, holgura: float = 4.0, tinta_min: float = 0.18) -> None:
        self.holgura = float(holgura)
        self.tinta_min = float(tinta_min)
        #: área mínima de una falla, en px del cuadro
        self.area_min = 90
        #: tolerancia del registro entre dos tintas, px: una tinta que asoma por
        #: debajo de la orilla de OTRA (sobreimpresión corrida) no es tinta de más
        self.registro = 5.0
        #: por donde viaja la tela; la banda de faltante se busca a lo largo
        self.viaje = "x"
        self.base = _m.MascaraAprendida()
        self.estado = SIN_APRENDER
        self.aprobada_por = ""
        self._dist: Optional[np.ndarray] = None
        self._huella_aprobada = ""
        self._regiones: list = []
        self._tipos: list = []
        self._enganchada = True
        self._geo = None

    # ── geometría a resolución completa ────────────────────────────────────
    def _malla(self, shape):
        if self._geo is not None and self._geo["shape"] == shape:
            return self._geo
        h, w = shape
        bh, bw = self.base._geom["shape"]
        esc = w / float(bw)
        xs, ys = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) / esc - 0.5,
                             (np.arange(h, dtype=np.float32) + 0.5) / esc - 0.5)
        inv = np.linalg.inv(self.base._base)
        luz = cv2.resize(self.base._luz, (w, h), interpolation=cv2.INTER_CUBIC)
        cx = ((xs - (bw - 1) / 2.0) / (bw / 2.0)).astype(np.float32)
        cy = ((ys - (bh - 1) / 2.0) / (bw / 2.0)).astype(np.float32)
        # los términos curvos no cambian de cuadro a cuadro
        self._mono = [(eje, (cx ** px * cy ** py).astype(np.float32))
                      for eje, px, py in _m._CURVOS]
        self._geo = dict(shape=shape, esc=esc, inv=inv,
                         u=(xs * inv[0, 0] + ys * inv[1, 0]).astype(np.float32),
                         v=(xs * inv[0, 1] + ys * inv[1, 1]).astype(np.float32),
                         cx=cx, cy=cy,
                         inv_luz=(float(self.base._luz.mean()) /
                                  np.maximum(luz, 0.05))[..., None].astype(np.float32))
        return self._geo

    def _uv(self, g, t):
        i = g["inv"]
        tx, ty, a, b, c, d = t[:6]
        x, y = g["cx"], g["cy"]
        dx = tx + a * x + b * y
        dy = ty + c * x + d * y
        for (eje, mono), q in zip(self._mono, t[6:]):
            z = np.float32(q) * mono
            if eje:
                dy = dy + z
            else:
                dx = dx + z
        u = g["u"] - (dx * np.float32(i[0, 0]) + dy * np.float32(i[1, 0]))
        v = g["v"] - (dx * np.float32(i[0, 1]) + dy * np.float32(i[1, 1]))
        return (u - np.floor(u)).astype(np.float32), (v - np.floor(v)).astype(np.float32)

    def _pose(self, frame):
        g = _m._gris(frame, self.base.proy)
        if self.base._geom is None or g.shape != self.base._geom["shape"]:
            self.base._preparar(g.shape)
        gl = g / self.base._luz
        t = self.base._fase(gl, self.base._celda)
        e = self.base._render(self.base._celda, t)
        m = self.base._geom["margen"] > 0
        ncc = float(np.corrcoef(gl[m], e[m])[0, 1])
        return t, ncc

    # ── de imagen a tinta ──────────────────────────────────────────────────
    def _limpia(self, frame, g, sigma=_SIGMA_HILO):
        """Lab sin luz ni hilo."""
        f = cv2.GaussianBlur(frame, (0, 0), sigma).astype(np.float32) / 255.0
        f = np.clip(f * g["inv_luz"], 0, 1)
        return cv2.cvtColor(f, cv2.COLOR_BGR2LAB)

    def aprender(self, cuadros: Sequence[np.ndarray]):
        self.__init__(self.holgura, self.tinta_min)
        inf = self.base.aprender(cuadros)
        if self.base.estado == SIN_APRENDER:
            return inf
        g = self._malla(cuadros[0].shape[:2])
        b = self.base._base * g["esc"]
        tw = max(16, int(round(np.hypot(*b[0]) * _SOBRE)))
        th = max(16, int(round(np.hypot(*b[1]) * _SOBRE)))
        idx, labs, suaves = [], [], []
        dentro = np.zeros(g["shape"], bool)
        dentro[_ORILLA:-_ORILLA, _ORILLA:-_ORILLA] = True
        for c in cuadros:
            t, _ = self._pose(c)
            u, v = self._uv(g, t)
            idx.append((np.minimum((v * th).astype(np.int32), th - 1) * tw +
                        np.minimum((u * tw).astype(np.int32), tw - 1))[dentro])
            labs.append(self._limpia(c, g, _SIGMA_APRENDER)[dentro])
            suaves.append(self._limpia(c, g)[dentro])
        # el color de cada punto de la celda; la segunda vuelta deja fuera lo
        # que no calza, para que una falla entre los buenos no se aprenda
        celda = None
        for vuelta in range(2):
            s = np.zeros((th * tw, 3))
            n = np.zeros(th * tw)
            for ix, lb in zip(idx, labs):
                ok = np.ones(len(ix), bool)
                if celda is not None:
                    e = np.linalg.norm(lb - celda[ix], axis=1)
                    ok = e < 4.0 * (np.median(e) + 1.0)
                n += np.bincount(ix[ok], minlength=th * tw)
                for k in range(3):
                    s[:, k] += np.bincount(ix[ok], weights=lb[ok, k], minlength=th * tw)
            celda = self._llenar(s.reshape(th, tw, 3), n.reshape(th, tw)).reshape(-1, 3)
        celda = celda.reshape(th, tw, 3)
        # tela = el color más claro que ocupa área; tintas = los otros grupos
        pts = celda.reshape(-1, 3).astype(np.float32)
        mejor = None
        for k in (2, 3):
            cv2.setRNGSeed(7)
            comp, et, cen = cv2.kmeans(pts, k, None, (3, 60, 0.1), 4, cv2.KMEANS_PP_CENTERS)
            sep = min(float(np.linalg.norm(cen[i] - cen[j])) for i in range(k) for j in range(i))
            if mejor is None or sep > 12.0:
                mejor = (et.ravel(), cen)
        et, cen = mejor
        tela = int(np.argmax(cen[:, 0]))
        self._tela = cen[tela].astype(np.float32)
        self._contraste = float(min(np.linalg.norm(c - cen[tela])
                                    for i, c in enumerate(cen) if i != tela))
        tinta = np.linalg.norm(celda - self._tela, axis=2) / self._contraste
        mask = (tinta > 0.5).astype(np.uint8)
        # limpia: fuera motas y hoyos que no son dibujo
        area = max(8, int(0.003 * mask.size))
        p = max(th, tw) // 4
        # cuánta tinta se ve en cada punto YA desenfocado como al juzgar: entre
        # dos tintas la mezcla parece poca tinta, y eso no es que falte
        s = np.zeros((th * tw, 3))
        n = np.zeros(th * tw)
        for ix, lb in zip(idx, suaves):
            n += np.bincount(ix, minlength=th * tw)
            for k in range(3):
                s[:, k] += np.bincount(ix, weights=lb[:, k], minlength=th * tw)
        suave = self._llenar(s.reshape(th, tw, 3), n.reshape(th, tw))
        self._esperada = (np.linalg.norm(suave - self._tela, axis=2) / self._contraste).astype(np.float32)
        # Cada tinta aparte: dos tintas no caen igual de un rollo a otro, y
        # fundidas en una mancha, un hueco normal entre ellas era "falta tinta".
        vecs = np.array([c - self._tela for i, c in enumerate(cen) if i != tela], np.float32)
        self._mezcla = np.linalg.pinv(vecs.T).astype(np.float32)
        cant = np.maximum((celda - self._tela) @ self._mezcla.T, 0)
        cant_s = np.maximum((suave - self._tela) @ self._mezcla.T, 0)
        self._tintas = []
        for k in range(len(vecs)):
            mk = ((cant[..., k] > 0.5) & (cant[..., k] >= cant.max(axis=2) - 1e-6)).astype(np.uint8)
            mk = self._limpia_mascara(mk, area, p)
            if int(mk.sum()) < area:
                continue
            self._tintas.append((k, self._distancia(mk, p), cant_s[..., k].astype(np.float32)))
        mask = self._limpia_mascara(mask, area, p)
        self._mask = mask
        self._dist = (np.minimum.reduce([d for _, d, _ in self._tintas])
                      if self._tintas else self._distancia(mask, p))
        def pad(m):
            return np.pad(m, 2, mode="wrap")
        self._pad = dict(dist=pad(self._dist), esperada=pad(self._esperada),
                         tintas=[(k, pad(a), pad(b)) for k, a, b in self._tintas])
        self._ncc = float(np.median([self._pose(c)[1] for c in cuadros[::3]]))
        self._peso_tinta = self._pesos(cuadros)
        self.zona_tinta = float(mask.mean())
        self.estado = POR_APROBAR
        return inf

    @staticmethod
    def _limpia_mascara(mask, area, p):
        for val in (1, 0):
            z = np.pad(mask, p, mode="wrap")
            nn, lab, st, _ = cv2.connectedComponentsWithStats((z == val).astype(np.uint8), 8)
            for i in range(1, nn):
                if st[i, 4] < area:
                    z[lab == i] = 1 - val
            mask = z[p:-p, p:-p]
        return mask

    @staticmethod
    def _distancia(mask, p):
        """Distancia con signo a la orilla, en px del cuadro; la celda envuelve."""
        z = np.pad(mask, p, mode="wrap")
        fuera = cv2.distanceTransform(1 - z, cv2.DIST_L2, 5)
        adentro = cv2.distanceTransform(z, cv2.DIST_L2, 5)
        return ((fuera - adentro)[p:-p, p:-p] / _SOBRE).astype(np.float32)

    @staticmethod
    def _llenar(s, n):
        p = 8
        sp = cv2.GaussianBlur(np.pad(s, ((p, p), (p, p), (0, 0)), mode="wrap").astype(np.float32), (0, 0), 0.8)
        npd = cv2.GaussianBlur(np.pad(n, p, mode="wrap").astype(np.float32), (0, 0), 0.8)
        return (sp / np.maximum(npd, 1e-6)[..., None])[p:-p, p:-p]

    # ── aprobar ────────────────────────────────────────────────────────────
    def aprobar(self, quien: str = "operador") -> None:
        if self._dist is None:
            raise ValueError("no hay máscara que aprobar")
        self.aprobada_por, self.estado = quien, APROBADA
        self._huella_aprobada = self.huella()

    def huella(self) -> str:
        """De lo aprendido; los deslizadores no la cambian."""
        h = hashlib.sha256()
        for a in ([self._dist, self._esperada, self._tela, self.base._celda] +
                  [x for _, b, c in self._tintas for x in (b, c)]):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    @property
    def informe(self):
        return self.base.informe

    def rechazar(self) -> None:
        self.estado = RECHAZADA

    @property
    def lista(self) -> bool:
        """Aprobada y sin tocar desde que se aprobó."""
        return self.estado == APROBADA and self._huella_aprobada == self.huella()

    def _pesos(self, cuadros) -> np.ndarray:
        """
        Cuánto vale cada tinta al buscar un faltante largo.

        Una tinta de poco contraste (rosa sobre blanco) da un faltante ruidoso;
        pesa por la inversa de su varianza, medida en los cuadros buenos.
        """
        var = [[] for _ in self._tintas]
        for c in cuadros[::3]:
            mp = self.mapa(c)
            if mp is None:
                continue
            for j, (dk, ok) in enumerate(mp[2]):
                z = self._marco((dk < -1.0).astype(np.uint8)) > 0
                if z.any():
                    var[j].append(1.48 * float(np.median(np.abs(ok[z] - np.median(ok[z])))))
        sig = np.array([np.median(v) if v else 1.0 for v in var])
        w = 1.0 / np.maximum(sig, 0.03) ** 2
        return (w / w.max()).astype(np.float32)

    def _banda(self, mp) -> list:
        """
        Cajas donde falta tinta a lo largo del viaje.

        Una franja sin tinta es angosta y débil en cada motivo, pero se repite
        en toda la banda.  Se promedia el faltante a lo largo y se compara con
        las filas a un periodo de la retícula: lo común (registro, luz) se
        cancela y lo propio de esa banda se queda.  Donde la banda no cruza
        tinta no hay nada que medir.
        """
        d, _, por = mp[:3]
        F, (h, w) = _BANDA_ESC, d.shape
        S = np.zeros((h // F, w // F), np.float32)
        N = np.zeros_like(S)
        for j, (dk, ok) in enumerate(por):
            sel = self._marco((dk < -2.0).astype(np.uint8)).astype(np.float32) * self._peso_tinta[j]
            S += cv2.resize(-ok * sel, (w // F, h // F), interpolation=cv2.INTER_AREA)
            N += cv2.resize(sel, (w // F, h // F), interpolation=cv2.INTER_AREA)
        dims = (_BANDA_LARGO, _BANDA_ALTO) if self.viaje == "x" else (_BANDA_ALTO, _BANDA_LARGO)
        num = cv2.boxFilter(S, -1, dims, normalize=False, borderType=cv2.BORDER_CONSTANT)
        den = cv2.boxFilter(N, -1, dims, normalize=False, borderType=cv2.BORDER_CONSTANT)
        falta = float(np.mean(self._peso_tinta)) * 0.10 * _BANDA_LARGO * _BANDA_ALTO
        hay = den > falta
        a = np.where(hay, num / np.maximum(den, 1e-3), np.nan).astype(np.float32)
        base = self.base._base * (self._malla(d.shape)["esc"] / F)
        cols = []
        for v in (base[1], -base[1], 2 * base[1], -2 * base[1], base[0] + base[1],
                  -(base[0] + base[1]), base[1] - base[0], base[0] - base[1]):
            dx, dy = int(round(v[0])), int(round(v[1]))
            hh, ww = a.shape[0] - abs(dy), a.shape[1] - abs(dx)
            if hh <= 0 or ww <= 0:
                continue
            b = np.full_like(a, np.nan)
            b[max(0, dy):max(0, dy) + hh, max(0, dx):max(0, dx) + ww] = \
                a[max(0, -dy):max(0, -dy) + hh, max(0, -dx):max(0, -dx) + ww]
            cols.append(b)
        if not cols:
            return []
        # mediana sin los vecinos que no existen: nanmedian tarda 20 ms y esto 3
        c = np.sort(np.stack(cols), axis=0)                  # los NaN quedan al final
        nv = np.isfinite(c).sum(axis=0)
        lo = np.take_along_axis(c, np.maximum((nv - 1) // 2, 0)[None], 0)[0]
        hi = np.take_along_axis(c, np.maximum(nv // 2, 0)[None], 0)[0]
        rel = np.where(nv > 0, a - 0.5 * (lo + hi), 0.0)
        rel[~np.isfinite(rel)] = 0.0
        n, et, st, _ = cv2.connectedComponentsWithStats((rel > 0.6 * _BANDA_MIN).astype(np.uint8), 8)
        out = []
        for i in range(1, n):
            x, y, ww, hh, _a = st[i]
            if float(rel[et == i].max()) < _BANDA_MIN:
                continue
            # la ventana alarga y ensancha: se recorta a lo que falta de veras
            if self.viaje == "x":
                x, ww = x + _BANDA_LARGO // 4, max(1, ww - _BANDA_LARGO // 2)
            else:
                y, hh = y + _BANDA_LARGO // 4, max(1, hh - _BANDA_LARGO // 2)
            out.append((int(x * F), int(y * F), int((x + ww) * F), int((y + hh) * F)))
        return out

    # ── juzgar ─────────────────────────────────────────────────────────────
    def mapa(self, frame):
        """(distancia a la orilla, tinta de más o de menos, lo mismo por tinta, cuánta de cada tinta) o None si no calza."""
        g = self._malla(frame.shape[:2])
        t, ncc = self._pose(frame)
        self._enganchada = ncc >= _m._ENGANCHE_REL * self._ncc
        if not self._enganchada:
            return None
        u, v = self._uv(g, t)
        mx, my = self._mapas(u, v)
        d = cv2.remap(self._pad["dist"], mx, my, cv2.INTER_LINEAR)
        lab = self._limpia(frame, g)
        # la luz que cambió entre aprender y ahora: la tela limpia es la tela
        lejos = d > 3.0
        if lejos.mean() > 0.05:
            lab = lab + (self._tela - np.median(lab[lejos][::7], axis=0))
        e = cv2.remap(self._pad["esperada"], mx, my, cv2.INTER_LINEAR)
        dif = lab - self._tela
        o = cv2.sqrt(cv2.transform(dif * dif, np.ones((1, 3), np.float32)))
        o = o.reshape(d.shape) / np.float32(self._contraste)
        cant = np.maximum(cv2.transform(dif, self._mezcla), 0)
        if cant.ndim == 2:
            cant = cant[..., None]
        por_tinta = []
        for k, dk, ek in self._pad["tintas"]:
            por_tinta.append((cv2.remap(dk, mx, my, cv2.INTER_LINEAR),
                              cant[..., k] - cv2.remap(ek, mx, my, cv2.INTER_LINEAR)))
        return d, o - e, por_tinta, cant

    def _mapas(self, u, v):
        th, tw = self._dist.shape
        return u * np.float32(tw) + np.float32(1.5), v * np.float32(th) + np.float32(1.5)

    def analizar(self, frame) -> list:
        self._regiones, self._tipos = [], []
        if not self.lista or frame is None or frame.size == 0:
            return []
        mp = self.mapa(frame)
        if mp is None:
            return []
        for mal, tipo in ((self._extra(mp), KIND_EXTRA), (self._falta(mp), KIND_FALTA)):
            z = cv2.morphologyEx(mal, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, _, st, _ = cv2.connectedComponentsWithStats(
                cv2.dilate(z, np.ones((9, 9), np.uint8)), 8)
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if int(z[y:y + h, x:x + w].sum()) >= self.area_min:
                    self._regiones.append((int(x), int(y), int(x + w), int(y + h)))
                    self._tipos.append(tipo)
        for caja in self._banda(mp):
            self._regiones.append(caja)
            self._tipos.append(KIND_FALTA)
        return list(self._regiones)

    def _marco(self, z):
        z[:_ORILLA] = z[-_ORILLA:] = 0
        z[:, :_ORILLA] = z[:, -_ORILLA:] = 0
        return z

    def _extra(self, mp):
        d, o, por, cant = mp
        z = (d > self.holgura) & (o > self.tinta_min)
        if len(por) > 1 and self.registro > 0:
            # el color de cada píxel, entre las tintas que hay, y la tinta de la
            # orilla más cercana: si no es la misma, es lo que se asoma
            k = np.array([k for k, _, _ in self._tintas])
            can = cant[..., k]
            dom = can.argmax(axis=2)
            cerca = np.argmin(np.stack([a for a, _ in por]), axis=0)
            asoma = (dom != cerca) & (can.max(axis=2) > 0.3) & (d <= self.holgura + self.registro)
            z &= ~asoma
        return self._marco(z.astype(np.uint8))

    def _falta(self, mp):
        z = np.zeros(mp[0].shape, np.uint8)
        for dk, ok in mp[2]:
            z |= ((dk < -self.holgura) & (ok < -2.0 * self.tinta_min)).astype(np.uint8)
        return self._marco(z)

    @property
    def enganchada(self) -> bool:
        return self._enganchada

    @property
    def regiones(self) -> list:
        return list(self._regiones)

    @property
    def tipos(self) -> list:
        return list(self._tipos)

    def as_detections(self) -> list:
        from eyve.inference.tracker import RawDetection
        return [RawDetection(self.ANOMALY_LABEL, 1.0, *r) for r in self._regiones]

    # ── lo que el operador ve ──────────────────────────────────────────────
    def vista(self, frame=None, lado: int = 420) -> np.ndarray:
        """Máscara limpia | máscara con su holgura | el cuadro contra ella."""
        g = self._malla(frame.shape[:2] if frame is not None else self._geo["shape"])
        h, w = g["shape"]
        n = min(h, 300)
        y0, x0 = (h - n) // 2, (w - n) // 2
        u, v = self._uv(g, (0.0,) * (6 + len(_m._CURVOS)))
        corte = (slice(y0, y0 + n), slice(x0, x0 + n))

        uu = cv2.resize(u[corte], (lado, lado), interpolation=cv2.INTER_NEAREST)
        vv = cv2.resize(v[corte], (lado, lado), interpolation=cv2.INTER_NEAREST)
        # ojo: u y v dan la vuelta en 1; con interpolación suave saldría una raya

        def capa(m):
            return cv2.remap(np.pad(m, 2, mode="wrap"), *self._mapas(uu, vv), cv2.INTER_LINEAR)
        capas = [capa(dk) for _, dk, _ in self._tintas] or [capa(self._dist)]
        gris = np.full((lado, lado), 255.0, np.float32)
        for k, dk in enumerate(capas):      # cada tinta su tono, orilla definida
            a = np.clip(0.5 - dk * 2.0, 0, 1)
            gris = gris * (1 - a) + a * (0 if k == 0 else 120)
        izq = np.repeat(gris.astype(np.uint8)[..., None], 3, 2)
        d = np.minimum.reduce(capas)
        cen = izq.copy()
        for dk in capas:
            cen[np.abs(dk) <= 0.5] = (60, 190, 90)
        cen[(d > 0) & (d <= self.holgura)] = (170, 235, 190)
        der = np.full((lado, lado, 3), 40, np.uint8)
        if frame is not None:
            mp = self.mapa(frame)
            der = cv2.resize(frame[corte], (lado, lado), interpolation=cv2.INTER_CUBIC)
            if mp is not None:
                for mal, col in ((self._extra(mp), (40, 40, 255)), (self._falta(mp), (255, 140, 0))):
                    z = cv2.resize(mal[corte], (lado, lado), interpolation=cv2.INTER_NEAREST) > 0
                    der[z] = (0.35 * der[z] + 0.65 * np.array(col)).astype(np.uint8)
        return np.hstack([izq, cen, der])
