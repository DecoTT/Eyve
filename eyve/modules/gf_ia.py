"""
El detector entrenado (YOLO) dentro del sorteo de golden finger.

El inspector clásico mide bien pero no ve los defectos chicos y de poco
contraste, y a veces se equivoca de tipo (un rayón con cobre a la vista que
lee como rayón sin exposición).  La IA hace esas dos cosas, nada más:

1. **Encuentra** lo que el clásico no vio: un hallazgo nuevo, con su medida
   aproximada por la caja (`"ia_sola": True`; ver `MARGEN_CAJA_MM`).
2. **Corrige el tipo** de un hallazgo del clásico cuando está segura, entre
   tipos que se miden igual (diámetro con diámetro, rayón con rayón).

La medida que decide (mm, % del lado, % del área) y el veredicto siguen
siendo del inspector y de la receta.  Nick, peel off y la cinta no pasan por
aquí.

La receta lo activa con

    "detector_ia": {"modelo": "models/best.pt", "conf": 0.35, "conf_tipo": 0.5}

(ruta relativa a la receta).  Sin esa clave, o sin Ultralytics instalado, el
inspector trabaja solo, como antes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from eyve.core.logger import log

#: escala a la que la IA ve la imagen (px/mm) y ancho de cada tramo
ESCALA_IA = 40.0
TRAMO = 640
#: las cajas de entrenamiento llevan 2 px de margen por lado a 40 px/mm
MARGEN_CAJA_MM = 2 * 2 / ESCALA_IA
#: lo que puede errar una medida tomada de la caja de la IA (no del contorno):
#: mm para diámetro y ancho, puntos de % para el área expuesta
INCERT_CAJA = {"mm": 0.10, "pct_area": 1.0}
#: tipos que se miden por diámetro (se pueden cambiar entre sí)
TIPOS_DIAMETRO = {"dent", "nodulo", "punto_blanco", "oxidacion", "material_extrano",
                  "cobre_expuesto"}

#: la IA aprendió con la luz desde arriba-izquierda (la de la escena): con
#: otra luz diagonal la foto se pone en espejo para que la luz quede igual
#: (en espejo, la sombra de un dent cae del otro lado y parecería nódulo)
ESPEJO_POR_LUZ = {"arriba_izquierda": None, "arriba_derecha": 1,
                  "abajo_izquierda": 0, "abajo_derecha": -1}

_cache: dict[str, "DetectorIA"] = {}


def tramos(ancho: int, tramo: int = TRAMO, traslape: int = 160) -> list[int]:
    if ancho <= tramo:
        return [0]
    paso = tramo - traslape
    return sorted(set(list(range(0, ancho - tramo, paso)) + [ancho - tramo]))


class DetectorIA:
    def __init__(self, ruta: str, conf: float = 0.35, dispositivo: Optional[str] = None):
        from ultralytics import YOLO
        self.ruta = str(ruta)
        self.modelo = YOLO(self.ruta)
        self.nombres = dict(self.modelo.names)
        self.conf = conf
        self.dispositivo = dispositivo

    def detectar(self, img: np.ndarray, px_por_mm: float,
                 conf: Optional[float] = None, luz: str = "arriba_izquierda") -> list[dict]:
        """Detecciones en coordenadas de `img`: clase, conf, caja (x0, y0, x1, y1)."""
        espejo = ESPEJO_POR_LUZ.get(luz)
        if espejo is not None:
            H0, W0 = img.shape[:2]
            out = self.detectar(cv2.flip(img, espejo), px_por_mm, conf)
            for d in out:
                a, b, c, e = d["caja"]
                if espejo in (1, -1):
                    a, c = W0 - c, W0 - a
                if espejo in (0, -1):
                    b, e = H0 - e, H0 - b
                d["caja"] = (a, b, c, e)
            return out
        f = ESCALA_IA / px_por_mm
        vista = img if abs(f - 1) < 0.03 else cv2.resize(
            img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        H, W = vista.shape[:2]
        xs = tramos(W)
        lote = [vista[:, x:x + TRAMO] for x in xs]
        kw = {"device": self.dispositivo} if self.dispositivo else {}
        res = self.modelo.predict(lote, imgsz=TRAMO, conf=conf or self.conf,
                                  verbose=False, **kw)
        cajas, puntos, clases = [], [], []
        for x0, r in zip(xs, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            for (a, bb, c, d), p, k in zip(b, r.boxes.conf.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy().astype(int)):
                # lo que toca el corte de un tramo lo ve entero el de al lado
                if (a < 2 and x0 > 0) or (c > TRAMO - 2 and x0 + TRAMO < W):
                    continue
                cajas.append([a + x0, bb, c + x0, d])
                puntos.append(float(p))
                clases.append(int(k))
        if not cajas:
            return []
        # un defecto, una etiqueta: NMS sin mirar la clase (traslape entre tramos)
        cj = np.array(cajas, np.float32)
        keep = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)]
                                 for a, b, c, d in cj], puntos, 0.0, 0.5)
        out = []
        for i in np.array(keep).reshape(-1):
            a, b, c, d = cj[i] / f
            out.append({"clase": self.nombres[clases[i]], "conf": puntos[i],
                        "caja": (float(a), float(b), float(c), float(d))})
        return out


def detector_de(receta: dict) -> Optional[DetectorIA]:
    """El detector de la receta (cargado una vez por ruta), o None."""
    cfg = receta.get("detector_ia")
    if not cfg or not cfg.get("modelo"):
        return None
    ruta = Path(cfg["modelo"])
    if not ruta.is_absolute() and receta.get("_dir"):
        ruta = Path(receta["_dir"]) / ruta
    clave = str(ruta)
    if clave not in _cache:
        if not ruta.exists():
            log.warning(f"detector_ia: no existe {ruta}; el inspector trabaja solo")
            return None
        try:
            _cache[clave] = DetectorIA(clave, conf=float(cfg.get("conf", 0.35)),
                                       dispositivo=cfg.get("dispositivo"))
        except Exception as e:                      # sin ultralytics, pesos rotos...
            log.warning(f"detector_ia: no se pudo cargar {ruta} ({e}); el inspector trabaja solo")
            return None
    return _cache[clave]


def _solape(a, b) -> float:
    """Intersección / área de la caja más chica (cajas x0, y0, x1, y1)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / max(m, 1e-6)


def fusionar(hall: list[dict], dets: list[dict], E: np.ndarray, Zb: np.ndarray,
             excluir: Optional[np.ndarray], s: float, receta: dict, modelo: dict,
             area_nb) -> list[dict]:
    """
    Junta lo que vio la IA con los hallazgos de superficie del clásico.
    Devuelve los hallazgos nuevos (los del clásico se corrigen en su lugar).
    """
    cfg = receta.get("detector_ia", {})
    conf_nuevo = float(cfg.get("conf", 0.35))
    conf_tipo = float(cfg.get("conf_tipo", 0.5))
    H, W = E.shape
    sup = [h for h in hall if "bbox" in h and h["tipo"] not in ("nick", "peel_off")]
    nuevos = []
    for d in dets:
        x0, y0, x1, y1 = d["caja"]
        xa, ya = max(0, int(x0)), max(0, int(y0))
        xb, yb = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
        if xb <= xa or yb <= ya:
            continue
        e = E[ya:yb, xa:xb]
        en_pad = e > 0
        if not en_pad.any():
            continue
        if excluir is not None and excluir[ya:yb, xa:xb][en_pad].mean() > 0.5:
            continue
        caja = (x0, y0, x1, y1)
        mejor, sol = None, 0.0
        for h in sup:
            bx, by, bw, bh = h["bbox"]
            o = _solape(caja, (bx, by, bx + bw, by + bh))
            if o > sol:
                mejor, sol = h, o
        clase = d["clase"]
        tipo = "rayon" if clase.startswith("rayon") else clase
        if mejor is not None and sol >= 0.3:
            mejor["ia"] = round(d["conf"], 2)
            if d["conf"] < conf_tipo:
                continue
            antes = mejor["tipo"]
            if antes in TIPOS_DIAMETRO and tipo in TIPOS_DIAMETRO and antes != tipo:
                mejor["tipo"] = tipo
                if tipo == "cobre_expuesto":
                    mejor.setdefault("material", "cu")
                mejor["nota"] = f"tipo según la IA ({d['conf']:.2f}); el clásico dijo {antes}"
            elif antes == "rayon" and tipo == "rayon":
                exp = clase == "rayon_expuesto"
                if bool(mejor.get("expuesto")) != exp:
                    mejor["expuesto"] = exp
                    mejor["nota"] = (f"exposición según la IA ({d['conf']:.2f})")
            continue
        if d["conf"] < conf_nuevo:
            continue
        i = int(np.bincount(e[en_pad]).argmax()) - 1
        zona = "bonding" if (Zb[ya:yb, xa:xb] & en_pad).sum() >= 0.15 * en_pad.sum() \
            else "non_bonding"
        w_mm, h_mm = (x1 - x0) / s - MARGEN_CAJA_MM, (y1 - y0) / s - MARGEN_CAJA_MM
        h = {"pad": i, "zona": zona, "tipo": tipo, "ia": round(d["conf"], 2), "ia_sola": True,
             "bbox": (xa, ya, xb - xa, yb - ya),
             "nota": f"lo vio la IA ({d['conf']:.2f}); medida aproximada por la caja"}
        if tipo == "rayon":
            largo = max(0.05, float(np.hypot(w_mm, h_mm)))
            ancho = max(0.03, min(w_mm, h_mm, 0.1))
            h.update(largo_mm=largo, ancho_mm=ancho, expuesto=clase == "rayon_expuesto",
                     pct_area=100 * largo * ancho / area_nb(i))
        else:
            h["diam_mm"] = max(0.05, float(max(w_mm, h_mm)))
            if tipo == "cobre_expuesto":
                h["material"] = "cu"
        nuevos.append(h)
    return nuevos
