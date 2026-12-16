"""
Dataset sintético de golden finger para entrenar el detector de defectos.

Produce un proyecto Eyve normal — raw/images, tagged/labels, classes.yaml —
igual que el de la demo textil: el flujo de Entrenamiento de Eyve lo consume
sin saber que las imágenes no salieron de una cámara, y las fotos reales que
se capturen y etiqueten después en ESE mismo proyecto se suman al dataset
para reentrenar (ajuste fino) sin cambiar nada.

Qué aprende la IA y qué no:
- Las clases son los defectos de superficie (`CLASES_IA`): encontrar los
  chicos y de poco contraste y decir de qué tipo son, que es donde falla el
  detector clásico.  Nick, peel off y la cinta los sigue midiendo la
  geometría (eso ya funciona); salen en las imágenes sin etiqueta.
- La medida en mm y el veredicto siguen siendo del inspector y de la receta.

Las tablillas se cortan en tramos de `TRAMO` px de ancho a `ESCALA_IA` px/mm
(la escala a la que el inspector le pasa la imagen a la IA), con traslape,
porque una tira entera reducida a 640 px dejaría los defectos de 0.1 mm en
un pixel.

Semillas: desde 2_000_000, lejos de las de medir (dev 0.., holdout 900000..,
holdout2 950000..): lo que se mida después no se vio al entrenar.

    python -m eyve.demo.gf_dataset --out <carpeta del proyecto> --piezas 1500 \\
        --receta receta.json [--receta otra.json]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from eyve.core.project_manager import ClassDef, Project, create_project, load_project
from eyve.demo import golden_finger as G
from eyve.modules import gf_receta as GR

#: las clases del detector, en este orden (el índice es el de YOLO)
CLASES_IA = ("dent", "nodulo", "punto_blanco", "oxidacion", "material_extrano",
             "cobre_expuesto", "rayon", "rayon_expuesto")
COLORES = {"dent": "#ff9800", "nodulo": "#e91e63", "punto_blanco": "#eeeeee",
           "oxidacion": "#795548", "material_extrano": "#212121",
           "cobre_expuesto": "#ff5722", "rayon": "#ffd600", "rayon_expuesto": "#00bcd4"}
from eyve.modules.gf_ia import ESCALA_IA, TRAMO, tramos  # noqa: E402  (un solo lugar)

SEMILLA_BASE = 2_000_000
#: defectos que van en la imagen sin etiqueta (los mide la geometría)
_SIN_ETIQUETA = ("nick", "peel_off")


def clase_de(d: dict) -> Optional[str]:
    """La clase de YOLO de un defecto sembrado (o detectado), o None."""
    t = d["tipo"]
    if t == "rayon":
        return "rayon_expuesto" if d.get("expuesto") else "rayon"
    return t if t in CLASES_IA else None


def asegurar_proyecto(root: Path) -> Project:
    root = Path(root).resolve()
    if (root / "project.yaml").exists():
        proj = load_project(root)
    else:
        proj = create_project(root.name, root.parent, target="Sorteo golden finger")
    nombres = [c.name for c in proj.classes]
    if nombres[:len(CLASES_IA)] != list(CLASES_IA):
        # las clases van en el orden de CLASES_IA: el índice es el de YOLO
        extra = [c for c in proj.classes if c.name not in CLASES_IA]
        proj.classes = [ClassDef(name=c, kind="nok", color=COLORES[c]) for c in CLASES_IA] + extra
    # la luz viene de un lado: en espejo un dent se ve como nódulo
    proj.train_args = dict(proj.train_args or {}, fliplr=0.0, flipud=0.0)
    proj.paths.create_all()
    proj.save()
    return proj


def etiquetas_tramo(cajas: list[tuple[int, tuple]], x0: int, w: int, h: int,
                    margen: float = 2.0, min_visible: float = 0.5) -> list[str]:
    """Líneas YOLO (clase cx cy w h normalizados) de las cajas que caen en el tramo."""
    out = []
    for c, (a, b, cc, dd) in cajas:
        a, b, cc, dd = a - margen, b - margen, cc + margen, dd + margen
        area = max(1e-6, (cc - a) * (dd - b))
        ia, ib = max(a, x0), max(b, 0)
        ic, idd = min(cc, x0 + w), min(dd, h)
        if ic <= ia or idd <= ib or (ic - ia) * (idd - ib) < min_visible * area:
            continue
        cx, cy = ((ia + ic) / 2 - x0) / w, ((ib + idd) / 2) / h
        out.append(f"{c} {cx:.6f} {cy:.6f} {(ic - ia) / w:.6f} {(idd - ib) / h:.6f}")
    return out


def pieza_entrenamiento(receta: dict, nombre_modelo: str, rng: np.random.Generator):
    """Una tablilla con 0 a 6 defectos de superficie (más que en producción:
    cada imagen enseña más), a veces con nick, peel off o falla de cinta."""
    modelo = receta["modelos"][nombre_modelo]
    defectos = []
    n = int(rng.choice([0, 1, 2, 3, 4, 5, 6], p=[.1, .15, .2, .2, .15, .1, .1]))
    tipos = [t for t in G.TIPOS_SUPERFICIE if t not in _SIN_ETIQUETA]
    for _ in range(n):
        t = tipos[rng.integers(len(tipos))]
        try:
            d = G.sembrar(modelo, receta, rng, tipo=t)
        except RuntimeError:
            continue
        # la mitad de los dent/nódulos/cobre, chicos: es lo que se escapa
        if t in ("dent", "nodulo", "cobre_expuesto", "punto_blanco") and rng.random() < 0.5:
            f = float(rng.uniform(0.4, 0.9))
            d["rx_mm"] = max(0.04, d["rx_mm"] * f)
            d["ry_mm"] = max(0.04, d["ry_mm"] * f)
        defectos.append(d)
    if rng.random() < 0.15:
        try:
            defectos.append(G.sembrar(modelo, receta, rng,
                                      tipo=_SIN_ETIQUETA[rng.integers(2)]))
        except RuntimeError:
            pass
    if rng.random() < 0.1:
        defectos.append(G.sembrar(modelo, receta, rng,
                                  tipo=G.TIPOS_KAPTON[rng.integers(len(G.TIPOS_KAPTON))]))
    px = ESCALA_IA * float(rng.uniform(0.92, 1.08))
    return G.generar(modelo, receta, defectos, rng, px_por_mm=px, nombre_modelo=nombre_modelo)


def construir(out: Path, recetas: list[dict], piezas: int = 1500,
              semilla: int = SEMILLA_BASE, progreso=None) -> Project:
    proj = asegurar_proyecto(out)
    p = proj.paths
    carpeta = p.raw_images / "sinteticas"
    carpeta.mkdir(parents=True, exist_ok=True)
    p.tagged_labels.mkdir(parents=True, exist_ok=True)
    idx = {c: i for i, c in enumerate(CLASES_IA)}
    modelos = [(r, m) for r in recetas for m in r["modelos"]]
    for k in range(piezas):
        rng = np.random.default_rng(semilla + k)
        receta, nombre = modelos[k % len(modelos)]
        esc = pieza_entrenamiento(receta, nombre, rng)
        cajas = [(idx[c], d["caja_px"]) for d in esc.verdad
                 if (c := clase_de(d)) is not None and "caja_px" in d]
        h, w = esc.img.shape[:2]
        for x0 in tramos(w):
            img = esc.img[:, x0:x0 + TRAMO]
            ruta = carpeta / f"gf_{semilla + k:08d}_{x0:05d}.jpg"
            cv2.imwrite(str(ruta), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lineas = etiquetas_tramo(cajas, x0, img.shape[1], h)
            # etiqueta vacía a propósito en tramos limpios: sin ellos el
            # modelo no aprende que el oro normal no es defecto
            p.label_file(ruta).write_text("\n".join(lineas) + ("\n" if lineas else ""),
                                          encoding="utf-8")
        if progreso:
            progreso(k + 1, piezas)
    return proj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Dataset sintético de golden finger")
    ap.add_argument("--out", required=True, help="carpeta del proyecto Eyve")
    ap.add_argument("--piezas", type=int, default=1500)
    ap.add_argument("--receta", action="append", default=[],
                    help="receta(s) JSON, o 'ejemplo'; sin ninguna, la de ejemplo")
    ap.add_argument("--semilla", type=int, default=SEMILLA_BASE)
    a = ap.parse_args(argv)
    recetas = [GR.receta_ejemplo() if r == "ejemplo" else GR.cargar_receta(r)
               for r in a.receta] or [GR.receta_ejemplo()]

    def ver(i, n):
        if i % 50 == 0 or i == n:
            print(f"\r  {i}/{n}", end="", flush=True)

    proj = construir(Path(a.out), recetas, a.piezas, a.semilla, ver)
    print(f"\n  {proj.raw_image_count()} tramos en {proj.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
