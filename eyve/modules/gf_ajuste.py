"""
Fotos reales de golden finger al proyecto de entrenamiento, pre-etiquetadas.

Con «Guardar todas las fotos» el sorteo deja en `<lote>/fotos/` la foto sin
dibujos de cada pieza.  Esto las pasa al proyecto Eyve del detector (el
mismo del dataset sintético, `eyve.demo.gf_dataset`):

1. inspecciona cada foto (clásico + IA, si la receta la trae) para ubicar la
   tira, enderezarla y medir su escala;
2. la lleva a la escala de la IA (40 px/mm) y la corta en los mismos tramos
   que el dataset sintético;
3. escribe como etiqueta lo que encontró la inspección (pre-etiqueta).

Después una persona abre el proyecto en **Etiquetado** y corrige: borra lo
que no es defecto, dibuja lo que faltó, cambia la clase.  Y se reentrena
desde **Entrenamiento** partiendo del modelo actual: el dataset sintético más
las reales.  Las fotos reales van en `raw/images/reales/`.

    python -m eyve.modules.gf_ajuste --proyecto <proyecto> --fotos <lote>/fotos \\
        --receta receta.json --modelo "Modelo 1"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from eyve.modules import gf_ia as GIA
from eyve.modules import gf_receta as GR
from eyve.modules.golden_finger import InspectorGF

_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def importar(proyecto: Path, fotos: Path, receta: dict, modelo: str,
             prefijo: str = "", progreso=None) -> dict:
    from eyve.core.project_manager import load_project
    from eyve.demo.gf_dataset import CLASES_IA, clase_de, etiquetas_tramo
    proj = load_project(Path(proyecto).resolve())
    p = proj.paths
    destino = p.raw_images / "reales"
    destino.mkdir(parents=True, exist_ok=True)
    p.tagged_labels.mkdir(parents=True, exist_ok=True)
    idx = {c: i for i, c in enumerate(proj.class_names)}
    falta = [c for c in CLASES_IA if c not in idx]
    if falta:
        raise ValueError(f"el proyecto no tiene las clases {falta}: ¿es el de golden finger?")
    insp = InspectorGF(receta, modelo)
    archivos = sorted(f for f in Path(fotos).iterdir() if f.suffix.lower() in _EXT)
    prefijo = prefijo or Path(fotos).resolve().parent.name
    cuenta = {"fotos": len(archivos), "tramos": 0, "cajas": 0, "no_ubicadas": []}
    for k, f in enumerate(archivos):
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        res = insp.inspeccionar(img) if img is not None else None
        if res is None or not res.ubicada:
            cuenta["no_ubicadas"].append(f.name)
            continue
        fac = GIA.ESCALA_IA / res.px_por_mm
        vista = cv2.resize(res.img, None, fx=fac, fy=fac,
                           interpolation=cv2.INTER_AREA if fac < 1 else cv2.INTER_LINEAR)
        cajas = []
        for h in res.hallazgos:
            c = clase_de(h)
            if c is None or "bbox" not in h:
                continue
            x, y, w, hh = h["bbox"]
            cajas.append((idx[c], (x * fac, y * fac, (x + w) * fac, (y + hh) * fac)))
        H, W = vista.shape[:2]
        for x0 in GIA.tramos(W):
            tramo = vista[:, x0:x0 + GIA.TRAMO]
            ruta = destino / f"{prefijo}_{f.stem}_{x0:05d}.jpg"
            cv2.imencode(".jpg", tramo, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(ruta))
            lineas = etiquetas_tramo(cajas, x0, tramo.shape[1], H)
            p.label_file(ruta).write_text("\n".join(lineas) + ("\n" if lineas else ""),
                                          encoding="utf-8")
            cuenta["tramos"] += 1
            cuenta["cajas"] += len(lineas)
        if progreso:
            progreso(k + 1, len(archivos))
    return cuenta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fotos reales al proyecto del detector")
    ap.add_argument("--proyecto", required=True)
    ap.add_argument("--fotos", required=True, help="carpeta con las fotos (p. ej. <lote>/fotos)")
    ap.add_argument("--receta", help="receta JSON (sin ella, la de ejemplo)")
    ap.add_argument("--modelo", required=True, help="modelo de tablilla de la receta")
    ap.add_argument("--prefijo", default="", help="prefijo de los nombres (por defecto, el lote)")
    a = ap.parse_args(argv)
    receta = GR.cargar_receta(a.receta) if a.receta else GR.receta_ejemplo()
    c = importar(Path(a.proyecto), Path(a.fotos), receta, a.modelo, a.prefijo)
    print(f"{c['fotos']} fotos → {c['tramos']} tramos con {c['cajas']} pre-etiquetas")
    if c["no_ubicadas"]:
        print(f"sin ubicar (no entran): {', '.join(c['no_ubicadas'])}")
    print("Siguiente: abrir el proyecto en Etiquetado, corregir, y reentrenar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
