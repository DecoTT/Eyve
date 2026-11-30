"""
Polaridad con máscara contra un video REAL de cinta con IC.

    python mascaras/medir_polaridad_real.py <video_cinta_llena> <modelo_yolo.pt>
                                            [video_pockets_vacios] [cada]

El modelo es el YOLO del proyecto de la cinta (clases "IC" y "Pocket").  Se
corre cada `cada` cuadros (15 por omisión), se recorta cada IC como lo hace
el tracker de Producción y se sigue cada pieza por el corrimiento de la
cinta (paso constante entre pockets).

  - aprende con 14 piezas DISTINTAS del primer 30 % del video (el cuadro más
    nítido de cada una), como lo haría quien aprende en la línea;
  - juzga el resto, cuadro por cuadro y por pieza con la votación de
    Producción (PolarityModule.votar: deciden los cuadros claros);
  - las piezas al revés y giradas se hacen girando el recorte real (en el
    carrete no hay piezas al revés): la impresión es real, la luz no;
  - los pockets vacíos salen del segundo video, si se da.

Escribe mascaras/resultados/polaridad_real.json: solo cifras, ni imágenes ni
textos de las piezas.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

import cv2
import numpy as np

from eyve.modules import mascara_cara as mc
from eyve.modules.polarity_module import PolarityModule


def recortes(video, modelo, cada, clase):
    from ultralytics import YOLO
    m = YOLO(modelo)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(0, n, cada):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        r = m.predict(f, conf=0.5, verbose=False)[0]
        fh, fw = f.shape[:2]
        for b, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            if r.names[int(cl)].lower() != clase:
                continue
            x1, y1, x2, y2 = (int(v) for v in b)
            if x1 < 8 or x2 > fw - 8:
                continue                         # cortada por la orilla
            pad = max(4, min(x2 - x1, y2 - y1) // 10)     # como el tracker
            roi = f[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad].copy()
            g = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (120, 120))
            out.append(dict(frame=i, x=x1, im=roi, nit=float(cv2.Laplacian(g, cv2.CV_64F).var())))
    return out


def piezas(rois):
    """Sigue cada pieza: la cinta corre a paso constante entre pockets."""
    por = defaultdict(list)
    for o in rois:
        por[o["frame"]].append(o)
    frames = sorted(por)
    xs = sorted(o["x"] for o in por[frames[0]])
    paso = float(np.median(np.diff(xs))) if len(xs) > 1 else 300.0
    cum = {frames[0]: 0.0}
    for a, b in zip(frames, frames[1:]):
        xa = [o["x"] for o in por[a]]
        xb = [o["x"] for o in por[b]]
        mejor = (0, 0.0)
        for i in xa:
            for j in xb:
                d = i - j
                if -30 <= d < paso - 30:
                    k = sum(any(abs(x2 + d - x1) < 20 for x2 in xb) for x1 in xa)
                    if k > mejor[0]:
                        mejor = (k, d)
        cum[b] = cum[a] + mejor[1]
    out = defaultdict(list)
    for o in rois:
        out[int(round((o["x"] - cum[o["frame"]]) / paso))].append(o)
    return out, paso


def main():
    video, modelo = sys.argv[1], sys.argv[2]
    vacios = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].isdigit() else None
    cada = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 15
    rois = recortes(video, modelo, cada, "ic")
    pz, paso = piezas(rois)
    corte = int(max(o["frame"] for o in rois) * 0.3)
    prim = [v for _, v in sorted(pz.items()) if max(o["frame"] for o in v) < corte]
    apr = [max(v, key=lambda o: o["nit"])["im"] for v in prim[:14]]
    prueba = {k: sorted(v, key=lambda o: o["frame"]) for k, v in pz.items()
              if min(o["frame"] for o in v) >= corte}
    res = dict(recortes=len(rois), piezas_prueba=len(prueba), paso_px=round(paso, 1), cada=cada)

    m = mc.MascaraCara(nombre="v1")
    inf = m.aprender(apr)
    m.aprobar("medicion")
    res["anclas"] = [(a.nombre, a.tipo, a.activa) for a in m.anclas]
    res["aprender"] = dict(piezas=inf.piezas, descartadas=inf.descartadas, avisos=inf.avisos)
    mod = PolarityModule()
    mod.cara.versiones.append(m)
    mod.set_method("mascara")
    for giro in (0, 180, 90, 270):
        cuadro, pieza, cuadros_al_decidir = Counter(), Counter(), []
        for k, v in prueba.items():
            fin = None
            for n, o in enumerate(v, 1):
                im = np.ascontiguousarray(np.rot90(o["im"], -(giro // 90)))
                cuadro[m.juzgar(im).veredicto] += 1
                if fin is None:
                    fin = mod.votar((giro, k), im)
                    if fin is not None:
                        cuadros_al_decidir.append(n)
            if fin is None:
                fin = mod.cerrar((giro, k))       # la pieza se fue sin decidir
            pieza[fin.verdict_text.split("  ")[0].split(" (")[0]] += 1
        res[f"giro_{giro}"] = dict(por_cuadro=dict(cuadro), por_pieza=dict(pieza),
                                   cuadros_para_decidir_mediana=float(np.median(cuadros_al_decidir)) if cuadros_al_decidir else None)
    if vacios:
        po = recortes(vacios, modelo, cada, "pocket")
        res["pockets_vacios"] = dict(Counter(m.juzgar(o["im"]).veredicto for o in po))
    out = AQUI / "resultados" / "polaridad_real.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
