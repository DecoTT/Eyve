"""
Polaridad con máscara como la corre Producción, contra un video REAL de cinta.

    python mascaras/simular_produccion.py <video> <modelo_yolo.pt> [cada] [desde_s]

A diferencia de medir_polaridad_real.py (que recorta directo de YOLO y sigue
las piezas por el paso de la cinta), aquí cada pieza pasa por lo mismo que en
la app: el InstanceTracker de Producción, el recorte con la caja de YOLO de
ESE cuadro (TrackedInstance.det_roi), las piezas para aprender juntadas solo
quietas (PolarityModule.juntar_cara), y el veredicto por votación
(PolarityModule.votar / cerrar cuando la pieza se va).

  - YOLO corre en todos los cuadros una sola vez y se guarda junto al video
    (en la carpeta temporal); `cada` simula a la app saltándose cuadros (1 = todos);
  - aprende con las primeras 14 piezas quietas desde `desde_s`, aprueba, y
    juzga TODAS las piezas que pasan después (las de aprender no cuentan);
  - cada pieza buena se juzga además girada 180 y 90 (recorte girado: en el
    carrete no hay piezas al revés).

Escribe mascaras/resultados/simular_produccion.json: solo cifras.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

import cv2
import numpy as np

from eyve.inference.tracker import InstanceTracker, RawDetection
from eyve.modules.polarity_module import PolarityModule


#: imágenes para revisar a ojo (traen la impresión real): fuera del repo
VER = Path(__import__("tempfile").gettempdir()) / "eyve_simular"


def detecciones(video: Path, modelo: str):
    import tempfile
    cache = Path(tempfile.gettempdir()) / f"eyve_det_{video.stem}_{video.stat().st_size}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return list(d["det"]), list(d["nombres"])
    from ultralytics import YOLO
    m = YOLO(modelo)
    cap = cv2.VideoCapture(str(video))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = m.predict(f, conf=0.5, verbose=False)[0]
        out.append(np.array([[*b, c, k] for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                                           r.boxes.cls.tolist())], np.float32).reshape(-1, 6))
    nombres = [m.names[i] for i in range(len(m.names))]
    np.savez_compressed(cache, det=np.array(out, dtype=object), nombres=np.array(nombres))
    return out, nombres


def corto(txt: str) -> str:
    return txt.split("  ")[0].split(" (")[0]


def main():
    video, modelo = Path(sys.argv[1]), sys.argv[2]
    cada = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    desde = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    dets, nombres = detecciones(video, modelo)
    VER.mkdir(exist_ok=True)
    for x in VER.glob("*.png"):
        x.unlink()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ini = int(desde * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ini)
    trk = InstanceTracker()
    mod = PolarityModule()
    mod.target_class = "IC"
    mod.set_method("mascara")
    buf, usados, cand = [], set(), {}
    m = None
    res = dict(video=video.name, cada=cada, desde_s=desde)
    decid, pend = {}, set()
    vida = {}
    giros = (0, 180, 90)
    t_apr = None
    for i in range(ini, len(dets)):
        ok, f = cap.read()
        if not ok:
            break
        if (i - ini) % cada:
            continue
        raw = [RawDetection(nombres[int(k)], float(c), int(x1), int(y1), int(x2), int(y2))
               for x1, y1, x2, y2, c, k in dets[i]]
        tracks = trk.update(raw, f)
        if m is None:
            mod.juntar_cara(tracks, f, buf, usados, cand)
            if len(buf) >= mod.CARA_PIEZAS:
                m = mod.aprender_cara(buf)
                inf = m.informe
                res["aprender"] = dict(segundo=round(i / fps, 1), piezas=inf.piezas, descartadas=inf.descartadas,
                                       parecido=round(inf.parecido, 3), avisos=inf.avisos,
                                       alertas=getattr(inf, "alertas", []),
                                       anclas=[(a.nombre, a.caja, a.activa) for a in m.anclas])
                print(json.dumps(res["aprender"], ensure_ascii=False), flush=True)
                if m._media is None:
                    break
                m.aprobar("simulacion")
                t_apr = i
                cv2.imwrite(str(VER / "cara.png"), m.vista(buf[-1], lado=220))
            continue
        for tr in tracks:
            if tr.label != "IC" or not tr.confirmed or tr.id in usados:
                continue
            roi = tr.det_roi(f)
            if roi is None:
                continue
            v = vida.setdefault(tr.id, [i, i, tr.det_bbox[0], tr.det_bbox[0]])
            v[1], v[3] = i, tr.det_bbox[0]
            for g in giros:
                key = (g, tr.id)
                if key in decid:
                    continue
                pend.add(key)
                r = mod.votar(key, np.ascontiguousarray(np.rot90(roi, -(g // 90))))
                if r is not None:
                    decid[key] = r
                    pend.discard(key)
                    if g == 0 and r.is_correct is not True and len(list(VER.glob("mal_*.png"))) < 12:
                        cv2.imwrite(str(VER / f"mal_{tr.id}.png"), roi)
        for tr in trk.last_expired:
            for g in giros:
                key = (g, tr.id)
                if key in pend and key not in decid:
                    r = mod.cerrar(key)
                    if r is not None:
                        decid[key] = r
                    pend.discard(key)
    for key in list(pend):
        if key not in decid:
            r = mod.cerrar(key)
            if r is not None:
                decid[key] = r
    for g in giros:
        c = Counter(corto(r.verdict_text) for (gg, _), r in decid.items() if gg == g)
        res[f"giro_{g}"] = dict(c)
    res["piezas_juzgadas"] = sum(1 for (g, _) in decid if g == 0)
    # las buenas que no salieron OK: cuántos cuadros vivió su track y por dónde pasó
    res["buenas_no_ok"] = [dict(track=k, cuadros=vida[k][1] - vida[k][0] + 1, x_desde=int(vida[k][2]),
                                x_hasta=int(vida[k][3]), dijo=corto(r.verdict_text))
                           for (g, k), r in sorted(decid.items()) if g == 0 and r.is_correct is not True and k in vida]
    if t_apr is not None:
        res["segundos_juzgados"] = round((len(dets) - t_apr) / fps, 1)
    out = AQUI / "resultados" / "simular_produccion.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "aprender"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f} s")
