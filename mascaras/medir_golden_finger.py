"""
Mide la inspección de golden finger contra tablillas sintéticas con verdad.

    python mascaras/medir_golden_finger.py                      receta de ejemplo, dev
    python mascaras/medir_golden_finger.py --receta R.json --set holdout --n 400
    python mascaras/medir_golden_finger.py --guardar-malas DIR  guarda las que falla

Conjuntos con semillas que no se cruzan:
    dev      semillas 0..       (con estas se ajustaron los umbrales)
    holdout  semillas 900000..  (NO se usaron para ajustar: son las que cuentan)
    holdout2 semillas 950000..  (otro sin usar, para medir después de corregir
             algo que salió en el primero sin ajustar contra él)

Qué cuenta:
  - por PIEZA: aciertos, falsos rechazos (OK verdadera que sale NG) y
    escapes (NG verdadera que sale OK);
  - por DEFECTO sembrado: si se encontró uno del mismo tipo cerca, y si su
    veredicto coincide;
  - el error de la medida (mm) en lo encontrado;
  - aparte, las piezas cuyo defecto está a ±15 % del límite: ahí un error de
    medida de un pixel cambia el veredicto, y conviene verlo por separado.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eyve.modules import gf_receta as GR                    # noqa: E402
from eyve.modules.golden_finger import InspectorGF, dibujar, veredicto_de  # noqa: E402
from eyve.demo import golden_finger as G                    # noqa: E402

SEMILLA = {"dev": 0, "holdout": 900000, "holdout2": 950000}
#: tipos que se cuentan como "el mismo" al casar lo sembrado con lo hallado
FAMILIA = {"nodulo": {"nodulo", "dent"}, "dent": {"dent", "nodulo"}}


def _limite(d: dict, receta: dict):
    """El límite que decide este defecto, para saber si está cerca de él."""
    t, z = d["tipo"], d.get("zona")
    if t.startswith("kapton_"):
        if t == "kapton_traslape":
            return d["traslape_mm"], receta["kapton"]["traslape_min_mm"]
        if t == "kapton_borde":
            return d["sobresale_mm"], receta["kapton"]["sobresale_borde_max_mm"]
        return None
    r = receta["reglas"].get(t, {}).get(z)
    if isinstance(r, dict):
        if "max_mm" in r:
            return d.get("diam_mm", d.get("largo_mm")), r["max_mm"]
        if "max_pct_lado" in r:
            return max(d["pct_lado"], d["pct_prof"]), r["max_pct_lado"]
        if "ancho_max_mm" in r and not d.get("expuesto"):
            return d["ancho_mm"], r["ancho_max_mm"]
        if "exposicion_max_pct_area" in r and d.get("expuesto"):
            return d["pct_area"], r["exposicion_max_pct_area"]
    return None


def cerca_del_limite(d, receta, banda=0.15) -> bool:
    lim = _limite(d, receta)
    if not lim or lim[1] == 0:
        return False
    v, l = lim
    return abs(v - l) <= banda * l


def casar(verdad: list, hallados: list, s: float) -> list:
    """Para cada sembrado, el hallazgo que le corresponde (o None)."""
    usados = set()
    out = []
    for d in verdad:
        fam = FAMILIA.get(d["tipo"], {d["tipo"]})
        mejor, dist_mejor = None, 1e9
        for k, h in enumerate(hallados):
            if k in usados or h["tipo"] not in fam:
                continue
            if d["tipo"].startswith("kapton_"):
                dist = 0.0
            else:
                if "cx_px" not in h or "cx_px" not in d:
                    continue
                dist = float(np.hypot(h["cx_px"] - d["cx_px"], h["cy_px"] - d["cy_px"])) / s
                if dist > 0.9:
                    continue
            if dist < dist_mejor:
                mejor, dist_mejor = k, dist
        if mejor is not None:
            usados.add(mejor)
        out.append(mejor)
    return out


def tres_vias(hallazgos: list, receta: dict, margen: float, k_incert: float = 0.0,
              va_a: str = "revisar") -> str:
    """
    OK / REVISAR / NG de una pieza con ese margen (% del límite, o k veces la
    incertidumbre si k > 0) y esa política de duda, sin volver a inspeccionar.
    """
    hs = []
    for h in hallazgos:
        c = dict(h)
        GR.aplicar_duda(c, receta, GR.dudoso(c, receta, 0 if k_incert else margen, k_incert), va_a)
        hs.append(c)
    ok, rev = veredicto_de(hs)
    return "OK" if ok else ("REVISAR" if rev else "NG")


def _config(c: str) -> tuple[float, float]:
    """'10' -> 10 % del límite; 'u1.5' -> 1.5 veces la incertidumbre."""
    return (0.0, float(c[1:])) if c.startswith("u") else (float(c), 0.0)


def correr(receta: dict, conjunto: str, n: int, guardar: Path | None = None,
           modelos: list[str] | None = None, px_por_mm: float | None = None,
           margenes: tuple = ("0", "10", "15")) -> dict:
    modelos = modelos or list(receta["modelos"])
    insp = {mn: InspectorGF(receta, mn) for mn in modelos}
    base = SEMILLA[conjunto]
    piezas = Counter()
    por_tipo = defaultdict(Counter)
    errores_med = defaultdict(list)
    #: error en las unidades de la regla (mm, % del lado, % del área), por
    #: tipo: de aquí sale la incertidumbre que usa REVISAR
    errores_regla = defaultdict(list)
    errores_zona = defaultdict(list)
    confusion = Counter()
    malas = []
    t_ms = []
    tres = {(m, va): Counter() for m in margenes for va in GR.DUDA_OPCIONES}
    for k in range(n):
        rng = np.random.default_rng(base + k)
        mn = modelos[k % len(modelos)]
        esc = G.pieza_al_azar(receta, mn, rng, px_por_mm=px_por_mm)
        res = insp[mn].inspeccionar(esc.img)
        t_ms.append(res.ms)
        # las cifras de siempre: sin margen (lo que diga la receta va aparte)
        res.ok = all(h["ok"] for h in res.hallazgos)
        for (m, va), cn in tres.items():
            pct, ku = _config(m)
            cn[("OK" if esc.ok else "NG", tres_vias(res.hallazgos, receta, pct, ku, va))] += 1
        borde = any(cerca_del_limite(d, receta) for d in esc.verdad)
        clave = "cerca_limite" if borde else "claras"
        piezas[f"{clave}_n"] += 1
        piezas["n"] += 1
        if esc.ok == res.ok:
            piezas["aciertos"] += 1
            piezas[f"{clave}_aciertos"] += 1
        elif esc.ok and not res.ok:
            piezas["falso_rechazo"] += 1
            piezas[f"{clave}_falso_rechazo"] += 1
        else:
            piezas["escape"] += 1
            piezas[f"{clave}_escape"] += 1
        piezas["ok_verdad"] += esc.ok
        piezas["ng_verdad"] += (not esc.ok)

        pares = casar(esc.verdad, res.hallazgos, esc.px_por_mm)
        for d, kh in zip(esc.verdad, pares):
            c = por_tipo[d["tipo"]]
            c["sembrados"] += 1
            c["ng_verdad"] += (not d["ok"])
            if kh is None:
                confusion[(d["tipo"], "—")] += 1
                if not d["ok"]:
                    c["ng_no_visto"] += 1
                continue
            h = res.hallazgos[kh]
            c["encontrados"] += 1
            confusion[(d["tipo"], h["tipo"])] += 1
            c["veredicto_igual"] += (h["ok"] == d["ok"])
            mv, mh = GR.medida_principal(d), GR.medida_principal(h)
            if mv is not None and mh is not None:
                errores_med[d["tipo"]].append(mh - mv)
            if h["tipo"] == d["tipo"] and h.get("zona") == d.get("zona") \
                    and bool(h.get("expuesto")) == bool(d.get("expuesto")):
                rv, rh = GR.medida_y_limite(d, receta), GR.medida_y_limite(h, receta)
                if rv is not None and rh is not None:
                    errores_regla[d["tipo"]].append(rh[0] - rv[0])
                    errores_zona[f'{d["tipo"]}|{d.get("zona")}'].append(rh[0] - rv[0])
        # lo hallado que no corresponde a nada sembrado
        sobra = [h for j, h in enumerate(res.hallazgos) if j not in set(p for p in pares if p is not None)]
        for h in sobra:
            por_tipo[h["tipo"]]["falsos_hallazgos"] += 1
            if not h["ok"]:
                por_tipo[h["tipo"]]["falsos_hallazgos_ng"] += 1
        if esc.ok != res.ok:
            malas.append({"semilla": base + k, "modelo": mn, "verdad_ok": esc.ok,
                          "verdad": [d["motivo"] for d in esc.verdad],
                          "eyve": res.resumen()})
            if guardar:
                guardar.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(guardar / f"{base + k}.png"),
                            np.vstack([esc.img, dibujar(res)]) if res.img is not None
                            and res.img.shape == esc.img.shape else esc.img)
    tipos = {}
    for t, c in por_tipo.items():
        e = errores_med.get(t, [])
        tipos[t] = dict(c)
        if e:
            tipos[t]["error_medida_mm_mediana"] = float(np.median(np.abs(e)))
            tipos[t]["error_medida_mm_sesgo"] = float(np.median(e))
        er = errores_regla.get(t, [])
        if er:
            tipos[t]["error_regla_p90"] = float(np.percentile(np.abs(er), 90))
            tipos[t]["error_regla_mediana"] = float(np.median(np.abs(er)))
            tipos[t]["error_regla_sesgo"] = float(np.median(er))
            tipos[t]["error_regla_n"] = len(er)
    return {
        "receta": receta.get("nombre"), "conjunto": conjunto, "n": n,
        "modelos": modelos,
        "piezas": dict(piezas),
        "exactitud": piezas["aciertos"] / max(1, piezas["n"]),
        "tasa_falso_rechazo": piezas["falso_rechazo"] / max(1, piezas["ok_verdad"]),
        "tasa_escape": piezas["escape"] / max(1, piezas["ng_verdad"]),
        "por_tipo": tipos,
        "confusion": {f"{a} -> {b}": v for (a, b), v in sorted(confusion.items())},
        "ms_mediana": float(np.median(t_ms)) if t_ms else 0,
        "px_por_mm": px_por_mm or receta.get("px_por_mm_nominal", 40.0),
        "revisar": {f"{m}|{va}": {f"{v}->{e}": c for (v, e), c in sorted(cn.items())}
                    for (m, va), cn in tres.items()},
        "errores_regla": {k: [float(x) for x in v] for k, v in errores_zona.items()},
        "malas": malas,
    }


def imprimir(r: dict) -> None:
    p = r["piezas"]
    print(f"\nReceta: {r['receta']}  conjunto: {r['conjunto']}  piezas: {r['n']}  "
          f"{1000 / r['px_por_mm']:.0f} µm/px  ({r['ms_mediana']:.0f} ms/pieza)")
    print(f"  verdad: {p.get('ok_verdad', 0)} OK, {p.get('ng_verdad', 0)} NG")
    print(f"  exactitud {100 * r['exactitud']:.1f} %   falsos rechazos "
          f"{p.get('falso_rechazo', 0)} ({100 * r['tasa_falso_rechazo']:.1f} % de las OK)   "
          f"escapes {p.get('escape', 0)} ({100 * r['tasa_escape']:.1f} % de las NG)")
    for c in ("claras", "cerca_limite"):
        nn = p.get(f"{c}_n", 0)
        if nn:
            print(f"    {c:13s} {nn:4d} piezas: {100 * p.get(f'{c}_aciertos', 0) / nn:5.1f} % "
                  f"aciertos, {p.get(f'{c}_falso_rechazo', 0)} FR, {p.get(f'{c}_escape', 0)} esc")
    print(f"\n  {'tipo':18s} sembr  hall  verd=  NGnovisto  falsos(NG)  err_mm")
    for t in G.TIPOS:
        c = r["por_tipo"].get(t, {})
        if not c:
            continue
        print(f"  {t:18s} {c.get('sembrados', 0):5d} {c.get('encontrados', 0):5d} "
              f"{c.get('veredicto_igual', 0):5d} {c.get('ng_no_visto', 0):9d} "
              f"{c.get('falsos_hallazgos', 0):6d}({c.get('falsos_hallazgos_ng', 0)})  "
              f"{c.get('error_medida_mm_mediana', float('nan')):.3f}")
    print("\n  la duda junto al límite (margen: % del límite, o uK = K veces la incertidumbre):")
    print(f"  {'margen':>8s} │ {'a revisar':>9s} {'f.rech':>6s} {'escapes':>7s} │ "
          f"en duda→NG {'f.rech':>6s} {'escapes':>7s} │ en duda→OK {'f.rech':>6s} {'escapes':>7s}")
    p = r["piezas"]
    nok, nng = max(1, p.get("ok_verdad", 0)), max(1, p.get("ng_verdad", 0))
    margenes = list(dict.fromkeys(k.split("|")[0] for k in r["revisar"]))
    for m in margenes:
        cols = []
        for va in GR.DUDA_OPCIONES:
            c = r["revisar"][f"{m}|{va}"]
            g = lambda k: c.get(k, 0)                               # noqa: E731
            fr, es = 100 * g("OK->NG") / nok, 100 * g("NG->OK") / nng
            if va == "revisar":
                rev = 100 * (g("OK->REVISAR") + g("NG->REVISAR")) / max(1, r["n"])
                cols.append(f"{rev:8.1f}% {fr:5.1f}% {es:6.1f}%")
            else:
                cols.append(f"{'':10s} {fr:5.1f}% {es:6.1f}%")
        etq = m if m.startswith("u") else m + " %"
        print(f"  {etq:>8s} │ " + " │ ".join(cols))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receta")
    ap.add_argument("--set", default="dev", choices=list(SEMILLA))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--guardar-malas")
    ap.add_argument("--json")
    ap.add_argument("--px-mm", type=float, help="resolución de la escena (40 = 25 µm/px)")
    ap.add_argument("--ia", help="pesos del detector entrenado (best.pt); 'no' lo apaga")
    ap.add_argument("--ia-conf", type=float, default=0.35, help="confianza para un hallazgo nuevo")
    ap.add_argument("--ia-conf-tipo", type=float, default=0.5,
                    help="confianza para cambiar el tipo de un hallazgo del clásico")
    ap.add_argument("--margenes", default="0,10,15",
                    help="márgenes de duda a comparar: N = N %% del límite, uK = K "
                         "veces la incertidumbre del defecto (p. ej. 0,10,u1,u2)")
    a = ap.parse_args()
    receta = GR.cargar_receta(a.receta) if a.receta else GR.receta_ejemplo()
    if a.ia == "no":
        receta.pop("detector_ia", None)
    elif a.ia:
        receta["detector_ia"] = {"modelo": str(Path(a.ia).resolve()), "conf": a.ia_conf,
                                 "conf_tipo": a.ia_conf_tipo}
    t0 = time.time()
    r = correr(receta, a.set, a.n, Path(a.guardar_malas) if a.guardar_malas else None,
               px_por_mm=a.px_mm, margenes=tuple(a.margenes.split(",")))
    imprimir(r)
    print(f"\n  {time.time() - t0:.0f} s")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, ensure_ascii=False), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
