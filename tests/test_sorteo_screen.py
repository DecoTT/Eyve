# -*- coding: utf-8 -*-
"""
La pantalla de Sorteo, de punta a punta, como la usaría alguien en recepción:

  abre un lote (P/N, lote, date code, cantidad), inspecciona piezas
  simuladas, ve OK/NG con el motivo y la posición en el empaque, el conteo
  avanza, las NG dejan su foto, y al llegar a la cantidad el lote se cierra
  solo y deja su resumen.  Luego la misma pantalla con una carpeta de fotos.

No toca el config del usuario: `config.get` se sustituye para la receta y
la carpeta de registros.
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import customtkinter as ctk                                   # noqa: E402
from eyve.core import config                                  # noqa: E402
from eyve.i18n import set_language, t                         # noqa: E402
from eyve.ui import theme as T                                # noqa: E402

T.apply("dark")
set_language("es")

TMP = Path(tempfile.mkdtemp(prefix="eyve_sorteo_ui_"))
_real_get = config.get
config.get = lambda k, d=None: ({"sorteo_receta": "", "sorteo_dir": str(TMP)}.get(k)
                                if k in ("sorteo_receta", "sorteo_dir") else _real_get(k, d))
_real_set = config.set
config.set = lambda k, v: None

fails = []


def check(name, cond, extra=""):
    print(f"  {'OK  ' if cond else 'FALLA'}  {name} {extra}")
    if not cond:
        fails.append(name)


class FakeApp(ctk.CTk):
    def get_project(self):
        return None


app = FakeApp()
app.geometry("1500x900")
from eyve.ui.screens.sorteo_screen import SorteoScreen  # noqa: E402

scr = SorteoScreen(app, app)
scr.pack(fill="both", expand=True)
scr.on_show()
app.update()


def esperar(timeout=20.0):
    t0 = time.time()
    while (scr._ocupado or scr._pendiente is not None) and time.time() - t0 < timeout:
        app.update()
        time.sleep(0.02)
    for _ in range(3):
        app.update()


try:
    print("\n[1] Sin lote: inspecciona pero no registra")
    check("arranca con la receta de ejemplo", "Ejemplo" in scr._receta["nombre"])
    check("el menú de modelos trae los de la receta",
          list(scr._receta["modelos"])[0] == scr._modelo_menu.get())
    scr.siguiente()
    esperar()
    check("salió un veredicto", scr._veredicto.cget("text") in ("OK", "NG"),
          scr._veredicto.cget("text"))
    check("dice que no registra", t("sorteo_sin_registro") in scr._pos_lbl.cget("text"))
    check("se pintó la foto", scr._photo is not None)

    print("\n[2] Lote incompleto: no abre")
    scr.abrir_lote()
    check("sin P/N no hay lote", scr._lote is None)

    print("\n[3] Lote de 6 piezas")
    for k, v in (("pn", "PN-DEMO-01"), ("lt", "L2612"), ("dc", "2650"), ("cant", "6")):
        scr._campos[k].delete(0, "end")
        scr._campos[k].insert(0, v)
    scr.abrir_lote()
    check("el lote se abrió", scr._lote is not None and not scr._lote.cerrado)
    check("los datos del lote quedan bloqueados",
          scr._campos["pn"].cget("state") == "disabled")
    vistos = []
    for _ in range(6):
        scr.siguiente()
        esperar()
        vistos.append(scr._veredicto.cget("text"))
    L = scr._lote
    check("6 inspeccionadas", L.inspeccionadas == 6, str(L.inspeccionadas))
    check("OK + NG = 6", L.ok_count + L.ng_count == 6)
    check("lo que se vio es lo que se registró",
          vistos == [p.resultado for p in L.piezas], str(vistos))
    check("la posición de la 6 es arreglo 2, posición 3",
          (L.piezas[-1].arreglo, L.piezas[-1].posicion) == (2, 3))
    check("el conteo en pantalla dice 6 de 6", "6 de 6" in scr._conteo_lbl.cget("text"),
          scr._conteo_lbl.cget("text"))
    for p in L.piezas:
        if not p.ok:
            check(f"la NG {p.n} trae motivo y foto",
                  bool(p.motivos) and Path(p.imagen).exists(), str(p.motivos)[:80])
    check("la verdad sintética se muestra", "sembrado" in scr._verdad_lbl.cget("text"))

    print("\n[4] Al pedir la 7: el lote se cierra solo")
    scr.siguiente()
    esperar()
    check("el lote quedó cerrado", L.cerrado)
    d = L._dir()
    res = json.loads((d / "lote.json").read_text("utf-8"))
    check("resumen con P/N, lote y date code",
          (res["numero_parte"], res["lote"], res["date_code"]) == ("PN-DEMO-01", "L2612", "2650"))
    check("resumen OK/NG = lo contado", (res["ok"], res["ng"]) == (L.ok_count, L.ng_count))
    check("piezas.csv y resumen.csv", (d / "piezas.csv").exists() and (d / "resumen.csv").exists())

    print("\n[5] Carpeta de fotos")
    fotos = TMP / "fotos"
    fotos.mkdir()
    from eyve.demo import golden_finger as GD
    from eyve.modules import gf_receta as GR
    rec = GR.receta_ejemplo()
    m = rec["modelos"]["Ejemplo A"]
    rng = np.random.default_rng(3)
    cv2.imwrite(str(fotos / "a_limpia.png"), GD.generar(m, rec, [], rng).img)
    d_ = GD.sembrar(m, rec, rng, tipo="kapton_traslape")
    cv2.imwrite(str(fotos / "b_corta.png"), GD.generar(m, rec, [d_], rng).img)
    scr._modelo_menu.set("Ejemplo A")
    scr._on_modelo("Ejemplo A")
    scr.usar_carpeta(fotos)
    scr.siguiente()
    esperar()
    check("la foto limpia sale OK", scr._veredicto.cget("text") == "OK")
    scr.siguiente()
    esperar()
    check("la de cinta corta sale NG", scr._veredicto.cget("text") == "NG")
    check("y dice por qué", "Kapton" in scr._motivo_lbl.cget("text"),
          scr._motivo_lbl.cget("text"))
    check("se acaban las fotos", scr.siguiente() is False)

    print("\n[5b] REVISAR: junto al límite decide una persona")
    scr._receta["margen_revisar_pct"] = 100      # todo lo que tiene límite cae en duda
    scr._campos["lt"].configure(state="normal")
    scr._campos["lt"].delete(0, "end")
    scr._campos["lt"].insert(0, "L2613")
    scr.abrir_lote()
    L2 = scr._lote
    scr.usar_carpeta(fotos)
    scr.siguiente()
    esperar()
    check("la limpia sigue OK", scr._veredicto.cget("text") == "OK")
    check("y no pide revisión", scr._pz_revisar is None)
    scr.siguiente()
    esperar()
    check("la de cinta corta sale REVISAR", scr._veredicto.cget("text") == "REVISAR",
          scr._veredicto.cget("text"))
    check("dice qué mirar", "Kapton" in scr._motivo_lbl.cget("text"))
    check("enseña los botones de revisión", scr._pz_revisar is not None
          and scr._rev_ok_btn.winfo_manager() == "pack")
    check("cuenta una por revisar", L2.revisar_count == 1, str(L2.revisar_count))
    scr.resolver(False)
    check("la persona la marcó NG", L2.piezas[-1].resultado == "NG" and L2.ng_count == 1)
    check("ya no queda por revisar", L2.revisar_count == 0)
    check("los botones se van", scr._pz_revisar is None
          and scr._rev_ok_btn.winfo_manager() == "")
    filas = (L2._dir() / "piezas.csv").read_text("utf-8-sig")
    check("el registro guarda la revisión", "NG (revisada)" in filas, filas[-120:])
    check("su foto queda en revisar/", any((L2._dir() / "revisar").glob("*.jpg")))
    scr._receta["margen_revisar_pct"] = 0

    print("\n[5d] Ajuste: se guardan todas y la persona juzga cada una")
    scr._guardar_todas.set(True)
    scr._campos["lt"].configure(state="normal")
    scr._campos["lt"].delete(0, "end")
    scr._campos["lt"].insert(0, "L2614")
    scr.abrir_lote()
    L3 = scr._lote
    scr.usar_carpeta(fotos)
    scr.siguiente()
    esperar()
    check("la limpia sale OK", scr._veredicto.cget("text") == "OK")
    check("y aun así pide el juicio de la persona", scr._pz_revisar is not None)
    check("su foto sin dibujos queda en fotos/", (L3._dir() / "fotos" / "0001.jpg").exists())
    scr.resolver(False)
    check("la persona dice NG y vale eso", L3.piezas[0].resultado == "NG"
          and L3.piezas[0].maquina == "OK")
    cmp_ = L3.comparacion()
    check("el lote compara máquina y persona", cmp_["juzgadas"] == 1
          and cmp_["maquina_ok_persona_ng"] == 1, str(cmp_))
    scr._guardar_todas.set(False)
    from eyve.ui.screens.sorteo_screen import SorteoScreen
    plano = np.full((200, 300, 3), 128, np.uint8)
    rayado = plano.copy()
    rayado[::4] = 255
    check("la nitidez sube con el detalle",
          SorteoScreen.nitidez(rayado) > 10 * (SorteoScreen.nitidez(plano) + 1))

    print("\n[5c] La receta dice qué hace con la duda")
    from eyve.ui.screens.sorteo_screen import _texto_duda
    check("sin margen no dice nada", _texto_duda({}) == "")
    td = _texto_duda({"margen_revisar_incert": 1.5, "duda_va_a": "ng"})
    check("con margen por error de medir y NG lo dice",
          "1.5" in td and t("sorteo_duda_ng") in td, td)

    print("\n[6] Textos en los dos idiomas")
    from eyve.i18n.es import STRINGS as ES
    from eyve.i18n.en import STRINGS as EN
    claves = [k for k in ES if k.startswith("sorteo_") or k == "nav_sorteo"]
    check("todas las claves del sorteo están en inglés",
          all(k in EN for k in claves), str([k for k in claves if k not in EN]))
finally:
    scr.on_hide()
    app.destroy()
    config.get, config.set = _real_get, _real_set
    shutil.rmtree(TMP, ignore_errors=True)

print()
if fails:
    print(f"FALLARON {len(fails)}:")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("Todo bien.")
