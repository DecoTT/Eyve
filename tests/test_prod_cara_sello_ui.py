# -*- coding: utf-8 -*-
"""
Polaridad con máscara y sello de la cinta, vistos desde Producción.

Se maneja la PANTALLA como lo haría el operador: método "mascara", aprender
con piezas que pasan (una por track), la ventana de revisar con su nombre y
Aprobar; dibujar la franja, duplicar, aprender, aprobar.  Después: que una
pieza al revés y un hueco en el sello vetan el cuadro, y que todo viaja con
el job y vuelve a la pantalla.
"""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("YOLO_OFFLINE", "1")

fails = []


def check(name, cond, extra=""):
    print(f"  {'OK  ' if cond else 'FALLA'}  {name} {extra}")
    if not cond:
        fails.append(name)


from eyve.inference import detector as _det
_det.VideoSource.start = lambda self: False
_det.VideoSource.stop = lambda self: None
_det.VideoSource.read = lambda self: None
from eyve.ui.screens import production_screen as _ps
_ps.ProductionScreen._try_autoload_model = lambda self: None
_ps.ProductionScreen._auto_start_preview = lambda self: None
from eyve.ui.screens import demo_screen as _ds
_ds.DemoScreen._load_model = lambda self: None
from eyve.core import updater as _U
_U.check_async = lambda cb: None

import customtkinter as ctk
import numpy as np

from eyve.core import job as J
from eyve.core.project_manager import ClassDef, create_project
from eyve.demo import cinta_ic as ci
from eyve.production.ok_nok_logic import InspectionResult, InspectionStatus
from eyve.ui.app import EyveApp

TMP = Path(tempfile.mkdtemp(prefix="eyve_cara_ui_"))
proj = create_project("CaraUI", TMP)
proj.classes = [ClassDef(name="IC", kind="ok")]
proj.save()
app = EyveApp()
app.geometry("1280x900+40+40")
app.set_project(proj)
app.navigate("nav_production")


def settle(n=3):
    for _ in range(n):
        app.update()
        app.update_idletasks()


settle(5)
scr = app._screens["nav_production"]
scr._pro_ok = True


from eyve.inference.tracker import RawDetection, TrackedInstance


def track(caja, moviendo=0, veces=1):
    """Un track del tracker de la app: confirmado, visto `veces` cuadros."""
    x1, y1, x2, y2 = caja
    tr = TrackedInstance(RawDetection("IC", 0.9, x1 - moviendo, y1, x2 - moviendo, y2))
    tr.confirmed = True
    for k in range(veces):
        tr.update(RawDetection("IC", 0.9, x1 - moviendo * (veces - 1 - k), y1,
                               x2 - moviendo * (veces - 1 - k), y2))
    return tr


def ventana():
    tops = [w for w in scr.winfo_children() if isinstance(w, ctk.CTkToplevel)]
    return tops[-1] if tops else None


def aprobar_en(top, quien="Ana"):
    entradas, botones = [], []

    def junta(w):
        for c in w.winfo_children():
            if isinstance(c, ctk.CTkEntry):
                entradas.append(c)
            elif isinstance(c, ctk.CTkButton):
                botones.append(c)
            junta(c)
    junta(top)
    entradas[-1].insert(0, quien)
    next(b for b in botones if b.cget("text") in ("Aprobar", "Approve")).invoke()


print("\n[1] Polaridad con máscara desde la pantalla")
scr._pol_class.set("IC")
scr._pol_method.set("mascara")
scr._on_pol_method_change("mascara")
settle()
check("aparecen los controles de la cara", scr._cara_box.winfo_ismapped())
scr._cara_learn_click()
check("aprender enciende Polaridad", scr._polarity.enabled and scr._pol_var.get())
c = ci.CintaIC(61)
frame = c.escena("bueno", 0).img
# una pieza que se mueve (la cinta corriendo) no se junta, aunque pase muchas veces
e = c.escena("bueno", 0)
mov = track(e.caja, moviendo=9, veces=2)
for _ in range(6):
    scr._cara_tick(e.img, [mov])
check("la pieza en movimiento no se junta", len(scr._cara_buf) == 0, str(len(scr._cara_buf)))
for i in range(scr._polarity.CARA_PIEZAS + 4):
    e = c.escena("bueno", 0)
    tr = track(e.caja, veces=2)
    # quieta: se toma después de unas detecciones, y una sola vez por track
    for _ in range(scr._polarity.CARA_VECES + 2):
        scr._cara_tick(e.img, [tr, tr])
    if i == 0:
        check("la pieza quieta se junta una vez", len(scr._cara_buf) == 1, str(len(scr._cara_buf)))
t0 = time.time()
while scr._cara_listo in (None, "pensando") and time.time() - t0 < 60 and ventana() is None:
    time.sleep(0.1)
    scr._cara_tick(frame, [])
    settle(1)
settle()
top = ventana()
check("se abre la ventana de revisar", top is not None)
check("hay versión por aprobar", len(scr._polarity.cara.versiones) == 1
      and not scr._polarity.cara.versiones[0].lista)
aprobar_en(top, "Ana")
settle()
check("queda aprobada por quien la aprobó", scr._polarity.cara.listas
      and scr._polarity.cara.listas[0].aprobada_por == "Ana")
e = c.escena("bueno", 180)
res = scr._polarity.analyze_roi(track(e.caja).det_roi(e.img))
check("una pieza al revés es NO OK", res.is_correct is False, res.verdict_text)
e = c.escena("bueno", 0)
res = scr._polarity.analyze_roi(track(e.caja).det_roi(e.img))
check("una buena es OK", res.is_correct is True, res.verdict_text)

# una máscara que salió mal: aviso en rojo y Aprobar apagado hasta marcar
crops = []
for _ in range(scr._polarity.CARA_PIEZAS):
    e = c.escena("bueno", 0)
    crops.append(track(e.caja).det_roi(e.img))
mala = scr._polarity.aprender_cara(crops)
mala.informe.alertas.append("prueba: salió mal")
scr._cara_pend = (mala, crops[0])
scr._cara_review()
settle()
top = ventana()
hijos = []


def todos(w):
    for c_ in w.winfo_children():
        hijos.append(c_)
        todos(c_)


todos(top)
btn = next(b for b in hijos if isinstance(b, ctk.CTkButton) and b.cget("text") in ("Aprobar", "Approve"))
check("con alertas, Aprobar está apagado", btn.cget("state") == "disabled")
check("con alertas, el botón principal es aprender de nuevo",
      any(isinstance(b, ctk.CTkButton) and b.cget("text") in ("Aprender de nuevo", "Learn again") for b in hijos))
check("el aviso se ve", any(isinstance(l, ctk.CTkLabel) and "prueba: salió mal" in str(l.cget("text")) for l in hijos))
aprobar_en(top, "Ana")
settle()
check("un clic en Aprobar no la aprueba", not mala.lista)
caja = next(b for b in hijos if isinstance(b, ctk.CTkCheckBox)
            and ("apruebo" in str(b.cget("text")).lower() or "anyway" in str(b.cget("text"))))
caja.toggle()          # la marca y corre su comando, como un clic
check("marcando que sabe que salió mal, Aprobar se enciende", btn.cget("state") == "normal")
next(b for b in hijos if isinstance(b, ctk.CTkButton) and b.cget("text") in ("Rechazar", "Reject")).invoke()
settle()
check("rechazada, se quita", mala not in scr._polarity.cara.versiones)

print("\n[2] Sello de la cinta desde la pantalla")
scr._last_frame = frame
scr._sello_draw_click()
check("dibujar arma el rectángulo", scr._meta_drawing and scr._meta_target == "sello")
y = ci.SELLO_A_Y
scr._sello_rect((60, y - 9), (580, y + 9))
check("la franja queda", len(scr._sello.sello.franjas) == 1, str(scr._sello.sello.franjas))
scr._sello_dup()
check("duplicar da la segunda", len(scr._sello.sello.franjas) == 2)
scr._sello_learn_click()
insp = InspectionResult(status=InspectionStatus.OK)
for _ in range(40):
    if scr._sello_left == 0:
        break
    f = c.escena("bueno", 0).img
    scr._sello_tick(f, [], f.copy(), insp)
settle()
top = ventana()
check("se abre la revisión del sello", top is not None)
aprobar_en(top, "Beto")
settle()
check("sello aprobado", scr._sello.sello.lista and scr._sello.sello.aprobada_por == "Beto")
f = c.escena("bueno", 0, sello="hueco", franja="B").img
out = scr._sello_tick(f, [], f.copy(), InspectionResult(status=InspectionStatus.OK))
check("un hueco veta el cuadro", out.status == InspectionStatus.NOT_OK, str(out.triggered_by))
f = c.escena("bueno", 0).img
out = scr._sello_tick(f, [], f.copy(), InspectionResult(status=InspectionStatus.OK))
check("un cuadro bueno no", out.status == InspectionStatus.OK)

print("\n[3] Todo viaja con el job")
job = scr._capturar_job("SKU-CARA")
job.save(proj.paths.jobs)
check("adjuntos en disco", (proj.paths.jobs / "SKU-CARA.cara.npz").exists()
      and (proj.paths.jobs / "SKU-CARA.sello.npz").exists())
# dejar la pantalla en otra cosa y cargar el job
scr._pol_method.set("stripe")
scr._on_pol_method_change("stripe")
scr._sello.enabled = False
from eyve.modules.mascara_cara import CaraSKU
scr._polarity.cara = CaraSKU()
settle()
check("(antes) controles de cara ocultos", not scr._cara_box.winfo_ismapped())
scr._refresh_job_list()
scr._on_job_selected("SKU-CARA")
settle()
check("vuelve el método en el menú", scr._pol_method.get() == "mascara")
check("vuelven los controles de cara", scr._cara_box.winfo_ismapped())
check("vuelve la cara aprobada", scr._polarity.cara.listas
      and scr._polarity.cara.listas[0].aprobada_por == "Ana")
check("vuelve el sello encendido y aprobado", scr._sello_var.get() and scr._sello.sello.lista)

app.destroy()
shutil.rmtree(TMP, ignore_errors=True)
print("\n" + ("TODO OK" if not fails else f"FALLAS: {fails}"))
sys.exit(1 if fails else 0)
