"""
La pantalla Demo con la mascara nueva, sin grabar: aprende y aprueba con su flujo,
mide falsas en tela buena (rollo de la Demo, el 0) y fallas por defecto, y el tiempo
de _inspect.  python mascaras/vivo_demo.py
"""
import sys, time, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import customtkinter as ctk
from eyve.i18n import set_language
from eyve.ui import theme as T
T.apply("dark"); set_language("es")
from eyve.demo.textile import YOLO_CLASSES


class FakeProject:
    classes, ok_classes, nok_classes, active_model = [], [], list(YOLO_CLASSES), None

    class paths:
        best_model = types.SimpleNamespace(exists=lambda: False)


class FakeApp(ctk.CTk):
    license = types.SimpleNamespace(permite_checks_avanzados=lambda: True)

    def get_project(self):
        return FakeProject()


app = FakeApp()
app.geometry("1600x950")
from eyve.ui.screens import demo_screen as DS
DS.DemoScreen._load_model = lambda self: None
scr = DS.DemoScreen(app, app)
scr.pack(fill="both", expand=True)
app.update()
scr._real_sw.select()
scr._on_realista()
scr._rebuild_fabric("diamantes", "sarga")
scr._auto = False
p = scr._pattern
for _ in range(90):
    p.advance(1 / 15.0)
    scr._inspect(p.frame())
t0 = time.time()
scr._mask_learn_click()
for _ in range(DS._MASK_N * DS._MASK_CADA):
    p.advance(1 / 30.0)
    scr._mask_tick(p.frame())
while scr._masc_fase != "revisar" and time.time() - t0 < 60:
    scr._mask_poll()
    app.update()
    time.sleep(0.05)
print("fase", scr._masc_fase, "aprender s", round(time.time() - t0, 1), flush=True)
scr._mask_decidir(True)
n = fa = fp = 0
t0 = time.time()
for _ in range(int(p.fabric_len / p.speed * 10)):
    p.advance(0.1)
    scr._inspect(p.frame())
    labs = {x.label for x in scr._tracker.get_all() if x.confirmed}
    n += 1
    fa += DS._MASK_LABEL in labs
    fp += "anomalía" in labs
print("tela buena:", n, "cuadros; mascara", fa, "Patron", fp, "| _inspect", round(1000 * (time.time() - t0) / n), "ms", flush=True)
for tipo in ("doble_impresion", "franja_sin_tinta", "aceite", "salpicadura", "raya_racla", "hilacha", "arruga"):
    masc = 0
    for semilla in range(8):
        p.clear_defects()
        scr._tracker.reset()
        p._rng.seed(semilla)
        fx, fy = p.screen_to_fabric(820, 120 + 40 * semilla)
        p.falla(tipo, fx, fy, **({"largo": 500} if tipo == "doble_impresion" else {}))
        visto = False
        for _ in range(110):
            p.advance(1 / 15.0)
            scr._inspect(p.frame())
            visto |= any(x.label == DS._MASK_LABEL and x.confirmed for x in scr._tracker.get_all())
        masc += visto
    print(tipo, "mascara", masc, "de 8", flush=True)
app.destroy()
