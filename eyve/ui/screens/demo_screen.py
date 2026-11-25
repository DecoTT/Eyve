"""
Pantalla de demo para stand de expo.

La pantalla se parte en dos:

    IZQUIERDA — Eyve corriendo de verdad.  El mismo YOLOWorker, el mismo
                InstanceTracker, el mismo CountingModule, el mismo
                PatternModule y la misma lógica OK/NOT OK que la pantalla
                de Producción.  Lo único distinto es de dónde salen los
                frames.

    DERECHA   — el lienzo del visitante: la misma tela, sin anotaciones,
                donde dibuja defectos con el dedo o el mouse.

Lo que la demo tiene que dejar claro, y por eso corren los dos módulos a
la vez:

    YOLO    nombra lo que le enseñaste        "rayón", "mancha"
    Patrón  descubre lo que nunca vio         "aquí algo no cuadra"
    Conteo  convierte instancias en un número que sirve para producir

Por qué no se reusa ProductionScreen entera: en un stand la gente mira de
lejos y toca la pantalla.  Lo que se necesita es estado grande, contador
grande y botones gordos — no el panel de 40 controles de producción.  El
motor sí se reusa; la cáscara no.

Modo automático: con el stand vacío, Eyve tiene que estar haciendo algo o
nadie se acerca.  Cada cierto rato aparece un defecto solo.  Se apaga en
cuanto alguien toca el lienzo: a partir de ahí manda la persona.
"""
from __future__ import annotations

import random
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import customtkinter as ctk
import tkinter as tk
import cv2
import numpy as np
from PIL import Image, ImageTk

from eyve.core.logger import log
from eyve.core.texto_cv import put_text
from eyve.demo.source import SyntheticSource
from eyve.demo.tela_real import FALLAS_REALES, TelaRealista
from eyve.demo.textile import (MOTIFS, PRINT_FAULTS, TextilePattern, WEAVES,
                               YOLO_CLASSES)
from eyve.i18n import t
from eyve.inference.detector import YOLOWorker
from eyve.inference.tracker import InstanceTracker, RawDetection, TrackerConfig
from eyve.modules import CountingModule, PatternModule
from eyve.modules.mascara import SIN_APRENDER
from eyve.modules.mascara_impresion import MascaraImpresion
from eyve.production.ok_nok_logic import InspectionStatus, decide
from eyve.ui import theme as T

if TYPE_CHECKING:
    from eyve.ui.app import EyveApp

#: herramientas del lienzo → (clase, color del botón)
_TOOLS = [("rayon", "#2b2a2e"), ("mancha", "#5c4a96")]

#: cada cuánto aparece un defecto solo, en segundos.  Generoso a propósito:
#: uno cada 5 s llenaría la tela en medio minuto y el equipo estaría
#: inferiendo sobre un encuadre saturado todo el día.
_AUTO_MIN, _AUTO_MAX = 11.0, 18.0
#: defectos automáticos antes de limpiar la tela
_AUTO_MAX_DEFECTS = 4

#: cuanto aguanta sin que nadie toque antes de volverse sola al modo
#: automatico con la tela limpia.  Si el ultimo visitante deja la tela
#: llena de garabatos, el siguiente se encuentra un desastre.
_INACTIVIDAD_S = 180.0
#: cuanto se queda en pantalla el aviso de la vuelta
_AVISO_S = 6.0

#: metodo de conteo con el que arranca la pantalla, y al que vuelve el
#: boton de empezar de cero
_METODO_INICIAL = "screen"

#: segundos de tela limpia que deja el boton de empezar de cero antes
#: de que el modo automatico vuelva a poner defectos
_MARGEN_TRAS_REINICIO = 6.0

_W, _H = 960, 540

#: etiqueta de lo que marca la mascara en el tracker (Patron usa "anomalia")
_MASK_LABEL = "mascara"
#: aprender la mascara: cuadros buenos y cada cuantos del bucle se toma uno
#: (a ~30 por segundo, 24 cuadros cada 10 son unos 8 s de tela)
_MASK_N, _MASK_CADA = 24, 10
#: Modelo de la demo, en orden de preferencia despues del del proyecto
#: abierto.  El de `projects/` es el de desarrollo; el de `eyve/demo/modelo/`
#: lo mete build_release.ps1 en el paquete.  Va DENTRO de eyve/ y no en
#: projects/ porque el actualizador nunca toca projects/: quien actualizara
#: desde 2.1.5 se quedaria sin modelo.
_MODELO_DEV = (Path(__file__).resolve().parents[3] / "projects" / "Demo_Textil"
               / "models" / "best.pt")
_MODELO_EMPAQUETADO = (Path(__file__).resolve().parents[2] / "demo" / "modelo"
                       / "best.pt")
#: el de la tela realista: el de siempre marca cada flor naranja como mancha.
#: Mismo orden: el de desarrollo y luego el que mete build_release.ps1.
_MODELO_REAL = (Path(__file__).resolve().parents[3] / "projects" /
                "Demo_Textil_Real" / "models" / "best.pt")
_MODELO_REAL_EMPAQUETADO = (Path(__file__).resolve().parents[2] / "demo" /
                            "modelo" / "best_real.pt")


class DemoScreen(ctk.CTkFrame):
    def __init__(self, master, app: "EyveApp", **kwargs):
        super().__init__(master, fg_color=T.BG_DARK, **kwargs)
        self._app = app
        self._running = False
        self._worker: Optional[YOLOWorker] = None
        self._worker_loading = False
        self._photo_eyve = None
        self._photo_canvas = None
        self._photo_eyve_item = None
        self._photo_canvas_item = None
        self._rng = random.Random()

        self._pattern = TextilePattern(width=_W, height=_H, axis="x",
                                       motif="diamantes", weave="sarga",
                                       speed=110.0)
        self._source = SyntheticSource(self._pattern, fps=30.0)

        self._tracker = InstanceTracker(config=TrackerConfig(
            iou_match=0.20, max_lost_frames=18, min_confirm_frames=2,
            process_conf_min=0.30))
        self._counting = CountingModule()
        self._counting.enabled = True
        # "En pantalla" y no "al aparecer" a proposito. Medido: acumular
        # anomalias no es exacto —un defecto que cruza cambia de forma, su
        # region se parte y cada pedazo es una instancia— mientras que
        # contar las VISIBLES AHORA no depende de mantener una identidad en
        # el tiempo y nunca ve de mas. En un stand ademas se explica mejor
        # en voz alta: "cuantos defectos hay ahora mismo en la tela".
        self._counting.set_method(_METODO_INICIAL)
        self._patternmod = PatternModule()
        # Patron es Pro desde 2.1.6, tambien aqui: la demo abre para todos y
        # YOLO marca rayon y mancha, pero sin Pro Patron no corre y su
        # recuadro lo dice.  Se lee al construir la pantalla, como en
        # Produccion.
        lm = getattr(app, "license", None)
        self._pat_pro = bool(lm.permite_checks_avanzados()) if lm else False
        self._patternmod.enabled = self._pat_pro
        self._patternmod.sensitivity = 70.0

        self._tool = "rayon"
        self._drawing = False
        self._last_pt: Optional[tuple[int, int]] = None
        #: si la tela ya estaba pausada antes de empezar a dibujar, para no
        #: reanudarla al soltar y pisarle la decision al visitante
        self._pausa_previa = False
        self._view: Optional[tuple] = None
        self._count_total = -1
        self._last_status: Optional[InspectionStatus] = None
        self._pat_last = ""
        #: ultimas detecciones de YOLO, para que el Patron no vuelva a
        #: levantar la mano por algo que ya tiene nombre
        self._ultimas_dets: list = []
        # modo automático
        self._auto = True
        self._auto_next = time.time() + 4.0
        self._auto_placed = 0
        # calibración del módulo Patrón
        self._cal_left = 0
        # ── tela realista y mascara aprendida ───────────────────────────
        self._realista = False
        self._mascara: Optional[MascaraImpresion] = None
        #: "off", "aprender", "pensar", "calibrar", "revisar" o "activa"
        self._masc_fase = "off"
        self._masc_buf: list = []
        self._masc_i = 0
        self._masc_auto_previo = False
        self._masc_listo = None
        self._mask_top = None
        # ── vuelta sola por inactividad ──────────────────────────────
        #: cuando toco una PERSONA por ultima vez
        self._last_touch = time.time()
        self._idle_seconds = _INACTIVIDAD_S
        self._aviso_job: Optional[str] = None
        self._hint_previo: Optional[tuple[str, str]] = None
        #: cuantas veces se ha vuelto sola, para las pruebas
        self._vueltas_solas = 0

        self._build()

    # ── layout ────────────────────────────────────────────────────────────
    def _build(self) -> None:
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        hdr = ctk.CTkFrame(self, fg_color=T.BG_CARD, corner_radius=0)
        hdr.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(hdr, text=t("demo_title"), font=T.bold(T.FONT_XL),
                     text_color=T.TEXT_PRI).pack(side="left", padx=20, pady=10)
        self._hint = ctk.CTkLabel(hdr, text=t("demo_hint"),
                                  font=T.font(T.FONT_SM), text_color=T.TEXT_SEC)
        self._hint.pack(side="left", padx=8)
        # Pista del kiosco. Sin esto nadie descubre F11: quien atiende el
        # stand no lee documentacion.  En TEXT_SEC y no en TEXT_DIM porque
        # a un metro de la pantalla el gris oscuro no se lee.
        self._kiosk_lbl = ctk.CTkLabel(hdr, text=t("kiosk_enter_hint"),
                                       font=T.font(T.FONT_XS),
                                       text_color=T.TEXT_SEC)
        self._kiosk_lbl.pack(side="right", padx=(0, 16))
        self._auto_lbl = ctk.CTkLabel(hdr, text="", font=T.bold(T.FONT_SM),
                                      text_color=T.ACCENT2)
        self._auto_lbl.pack(side="right", padx=8)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=10, pady=6)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1, uniform="half")
        body.grid_columnconfigure(1, weight=1, uniform="half")

        self._build_left(body)
        self._build_right(body)
        self._refresh_auto_label()
        self._refresh_count_label()

    def _build_left(self, body) -> None:
        left = ctk.CTkFrame(body, fg_color=T.BG_CARD, corner_radius=10)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        lh = ctk.CTkFrame(left, fg_color="transparent")
        lh.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))
        ctk.CTkLabel(lh, text=t("demo_side_eyve"), font=T.bold(T.FONT_MD),
                     text_color=T.ACCENT).pack(side="left")
        self._status_lbl = ctk.CTkLabel(lh, text="—", font=T.bold(T.FONT_XXL),
                                        text_color=T.TEXT_DIM)
        self._status_lbl.pack(side="right")

        self._eyve_canvas = tk.Canvas(left, bg="#0a0a0a", highlightthickness=0)
        self._eyve_canvas.grid(row=1, column=0, sticky="nsew", padx=12)

        # ── lo que encontró cada motor, lado a lado ──────────────────────
        found = ctk.CTkFrame(left, fg_color="transparent")
        found.grid(row=2, column=0, sticky="ew", padx=12, pady=(8, 4))
        found.grid_columnconfigure(0, weight=1, uniform="f")
        found.grid_columnconfigure(1, weight=1, uniform="f")
        found.grid_columnconfigure(2, weight=1, uniform="f")

        yolo_box = ctk.CTkFrame(found, fg_color=T.BG_INPUT, corner_radius=8)
        yolo_box.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ctk.CTkLabel(yolo_box, text=t("demo_yolo_title"),
                     font=T.bold(T.FONT_XS), text_color=T.ACCENT).pack(
            anchor="w", padx=10, pady=(6, 0))
        ctk.CTkLabel(yolo_box, text=t("demo_yolo_sub"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_DIM, wraplength=260, justify="left",
                     anchor="w").pack(anchor="w", padx=10)
        self._yolo_lbl = ctk.CTkLabel(yolo_box, text="—", font=T.bold(T.FONT_LG),
                                      text_color=T.COLOR_NOK)
        self._yolo_lbl.pack(anchor="w", padx=10, pady=(0, 8))

        pat_box = ctk.CTkFrame(found, fg_color=T.BG_INPUT, corner_radius=8)
        pat_box.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        ctk.CTkLabel(pat_box, text=t("demo_pattern_title"),
                     font=T.bold(T.FONT_XS), text_color="#ff78ff").pack(
            anchor="w", padx=10, pady=(6, 0))
        ctk.CTkLabel(pat_box, text=t("demo_pattern_sub"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_DIM, wraplength=260, justify="left",
                     anchor="w").pack(anchor="w", padx=10)
        self._pat_lbl = ctk.CTkLabel(pat_box, text="—", font=T.bold(T.FONT_LG),
                                     text_color="#ff78ff")
        self._pat_lbl.pack(anchor="w", padx=10, pady=(0, 8))
        if not self._pat_pro:
            self._pat_lbl.configure(text=t("demo_pattern_pro"),
                                    text_color=T.WARN)

        mask_box = ctk.CTkFrame(found, fg_color=T.BG_INPUT, corner_radius=8)
        mask_box.grid(row=0, column=2, sticky="ew", padx=(8, 0))
        ctk.CTkLabel(mask_box, text=t("demo_mask_title"),
                     font=T.bold(T.FONT_XS), text_color="#ff9a3c").pack(
            anchor="w", padx=10, pady=(6, 0))
        ctk.CTkLabel(mask_box, text=t("demo_mask_sub"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_DIM, wraplength=260, justify="left",
                     anchor="w").pack(anchor="w", padx=10)
        self._mask_lbl = ctk.CTkLabel(mask_box, text=t("demo_mask_off"),
                                      font=T.bold(T.FONT_LG),
                                      text_color="#ff9a3c")
        self._mask_lbl.pack(anchor="w", padx=10, pady=(0, 2))
        # el deslizador: que tanto se puede acercar o alejar la tinta.  Vivo:
        # no se reaprende ni se vuelve a aprobar al moverlo
        self._mask_hol_lbl = ctk.CTkLabel(mask_box, text="", font=T.font(T.FONT_XS),
                                          text_color=T.TEXT_SEC)
        self._mask_hol_lbl.pack(anchor="w", padx=10)
        self._mask_hol = ctk.CTkSlider(mask_box, from_=1, to=10, number_of_steps=36,
                                       height=14, command=self._on_mask_hol)
        self._mask_hol.set(4.0)
        self._mask_hol.pack(fill="x", padx=10, pady=(0, 8))
        self._mask_hol.configure(state="disabled")
        if not self._pat_pro:
            self._mask_lbl.configure(text=t("demo_pattern_pro"),
                                     text_color=T.WARN)

        # ── conteo: el módulo que convierte instancias en producción ─────
        cnt = ctk.CTkFrame(left, fg_color=T.BG_INPUT, corner_radius=8)
        cnt.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 12))
        row1 = ctk.CTkFrame(cnt, fg_color="transparent")
        row1.pack(fill="x", padx=10, pady=(8, 2))
        ctk.CTkLabel(row1, text=t("demo_count_title"), font=T.bold(T.FONT_XS),
                     text_color=T.ACCENT2).pack(side="left")
        self._count_method = ctk.CTkOptionMenu(
            row1, values=[t("count_m_" + k) for k in CountingModule.METHODS],
            width=130, height=24, fg_color=T.BG_CARD, button_color=T.BG_CARD,
            dropdown_fg_color=T.BG_CARD, font=T.font(T.FONT_XS),
            command=self._on_count_method)
        self._count_method.set(t("count_m_" + self._counting.method))
        self._count_method.pack(side="right")

        self._count_help = ctk.CTkLabel(cnt, text="", font=T.font(T.FONT_XS),
                                        text_color=T.TEXT_DIM, wraplength=430,
                                        justify="left", anchor="w")
        self._count_help.pack(fill="x", padx=10)

        row2 = ctk.CTkFrame(cnt, fg_color="transparent")
        row2.pack(fill="x", padx=10, pady=(2, 8))
        self._count_lbl = ctk.CTkLabel(row2, text="", font=T.bold(T.FONT_XL),
                                       text_color=T.ACCENT2)
        self._count_lbl.pack(side="left")
        ctk.CTkButton(row2, text=t("demo_count_reset"), width=80, height=26,
                      font=T.font(T.FONT_XS), fg_color=T.BG_CARD,
                      text_color=T.TEXT_SEC,
                      command=self._reset_counting).pack(side="right")

    def _build_right(self, body) -> None:
        right = ctk.CTkFrame(body, fg_color=T.BG_CARD, corner_radius=10)
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)

        rh = ctk.CTkFrame(right, fg_color="transparent")
        rh.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))
        ctk.CTkLabel(rh, text=t("demo_side_you"), font=T.bold(T.FONT_MD),
                     text_color=T.ACCENT2).pack(side="left")
        self._cal_lbl = ctk.CTkLabel(rh, text="", font=T.font(T.FONT_XS),
                                     text_color=T.WARN)
        self._cal_lbl.pack(side="right")

        self._draw_canvas = tk.Canvas(right, bg="#0a0a0a", highlightthickness=0,
                                      cursor="pencil")
        self._draw_canvas.grid(row=1, column=0, sticky="nsew", padx=12)
        self._draw_canvas.bind("<ButtonPress-1>",   self._on_press)
        self._draw_canvas.bind("<B1-Motion>",       self._on_drag)
        self._draw_canvas.bind("<ButtonRelease-1>", self._on_release)

        tools = ctk.CTkFrame(right, fg_color="transparent")
        tools.grid(row=2, column=0, sticky="ew", padx=12, pady=(8, 2))
        self._tool_btns: dict[str, ctk.CTkButton] = {}
        for cls, color in _TOOLS:
            b = ctk.CTkButton(tools, text=t("demo_tool_" + cls), height=44,
                              font=T.bold(T.FONT_SM), corner_radius=10,
                              fg_color=color, text_color="#fff",
                              command=lambda c=cls: self._set_tool(c))
            b.pack(side="left", expand=True, fill="x", padx=3)
            self._tool_btns[cls] = b

        faults = ctk.CTkFrame(right, fg_color="transparent")
        faults.grid(row=3, column=0, sticky="ew", padx=12, pady=(4, 2))
        ctk.CTkLabel(faults, text=t("demo_faults"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_DIM).pack(anchor="w")
        frow = ctk.CTkFrame(faults, fg_color="transparent")
        frow.pack(fill="x", pady=(2, 0))
        for fault in PRINT_FAULTS:
            ctk.CTkButton(frow, text=t("demo_fault_" + fault), height=34,
                          font=T.font(T.FONT_XS), corner_radius=8,
                          fg_color=T.BG_INPUT, text_color=T.TEXT_PRI,
                          border_width=1, border_color="#ff78ff",
                          command=lambda f=fault: self._place_fault(f)).pack(
                side="left", expand=True, fill="x", padx=2)
        self._faults_lbl = faults.winfo_children()[0]
        self._faults_basic = frow
        # Las fallas de linea, solo con la tela realista: 3 x 3
        self._faults_real = ctk.CTkFrame(faults, fg_color="transparent")
        for i, falla in enumerate(FALLAS_REALES):
            ctk.CTkButton(self._faults_real, text=t("falla_" + falla), height=28,
                          font=T.font(T.FONT_XS), corner_radius=8,
                          fg_color=T.BG_INPUT, text_color=T.TEXT_PRI,
                          border_width=1, border_color="#ff9a3c",
                          command=lambda f=falla: self._place_fault(f)).grid(
                row=i // 3, column=i % 3, sticky="ew", padx=2, pady=1)
        for c in range(3):
            self._faults_real.grid_columnconfigure(c, weight=1, uniform="r")

        ctrl = ctk.CTkFrame(right, fg_color="transparent")
        ctrl.grid(row=4, column=0, sticky="ew", padx=12, pady=(6, 2))
        ctk.CTkButton(ctrl, text=t("demo_clear"), height=36, corner_radius=10,
                      font=T.bold(T.FONT_SM), fg_color=T.BG_INPUT,
                      text_color=T.TEXT_PRI, command=self._on_clear_click).pack(
            side="left", expand=True, fill="x", padx=3)
        self._pause_btn = ctk.CTkButton(
            ctrl, text=t("demo_pause"), height=36, corner_radius=10,
            font=T.bold(T.FONT_SM), fg_color=T.BG_INPUT, text_color=T.TEXT_PRI,
            command=self._toggle_pause)
        self._pause_btn.pack(side="left", expand=True, fill="x", padx=3)
        self._auto_btn = ctk.CTkButton(
            ctrl, text=t("demo_auto"), height=36, corner_radius=10,
            font=T.bold(T.FONT_SM), fg_color=T.ACCENT2, text_color="#000",
            command=self._toggle_auto)
        self._auto_btn.pack(side="left", expand=True, fill="x", padx=3)

        # ── empezar de cero ──────────────────────────────────────────────
        # Fila propia, todo el ancho y mas alto que los demas: quien
        # atiende el stand tiene que acertarle sin buscar.
        self._restart_btn = ctk.CTkButton(
            right, text=t("demo_restart"), height=54, corner_radius=12,
            font=T.bold(T.FONT_LG), fg_color=T.ACCENT, text_color="#000",
            hover_color=T.ACCENT2, command=self.empezar_de_cero)
        self._restart_btn.grid(row=7, column=0, sticky="ew",
                               padx=12, pady=(6, 10))

        # ── mascara: aprender, revisar y aprobar ───────── ───────────────
        mrow = ctk.CTkFrame(right, fg_color="transparent")
        mrow.grid(row=6, column=0, sticky="ew", padx=12, pady=(4, 0))
        self._mask_btn = ctk.CTkButton(
            mrow, text=t("demo_mask_learn"), height=36, corner_radius=10,
            font=T.bold(T.FONT_SM), fg_color=T.BG_INPUT, text_color="#ff9a3c",
            border_width=1, border_color="#ff9a3c",
            command=self._mask_learn_click,
            state="normal" if self._pat_pro else "disabled")
        self._mask_btn.pack(side="left", expand=True, fill="x", padx=3)
        self._real_sw = ctk.CTkSwitch(mrow, text=t("demo_realista"),
                                      font=T.font(T.FONT_XS),
                                      command=self._on_realista)
        self._real_sw.pack(side="right", padx=(8, 3))

        # ── material: estampado y tejido ─────────────────────────────────
        mat = ctk.CTkFrame(right, fg_color="transparent")
        mat.grid(row=5, column=0, sticky="ew", padx=12, pady=(2, 2))
        ctk.CTkLabel(mat, text=t("demo_material"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_DIM).pack(side="left")
        self._weave = ctk.CTkOptionMenu(
            mat, values=[t("weave_" + w) for w in WEAVES], width=110, height=26,
            fg_color=T.BG_INPUT, button_color=T.BG_INPUT,
            dropdown_fg_color=T.BG_CARD, font=T.font(T.FONT_XS),
            command=self._on_weave)
        self._weave.set(t("weave_" + self._pattern.weave))
        self._weave.pack(side="right", padx=(4, 0))
        self._motif = ctk.CTkOptionMenu(
            mat, values=[t("motif_" + m) for m in MOTIFS], width=110, height=26,
            fg_color=T.BG_INPUT, button_color=T.BG_INPUT,
            dropdown_fg_color=T.BG_CARD, font=T.font(T.FONT_XS),
            command=self._on_motif)
        self._motif.set(t("motif_" + self._pattern.motif))
        self._motif.pack(side="right", padx=(4, 0))
        self._speed = ctk.CTkSlider(mat, from_=0, to=260, width=120,
                                    command=self._on_speed)
        self._speed.set(110)
        self._speed.pack(side="right", padx=8)

        self._set_tool("rayon")

    def on_kiosk(self, activo: bool) -> None:
        """La pista dice como SALIR cuando ya se esta dentro."""
        self._kiosk_lbl.configure(
            text=t("kiosk_exit_hint") if activo else t("kiosk_enter_hint"))

    # ── ciclo de vida ─────────────────────────────────────────────────────
    def on_show(self) -> None:
        self._touch()          # entrar cuenta como tocar
        self._source.start()
        if self._worker is None and not self._worker_loading:
            self._load_model()
        self._start_calibration()
        if not self._running:
            self._running = True
            self.after(30, self._loop)

    def on_hide(self) -> None:
        self._running = False
        self._source.stop()

    def on_close(self) -> None:
        self.on_hide()
        if self._worker:
            self._worker.stop()
            self._worker = None

    # ── modelo ────────────────────────────────────────────────────────────
    def _model_path(self) -> Optional[Path]:
        if getattr(self, "_realista", False):
            for cand in (_MODELO_REAL, _MODELO_REAL_EMPAQUETADO):
                if cand.exists():
                    return cand
            return None
        proj = self._app.get_project()
        if proj and proj.active_model and Path(proj.active_model).exists():
            return Path(proj.active_model)
        if proj and proj.paths.best_model.exists():
            return proj.paths.best_model
        for cand in (_MODELO_DEV, _MODELO_EMPAQUETADO):
            if cand.exists():
                return cand
        return None

    def _load_model(self) -> None:
        path = self._model_path()
        if path is None:
            self._hint.configure(text=t("demo_no_model"), text_color=T.WARN)
            return
        self._worker_loading = True
        self._hint.configure(text=t("demo_loading"), text_color=T.TEXT_SEC)

        def work():
            try:
                w = YOLOWorker(str(path), conf=0.35, imgsz=512)
                w.start()
                # Si mientras cargaba cambio la tela (el interruptor de tela
                # realista), este ya no es el modelo que toca: se tira y se
                # carga el otro.  Sin esto el modelo de la tela de siempre se
                # quedaba puesto sobre la realista.
                otro = self._model_path()
                if otro != path:
                    w.stop()
                    self._worker_loading = False
                    if otro is not None:
                        self.after(0, self._load_model)
                    return
                self._worker = w
                self.after(0, lambda: self._hint.configure(
                    text=t("demo_hint"), text_color=T.TEXT_SEC))
            except Exception as e:
                log.error(f"Demo model load failed: {e}")
                self.after(0, lambda: self._hint.configure(
                    text=t("demo_model_error", err=str(e)[:60]),
                    text_color=T.COLOR_NOK))
            finally:
                self._worker_loading = False

        threading.Thread(target=work, daemon=True).start()

    # ── calibración del módulo Patrón ─────────────────────────────────────
    def _start_calibration(self, frames: int = 10) -> None:
        """
        El módulo Patrón necesita ver material BUENO unos segundos antes de
        poder decir qué es anómalo.  Se hace al entrar a la pantalla, con la
        tela limpia, y se rehace cuando cambia el material.
        """
        self._patternmod.clear_calibration()
        # sin Pro, Patron no corre: no hay nada que calibrar
        self._cal_left = frames if self._pat_pro else 0
        # El primer frame de calibracion tiene que ser de ESTA tela: el que
        # tiene guardado la fuente puede ser del estampado anterior o de la
        # tela con defectos de antes de limpiar.  Uno solo basta para
        # arruinarla, porque el piso es el MAXIMO de los frames vistos.
        self._source.refresh()

    # ── herramientas del lienzo ───────────────────────────────────────────
    def _set_tool(self, cls: str) -> None:
        self._touch()
        self._tool = cls
        for c, btn in self._tool_btns.items():
            btn.configure(border_width=3 if c == cls else 0,
                          border_color=T.ACCENT)

    def _canvas_to_frame(self, cx: int, cy: int) -> Optional[tuple[int, int]]:
        if self._view is None:
            return None
        fw, fh, nw, nh, ox, oy = self._view
        fx = (cx - ox) * fw / max(nw, 1)
        fy = (cy - oy) * fh / max(nh, 1)
        if not (0 <= fx < fw and 0 <= fy < fh):
            return None
        return int(fx), int(fy)

    def _radius(self) -> int:
        return {"rayon": 5, "mancha": 16}.get(self._tool, 8)

    def _on_press(self, event) -> None:
        pt = self._canvas_to_frame(event.x, event.y)
        if pt is None:
            return
        self._hand_over()
        # La tela se detiene mientras se dibuja. Sin esto, entre dos eventos
        # del mouse la tela avanza y el trazo sale partido en dos pedazos
        # separados — y entonces un solo gesto del visitante se cuenta como
        # dos defectos, que es justo lo que no debe pasar en el stand.
        self._pausa_previa = self._source.paused
        self._source.set_paused(True)
        self._drawing = True
        self._pattern.begin_stroke(self._tool)
        fab = self._pattern.screen_to_fabric(*pt)
        self._pattern.paint(*fab, self._radius(), self._tool)
        self._last_pt = fab

    def _on_drag(self, event) -> None:
        if not self._drawing:
            return
        pt = self._canvas_to_frame(event.x, event.y)
        if pt is None:
            return
        fab = self._pattern.screen_to_fabric(*pt)
        if self._last_pt is not None:
            # Si la tela se movió entre dos eventos del mouse, unir los dos
            # puntos EN LA TELA dejaría una raya cruzando todo el encuadre.
            dx = abs(fab[0] - self._last_pt[0])
            dy = abs(fab[1] - self._last_pt[1])
            if dx < 120 and dy < 120:
                self._pattern.paint_segment(self._last_pt, fab,
                                            self._radius(), self._tool)
            else:
                self._pattern.paint(*fab, self._radius(), self._tool)
        self._last_pt = fab

    def _on_release(self, _event) -> None:
        self._touch()
        if self._drawing:
            self._pattern.end_stroke()
            if not self._pausa_previa:
                self._source.set_paused(False)
        self._drawing = False
        self._last_pt = None

    def _place_fault(self, fault: str) -> None:
        """
        Pone un fallo de impresión.  Estos NO son clases entrenadas: los
        encuentra el módulo Patrón, y ese es justo el punto que la demo
        tiene que dejar claro.
        """
        self._hand_over()
        sx = self._rng.randint(150, _W - 150)
        sy = self._rng.randint(110, _H - 110)
        fx, fy = self._pattern.screen_to_fabric(sx, sy)
        self._paint_fault(fault, fx, fy)

    def _paint_fault(self, fault: str, fx: int, fy: int) -> None:
        if fault in FALLAS_REALES:
            if isinstance(self._pattern, TelaRealista):
                self._pattern.falla(fault, fx, fy)
            return
        if fault == "fantasma":
            self._pattern.ghost(fx, fy, size=self._rng.randint(130, 200))
        elif fault == "offset":
            self._pattern.misregister(fx, fy, size=self._rng.randint(140, 220))
        else:
            self._pattern.ink_starved(fx, fy, size=self._rng.randint(120, 200),
                                      severity=self._rng.uniform(0.5, 1.0))

    # ── inactividad ───────────────────────────────────────────────────────
    def _touch(self) -> None:
        """
        Marca que acaba de tocar una PERSONA.

        Se llama desde los manejadores de la interfaz y de ningun otro
        sitio.  En particular NO se llama desde `_auto_tick`: si el modo
        automatico contara como tocar, el stand vacio no se limpiaria
        nunca, que es justo lo que esto viene a arreglar.
        """
        self._last_touch = time.time()

    def _idle_tick(self) -> None:
        if self._idle_seconds <= 0:
            return
        if time.time() - self._last_touch < self._idle_seconds:
            return
        # El reloj se reinicia aunque no haya nada que hacer, o se
        # intentaria la vuelta en cada frame una vez pasado el plazo.
        self._last_touch = time.time()
        if self._auto and not self._pattern.defects:
            return                      # ya esta como debe quedar
        self._volver_a_automatico()

    def _volver_a_automatico(self) -> None:
        """Tela limpia, contadores a cero y el automático otra vez."""
        self._vueltas_solas += 1
        self.reset_demo()
        if not self._auto:
            self._auto = True
            self._auto_next = time.time() + 2.0
            self._refresh_auto_label()
        # Visible, no un salto brusco: la tela se vacia sola y sin aviso
        # parece que la demo se colgo.
        self._aviso(t("demo_idle_back"))
        log.info("Demo: vuelta sola a modo automatico por inactividad")

    def _aviso(self, texto: str) -> None:
        """Mensaje breve en la cabecera, que se borra solo."""
        if self._aviso_job is not None:
            try:
                self.after_cancel(self._aviso_job)
            except Exception:
                pass
            self._aviso_job = None
        else:
            # solo se guarda el texto de verdad, no otro aviso
            self._hint_previo = (self._hint.cget("text"),
                                 self._hint.cget("text_color"))
        self._hint.configure(text=texto, text_color=T.ACCENT2)
        self._aviso_job = self.after(int(_AVISO_S * 1000), self._quitar_aviso)

    def _quitar_aviso(self) -> None:
        self._aviso_job = None
        if self._hint_previo is None or not self.winfo_exists():
            return
        texto, color = self._hint_previo
        self._hint_previo = None
        self._hint.configure(text=texto, text_color=color)

    # ── modo automático ───────────────────────────────────────────────────
    def _hand_over(self) -> None:
        """Alguien tocó: a partir de aquí manda la persona, no el automático."""
        self._touch()
        if self._auto:
            self._auto = False
            self._refresh_auto_label()

    def _toggle_auto(self) -> None:
        self._touch()
        self._auto = not self._auto
        if self._auto:
            self._auto_next = time.time() + 2.0
        self._refresh_auto_label()

    def _refresh_auto_label(self) -> None:
        if self._auto:
            self._auto_lbl.configure(text=t("demo_auto_on"), text_color=T.ACCENT2)
            self._auto_btn.configure(fg_color=T.ACCENT2, text_color="#000",
                                     text=t("demo_auto_stop"))
        else:
            self._auto_lbl.configure(text=t("demo_auto_off"), text_color=T.TEXT_DIM)
            self._auto_btn.configure(fg_color=T.BG_INPUT, text_color=T.TEXT_PRI,
                                     text=t("demo_auto"))

    def _auto_tick(self) -> None:
        if not self._auto or time.time() < self._auto_next:
            return
        self._auto_next = time.time() + self._rng.uniform(_AUTO_MIN, _AUTO_MAX)
        if self._auto_placed >= _AUTO_MAX_DEFECTS:
            # Tela nueva en vez de acumular: con el encuadre saturado el
            # módulo Patrón pierde su referencia de material sano, y además
            # ver la tela volver a LIMPIO es parte de lo que se demuestra.
            self._pattern.clear_defects()
            self._auto_placed = 0
            return
        self._auto_placed += 1
        sx = self._rng.randint(150, _W - 150)
        sy = self._rng.randint(110, _H - 110)
        fx, fy = self._pattern.screen_to_fabric(sx, sy)
        # mezcla a propósito: unos los nombra YOLO, otros solo los ve Patrón.
        # Sin Pro, solo los de YOLO: un fallo de impresion que nadie marca
        # haria parecer rota la demo con el stand vacio.
        if self._realista and self._pat_pro:
            self._paint_fault(self._rng.choice(list(FALLAS_REALES)), fx, fy)
        elif not self._pat_pro or self._rng.random() < 0.5:
            cls = self._rng.choice(YOLO_CLASSES)
            if cls == "rayon":
                self._pattern.streak(fx, fy,
                                     length=self._rng.randint(90, 280),
                                     thickness=self._rng.randint(4, 9))
            else:
                self._pattern.blob(fx, fy, size=self._rng.randint(50, 130))
        else:
            self._paint_fault(self._rng.choice(PRINT_FAULTS), fx, fy)

    # ── controles ─────────────────────────────────────────────────────────
    def _on_clear_click(self) -> None:
        """El boton. `reset_demo` tambien la llama la vuelta automatica."""
        self._touch()
        self.reset_demo()

    def reset_demo(self) -> None:
        self._pattern.clear_defects()
        self._tracker.reset()
        self._counting.reset()
        self._ultimas_dets = []
        self._count_total = -1
        self._auto_placed = 0
        self._refresh_count_label()
        self._yolo_lbl.configure(text="—")
        self._pat_lbl.configure(text="—" if self._pat_pro
                                else t("demo_pattern_pro"))
        # Olvidar el ultimo resumen junto con la etiqueta: si no, el
        # siguiente sale igual al de antes ("sin anomalias"), no se repinta
        # y la etiqueta se queda en la raya para siempre.
        self._pat_last = ""

    def empezar_de_cero(self) -> None:
        """
        Deja la demo como recien abierta, desde el estado que sea.

        Tres cosas que no son obvias:

        - Si se pulsa MIENTRAS alguien dibuja, hay que olvidar el ultimo
          punto.  Sin eso, al mover el raton despues se pinta un segmento
          desde donde estaba la mano antes del reinicio.  El trazo abierto
          no se cierra aqui a proposito: `reset_demo()` llama a
          `clear_defects()`, que ya lo deja en None.  Una llamada a
          `end_stroke()` sobraba — medido con una mutacion: quitarla no
          cambiaba nada.
        - La tela vuelve a correr aunque estuviera pausada, porque recien
          abierta corre; y `_pausa_previa` se olvida, o al soltar el raton
          la volveria a pausar.
        - Recalibrar es imprescindible: el piso de ruido depende del
          material, y sin recalibrar tras cambiar de tela el modulo Patron
          o grita o se queda callado.  Va DESPUES de limpiar, porque se
          calibra con material bueno.
        """
        self._touch()
        # 1. el trazo a medias, si lo hay
        self._drawing = False
        self._last_pt = None
        self._pausa_previa = False
        # 2. la tela corriendo
        self._source.set_paused(False)
        self._pause_btn.configure(text=t("demo_pause"))
        # 3. tela limpia, tracker y contadores a cero
        self.reset_demo()
        self._counting.set_method(_METODO_INICIAL)
        self._count_method.set(t("count_m_" + _METODO_INICIAL))
        self._refresh_count_label()
        # 4. el automatico otra vez, pero con margen
        #
        # Visto en la app: con los 2 s que usa el boton de Modo auto, el
        # primer defecto automatico cae antes de que quien atiende el stand
        # termine de girar la pantalla hacia el visitante, y el "de cero"
        # no se llega a ver.  _MARGEN_TRAS_REINICIO da tiempo a enseñar la
        # tela limpia sin que la demo parezca muerta.
        self._auto = True
        self._auto_next = time.time() + _MARGEN_TRAS_REINICIO
        self._auto_placed = 0
        self._refresh_auto_label()
        # 5. y recalibrar, ya con la tela limpia
        self._start_calibration()
        self._aviso(t("demo_restart_done"))
        log.info("Demo: empezar de cero")

    def _reset_counting(self) -> None:
        self._touch()
        self._counting.reset()
        self._count_total = -1
        self._refresh_count_label()

    def _toggle_pause(self) -> None:
        self._touch()
        self._source.set_paused(not self._source.paused)
        self._pause_btn.configure(
            text=t("demo_resume") if self._source.paused else t("demo_pause"))

    def _on_speed(self, value: float) -> None:
        self._touch()
        self._source.set_speed(float(value))

    def _on_count_method(self, label: str) -> None:
        self._touch()
        key = next((k for k in CountingModule.METHODS
                    if t("count_m_" + k) == label), None)
        if key is None:
            return
        self._counting.set_method(key)
        # geometría automática: en un stand nadie va a dibujar la meta
        if key == "line":
            self._counting.line = (_W // 2, 0, _W // 2, _H)
        elif key == "zone":
            self._counting.zone = (_W // 4, _H // 5, 3 * _W // 4, 4 * _H // 5)
        self._count_total = -1
        self._refresh_count_label()

    def _refresh_count_label(self) -> None:
        self._count_help.configure(text=t("count_help_" + self._counting.method))
        self._count_lbl.configure(text=self._counting.summary() or "0")

    def _rebuild_fabric(self, motif: str, weave: str) -> None:
        clase = TelaRealista if self._realista else TextilePattern
        self._pattern = clase(width=_W, height=_H, axis="x",
                              motif=motif, weave=weave,
                              speed=float(self._speed.get()))
        self._source.pattern = self._pattern
        self.reset_demo()
        # otra tela, otra mascara: la aprobada era de la tela anterior
        self._mask_off()
        # material nuevo, calibración nueva: el ruido de una tela de rayas
        # no se parece al de una de diamantes
        self._start_calibration()

    def _on_motif(self, label: str) -> None:
        self._touch()
        key = next((m for m in MOTIFS if t("motif_" + m) == label), None)
        if key:
            self._rebuild_fabric(key, self._pattern.weave)
            self._motif.set(t("motif_" + key))

    def _on_weave(self, label: str) -> None:
        self._touch()
        key = next((w for w in WEAVES if t("weave_" + w) == label), None)
        if key:
            self._rebuild_fabric(self._pattern.motif, key)
            self._weave.set(t("weave_" + key))

    # ── tela realista ─────────────────────────────────────────────────────
    def _on_realista(self) -> None:
        self._touch()
        self._realista = bool(self._real_sw.get())
        if self._realista:
            self._faults_basic.pack_forget()
            self._faults_real.pack(fill="x", pady=(2, 0))
            self._faults_lbl.configure(text=t("demo_faults_real"))
        else:
            self._faults_real.pack_forget()
            self._faults_basic.pack(fill="x", pady=(2, 0))
            self._faults_lbl.configure(text=t("demo_faults"))
        self._rebuild_fabric(self._pattern.motif, self._pattern.weave)
        # Otro modelo: el de la tela de siempre, sobre la realista, marca el
        # estampado entero como mancha.  Sin modelo realista, YOLO se apaga.
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self._ultimas_dets = []
        if not self._worker_loading:
            self._load_model()

    # ── mascara aprendida ─────────────────────────────────────────────────
    def _mask_off(self) -> None:
        self._mascara = None
        self._masc_fase = "off"
        self._masc_buf = []
        if hasattr(self, "_mask_lbl") and self._pat_pro:
            self._mask_lbl.configure(text=t("demo_mask_off"))
        if hasattr(self, "_mask_hol"):
            self._mask_hol.configure(state="disabled")
            self._mask_hol_lbl.configure(text="")

    def _on_mask_hol(self, v) -> None:
        self._touch()
        if self._mascara is not None:
            self._mascara.holgura = float(v)
        self._mask_hol_lbl.configure(text=t("demo_mask_gap", v=f"{float(v):.1f}"))

    def _mask_learn_click(self) -> None:
        """Aprender con tela BUENA: se limpia la tela y se calla el automatico."""
        self._touch()
        if not self._pat_pro or self._masc_fase in ("aprender", "pensar", "revisar"):
            return
        self.reset_demo()
        self._masc_auto_previo = self._auto
        self._auto = False
        self._refresh_auto_label()
        self._source.set_paused(False)
        self._pause_btn.configure(text=t("demo_pause"))
        self._mascara = MascaraImpresion()
        self._masc_fase = "aprender"
        self._masc_buf = []
        self._masc_i = 0
        self._mask_lbl.configure(text=t("demo_mask_learning"))

    def _mask_tick(self, frame: np.ndarray) -> None:
        """Junta cuadros mientras aprende; el calculo va en un hilo."""
        self._masc_i += 1
        if self._masc_i % _MASK_CADA:
            return
        self._masc_buf.append(frame.copy())
        if len(self._masc_buf) < _MASK_N:
            return
        cuadros, self._masc_buf = self._masc_buf, []
        self._masc_fase = "pensar"
        masc = self._mascara

        # El hilo solo deja el resultado: tocar Tk desde otro hilo (ni
        # siquiera con after) es seguro solo si el bucle principal ya corre.
        # Lo recoge _mask_poll() desde el bucle de la pantalla.
        def work():
            try:
                masc.aprender(cuadros)
                if masc.estado == SIN_APRENDER:
                    raise ValueError("; ".join(masc.informe.avisos) or "?")
                self._masc_listo = ("revisar", cuadros[-1])
            except Exception as e:
                log.error(f"Demo mascara: {e}")
                self._masc_listo = ("fallo", str(e)[:60])

        threading.Thread(target=work, daemon=True).start()

    def _mask_poll(self) -> None:
        """Recoge lo que dejo el hilo de aprender."""
        r, self._masc_listo = self._masc_listo, None
        if r is None or self._mascara is None:
            return
        if r[0] == "revisar":
            self._mask_review(r[1])
        else:
            self._mask_fail(r[1])

    def _mask_fail(self, msg: str) -> None:
        self._mask_off()
        self._mask_lbl.configure(text=t("demo_mask_failed", err=msg))
        self._auto = self._masc_auto_previo
        self._refresh_auto_label()

    def _mask_review(self, frame: np.ndarray) -> None:
        """La ventana donde se ve lo aprendido y se aprueba o se rechaza."""
        self._masc_fase = "revisar"
        self._mask_lbl.configure(text=t("demo_mask_review"))
        masc = self._mascara
        try:
            vista = masc.vista(frame, lado=300)
        except Exception as e:
            self._mask_fail(str(e)[:60])
            return
        top = ctk.CTkToplevel(self)
        top.title(t("demo_mask_window"))
        top.configure(fg_color=T.BG_DARK)
        top.attributes("-topmost", True)
        self._mask_top = top
        ctk.CTkLabel(top, text=t("demo_mask_window"), font=T.bold(T.FONT_MD),
                     text_color="#ff9a3c").pack(padx=14, pady=(12, 4))
        lab = ctk.CTkLabel(top, text="")
        lab.pack(padx=14)

        def pintar():
            img = Image.fromarray(cv2.cvtColor(masc.vista(frame, lado=300),
                                               cv2.COLOR_BGR2RGB))
            lab._foto = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            lab.configure(image=lab._foto)

        ctk.CTkLabel(top, text=t("demo_mask_help"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_SEC, wraplength=880,
                     justify="left").pack(padx=14, pady=6)
        # los dos deslizadores, con la vista al instante
        desl = ctk.CTkFrame(top, fg_color="transparent")
        desl.pack(fill="x", padx=14, pady=(0, 4))
        for col, (clave, desde, hasta, pasos, atr) in enumerate((
                ("demo_mask_gap", 1, 10, 36, "holgura"),
                ("demo_mask_ink", 6, 60, 54, "tinta_min"))):
            et = ctk.CTkLabel(desl, text="", font=T.font(T.FONT_SM),
                              text_color=T.TEXT_PRI, anchor="w")
            et.grid(row=0, column=col, sticky="w", padx=6)

            def mover(v, et=et, clave=clave, atr=atr):
                v = float(v)
                setattr(masc, atr, v if atr == "holgura" else v / 100.0)
                et.configure(text=t(clave, v=f"{v:.1f}" if atr == "holgura" else f"{v:.0f}"))
                if atr == "holgura":
                    self._mask_hol.set(v)
                pintar()

            sl = ctk.CTkSlider(desl, from_=desde, to=hasta, number_of_steps=pasos,
                               width=420, command=mover)
            v0 = masc.holgura if atr == "holgura" else 100 * masc.tinta_min
            sl.set(v0)
            sl.grid(row=1, column=col, padx=6, sticky="ew")
            mover(v0)
        fila = ctk.CTkFrame(top, fg_color="transparent")
        fila.pack(fill="x", padx=14, pady=(0, 12))

        def decidir(ok: bool):
            top.destroy()
            self._mask_top = None
            if ok:
                masc.aprobar("demo")
                self._masc_fase = "activa"
                self._mask_lbl.configure(text=t("demo_mask_ok"))
                self._mask_hol.configure(state="normal")
                self._mask_hol.set(masc.holgura)
                self._mask_hol_lbl.configure(
                    text=t("demo_mask_gap", v=f"{masc.holgura:.1f}"))
            else:
                masc.rechazar()
                self._mask_off()
            self._auto = self._masc_auto_previo
            if self._auto:
                self._auto_next = time.time() + 3.0
            self._refresh_auto_label()

        self._mask_decidir = decidir
        ctk.CTkButton(fila, text=t("demo_mask_approve"), height=40,
                      font=T.bold(T.FONT_SM), fg_color=T.COLOR_OK,
                      text_color="#000", command=lambda: decidir(True)).pack(
            side="left", expand=True, fill="x", padx=4)
        ctk.CTkButton(fila, text=t("demo_mask_reject"), height=40,
                      font=T.bold(T.FONT_SM), fg_color=T.BG_INPUT,
                      text_color=T.TEXT_PRI, command=lambda: decidir(False)).pack(
            side="left", expand=True, fill="x", padx=4)

    # ── bucle ─────────────────────────────────────────────────────────────
    def _loop(self) -> None:
        if not self._running:
            return
        self._mask_poll()
        frame = self._source.read()
        if frame is not None:
            if self._cal_left > 0:
                self._patternmod.calibrate(frame)
                self._cal_left -= 1
                self._cal_lbl.configure(
                    text=t("demo_calibrating") if self._cal_left else "")
            elif self._masc_fase == "aprender":
                self._mask_tick(frame)
            else:
                self._auto_tick()
                self._idle_tick()
            self._view = self._paint(self._draw_canvas, frame, "_photo_canvas")
            annotated = self._inspect(frame)
            self._paint(self._eyve_canvas, annotated, "_photo_eyve")
        self.after(33, self._loop)

    def _inspect(self, frame: np.ndarray) -> np.ndarray:
        annotated = frame.copy()
        fh, fw = frame.shape[:2]

        # ── YOLO: nombra lo que le ensenaron ─────────────────────────────
        raw: list[RawDetection] = []
        nombres: list[str] = []
        if self._worker is not None:
            self._worker.push_frame(frame)
            result = self._worker.get_result()
            if result is not None:
                self._ultimas_dets = [
                    RawDetection(d.class_name, d.confidence,
                                 int(d.x1), int(d.y1), int(d.x2), int(d.y2))
                    for d in result.detections if d.confidence >= 0.35]
                nombres = sorted({d.label for d in self._ultimas_dets})
                self._yolo_lbl.configure(
                    text=", ".join(nombres) if nombres else t("demo_nothing"))
        raw = list(self._ultimas_dets)

        # ── Mascara: compara contra la tela que se aprobo ────────────────
        regiones_masc: list = []
        if self._mascara is not None and self._masc_fase == "activa":
            try:
                regiones_masc = self._mascara.analizar(frame)
                raw += [RawDetection(_MASK_LABEL, 1.0, *r) for r in regiones_masc]
                if not self._mascara.enganchada:
                    txt = t("demo_mask_nolock")
                elif regiones_masc:
                    txt = t("demo_mask_found", n=len(regiones_masc))
                else:
                    txt = t("demo_mask_ok")
                if self._mask_lbl.cget("text") != txt:
                    self._mask_lbl.configure(text=txt)
            except Exception as e:
                log.debug(f"demo mascara: {e}")

        # ── Patron: corre siempre, no necesita modelo ────────────────────
        if self._patternmod.enabled and self._patternmod.calibrated:
            try:
                self._patternmod.analyze(frame)
                # Las anomalias entran al MISMO tracker, con su propia
                # clase. Asi heredan la confirmacion por frames —que es lo
                # que mata el parpadeo de una region que aparece un instante—
                # y el modulo de conteo las cuenta como lo que son: defectos.
                # Las que YOLO ya nombro se descartan para no contar dos
                # veces el mismo defecto.
                raw += self._patternmod.as_detections(
                    named=[d.bbox for d in self._ultimas_dets] +
                    list(regiones_masc))
                resumen = self._patternmod.summary()
                if resumen != self._pat_last:
                    self._pat_last = resumen
                    self._pat_lbl.configure(text=resumen or "—")
            except Exception as e:
                log.debug(f"demo pattern: {e}")

        # ── un solo tracker para los dos motores ─────────────────────────
        tracks = self._tracker.update(raw, frame)
        hay_defecto = False
        for tr in tracks:
            if not tr.confirmed:
                continue
            hay_defecto = True
            x1, y1, x2, y2 = tr.bbox
            if tr.label == PatternModule.ANOMALY_LABEL:
                col, etq = (255, 120, 255), f"? #{tr.id}"
            elif tr.label == _MASK_LABEL:
                col, etq = (60, 154, 255), f"{_MASK_LABEL} #{tr.id}"
            else:
                col = {"rayon": (0, 215, 255),
                       "mancha": (255, 190, 0)}.get(tr.label, (0, 230, 118))
                etq = f"{tr.label} #{tr.id}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
            put_text(annotated, etq, (x1, max(14, y1 - 6)),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        self._counting.update_tracks(
            tracks, expired=self._tracker.last_expired, frame_wh=(fw, fh))
        self._counting.draw(annotated)

        total = self._counting.total
        if total != self._count_total:
            self._count_total = total
            self._refresh_count_label()

        estado = (InspectionStatus.NOT_OK if hay_defecto
                  else InspectionStatus.OK)
        if estado != self._last_status:
            self._last_status = estado
            if estado == InspectionStatus.NOT_OK:
                self._status_lbl.configure(text=t("demo_defect"),
                                           text_color=T.COLOR_NOK)
            else:
                self._status_lbl.configure(text=t("demo_clean"),
                                           text_color=T.COLOR_OK)
        return annotated

    def _paint(self, canvas: tk.Canvas, frame: np.ndarray, attr: str):
        """
        Dibuja *frame* ajustado al canvas; devuelve el mapeo canvas↔frame.

        Reutiliza el mismo PhotoImage y el mismo item del canvas en vez de
        crear uno nuevo cada frame.  Crear el PhotoImage y rehacer el item
        costaba 14.4 de los 18.2 ms que tarda un repintado a tamano de
        kiosco; con paste() sobre el que ya existe son 14.7 ms en total.
        Solo se rehacen cuando cambia el tamano, que pasa al entrar o salir
        de pantalla completa y al redimensionar la ventana.
        """
        try:
            cw = canvas.winfo_width()
            ch = canvas.winfo_height()
            if cw < 10 or ch < 10:
                return None
            fh, fw = frame.shape[:2]
            scale = min(cw / fw, ch / fh, T.max_escala_demo())
            nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
            small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)

            photo = getattr(self, attr, None)
            item = getattr(self, attr + "_item", None)
            if (photo is None or item is None
                    or photo.width() != nw or photo.height() != nh):
                canvas.delete("all")
                photo = ImageTk.PhotoImage(img)
                setattr(self, attr, photo)   # evita que el GC se lo lleve
                item = canvas.create_image(cw // 2, ch // 2, image=photo,
                                           anchor="center")
                setattr(self, attr + "_item", item)
            else:
                photo.paste(img)
                canvas.coords(item, cw // 2, ch // 2)
            return (fw, fh, nw, nh, (cw - nw) // 2, (ch - nh) // 2)
        except Exception:
            return None
