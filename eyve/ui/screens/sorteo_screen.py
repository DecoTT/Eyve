"""
Sorteo de tablillas: golden finger con cinta Kapton, OK/NG por pieza y lote.

La pantalla hace el sorteo tal como se hace en una recepción:

1. Se abre el lote con lo que trae la caja: número de parte, lote, date
   code y cantidad; se elige el modelo de tablilla.
2. Pieza por pieza, la inspección dice OK o NG, con el defecto, su medida,
   la zona (bonding / non-bonding) y la regla que lo rechazó.  En la foto se
   ven las zonas, el contorno esperado de cada pad, la orilla de la cinta y
   cada hallazgo; abajo, la lupa de los peores.
3. El registro lleva OK, NG, NG por defecto y la posición de cada pieza en
   el empaque (bolsa, arreglo, posición) para segregar; se guarda conforme
   avanza y al cerrar el lote.

Fuentes de imágenes:
  - **Simulada**: tablillas sintéticas con defectos sembrados (la verdad se
    ve junto al resultado, para que se vea cuándo acierta y cuándo no);
  - **Carpeta**: fotos reales o guardadas, en orden de nombre;
  - **Cámara**: la tablilla bajo la cámara.  Se ve en vivo (con la nitidez,
    para enfocar) hasta que se inspecciona; la foto se toma a la resolución
    más alta que dé la cámara (`sorteo_camara_res` en config, y la cámara
    `sorteo_camara`).  La escala no se calibra: se mide en cada tablilla con
    el paso de los pads; si sale más gruesa que `ESCALA_MIN_UM` se avisa.
  - **Guardar todas las fotos**: guarda la foto sin dibujos de cada pieza
    (para medir y reentrenar con tablillas reales), no solo las NG.

La receta (modelos y criterios) se carga de un JSON.  Sin receta cargada se
usa la de ejemplo, con valores inventados: los criterios de un cliente no
viven en el repo.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from tkinter import filedialog
from typing import TYPE_CHECKING, Optional

import customtkinter as ctk
import tkinter as tk
import cv2
import numpy as np
from PIL import Image, ImageTk

from eyve.core import config
from eyve.demo import golden_finger as GD
from eyve.i18n import t
from eyve.modules import gf_receta as GR
from eyve.modules.golden_finger import InspectorGF, dibujar, lupa
from eyve.production.lote_sorteo import LoteSorteo, carpeta_sorteos
from eyve.ui import theme as T

if TYPE_CHECKING:
    from eyve.ui.app import EyveApp

_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
#: con más µm por pixel que esto, la cámara está lejos para lo chico
ESCALA_MIN_UM = 25.0
#: pausa entre piezas en automático (s)
_PAUSA_AUTO = 1.2



def _texto_duda(receta: dict) -> str:
    """Qué hace la receta con lo que cae junto a su límite (vacío si nada)."""
    k = receta.get("margen_revisar_incert", 0)
    pct = receta.get("margen_revisar_pct", 0)
    if not (k or pct):
        return ""
    banda = t("sorteo_duda_incert", k=k) if k else t("sorteo_duda_pct", p=pct)
    va = receta.get("duda_va_a", "revisar")
    return "\n" + t("sorteo_duda", banda=banda, va=t(f"sorteo_duda_{va}"))


def _orden(h: dict) -> int:
    """NG seguros primero, luego lo dudoso, luego lo tolerado."""
    return 1 if h.get("dudoso") else (0 if not h["ok"] else 2)

class SorteoScreen(ctk.CTkFrame):
    def __init__(self, master, app: "EyveApp", **kwargs):
        super().__init__(master, fg_color=T.BG_DARK, **kwargs)
        self._app = app
        self._receta = self._cargar_receta_guardada()
        self._modelo = next(iter(self._receta["modelos"]))
        self._inspector: Optional[InspectorGF] = None
        self._lote: Optional[LoteSorteo] = None
        self._fuente = "sim"
        self._carpeta: Optional[Path] = None
        self._archivos: list[Path] = []
        self._i_archivo = 0
        self._rng = np.random.default_rng(int(time.time()))
        self._auto = False
        self._ocupado = False
        self._pendiente = None           # resultado del hilo
        self._ultimo = None              # (resultado, escena|None, nombre)
        self._coinciden = [0, 0]
        self._photo = None
        self._lupas: list = []
        self._visible = False
        # cámara: el hilo deja aquí el último cuadro; la pantalla lo pinta
        # en vivo mientras `_vivo` (hasta que se inspecciona)
        self._cap = None
        self._cuadro: Optional[np.ndarray] = None
        self._cam_hilo: Optional[threading.Thread] = None
        self._cam_corre = False
        self._vivo = False
        self._t_vivo = 0.0
        self._guardar_todas = ctk.BooleanVar(value=bool(config.get("sorteo_guardar_todas", False)))
        self._build()
        self._aplicar_receta()

    # ── receta ───────────────────────────────────────────────────────────
    @staticmethod
    def _cargar_receta_guardada() -> dict:
        p = config.get("sorteo_receta", "")
        if p and Path(p).exists():
            try:
                return GR.cargar_receta(p)
            except Exception:
                pass
        return GR.receta_ejemplo()

    def _aplicar_receta(self) -> None:
        nombres = list(self._receta["modelos"])
        if self._modelo not in nombres:
            self._modelo = nombres[0]
        self._modelo_menu.configure(values=nombres)
        self._modelo_menu.set(self._modelo)
        avisos = self._receta.get("_avisos", [])
        txt = self._receta.get("nombre", "") + _texto_duda(self._receta)
        if avisos:
            txt += "\n⚠ " + t("sorteo_receta_geom") + ":\n" + "\n".join(avisos)
        self._receta_lbl.configure(text=txt, text_color=T.WARN if avisos else T.TEXT_PRI)
        self._sub_lbl.configure(text=t("sorteo_sub", receta=self._receta.get("nombre", "")))
        self._inspector = InspectorGF(self._receta, self._modelo)
        fa = self._receta.get("fuera_de_alcance", {})
        self._alcance_lbl.configure(
            text=t("sorteo_fuera") + "\n" + "\n".join(f"• {v}" for v in fa.values()))

    def _on_cargar_receta(self) -> None:
        p = filedialog.askopenfilename(title=t("sorteo_receta_btn"),
                                       filetypes=[("Receta", "*.json")])
        if not p:
            return
        try:
            self._receta = GR.cargar_receta(p)
        except Exception as e:
            self._motivo_lbl.configure(text=f"{t('sorteo_receta_err')}: {e}",
                                       text_color=T.COLOR_NOK)
            return
        config.set("sorteo_receta", p)
        self._aplicar_receta()

    def _on_modelo(self, nombre: str) -> None:
        self._modelo = nombre
        self._inspector = InspectorGF(self._receta, nombre)

    # ── layout ───────────────────────────────────────────────────────────
    def _build(self) -> None:
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        hdr = ctk.CTkFrame(self, fg_color=T.BG_CARD, corner_radius=0)
        hdr.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(hdr, text=t("sorteo_title"), font=T.bold(T.FONT_XL),
                     text_color=T.TEXT_PRI).pack(side="left", padx=20, pady=10)
        self._sub_lbl = ctk.CTkLabel(hdr, text="", font=T.font(T.FONT_SM),
                                     text_color=T.TEXT_SEC)
        self._sub_lbl.pack(side="left", padx=6)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=12, pady=8)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=1, minsize=380)

        # ── izquierda: la foto, la lupa, los hallazgos ──────────────────
        izq = ctk.CTkFrame(body, fg_color=T.BG_CARD, corner_radius=10)
        izq.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        izq.grid_columnconfigure(0, weight=1)
        izq.grid_rowconfigure(0, weight=3)
        izq.grid_rowconfigure(2, weight=2)
        self._canvas = tk.Canvas(izq, bg="#0a0a0a", highlightthickness=0, height=260)
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=12, pady=(12, 6))
        self._canvas.bind("<Configure>", lambda _e: self._repintar())

        fila = ctk.CTkFrame(izq, fg_color="transparent")
        fila.grid(row=1, column=0, sticky="ew", padx=12)
        self._lupa_cv = []
        for _ in range(3):
            c = tk.Canvas(fila, bg="#0a0a0a", highlightthickness=0, width=170, height=170)
            c.pack(side="left", padx=(0, 8), pady=4)
            self._lupa_cv.append(c)
        self._verdad_lbl = ctk.CTkLabel(fila, text="", font=T.font(T.FONT_SM),
                                        text_color=T.TEXT_SEC, justify="left",
                                        anchor="nw", wraplength=420)
        self._verdad_lbl.pack(side="left", fill="both", expand=True, padx=6)

        self._hall_box = ctk.CTkTextbox(izq, font=T.font(T.FONT_SM), wrap="word",
                                        fg_color=T.BG_INPUT, text_color=T.TEXT_PRI)
        self._hall_box.grid(row=2, column=0, sticky="nsew", padx=12, pady=(6, 12))
        self._hall_box.configure(state="disabled")

        # ── derecha: lote, fuente, resultado, conteo ────────────────────
        der = ctk.CTkScrollableFrame(body, fg_color=T.BG_CARD, corner_radius=10)
        der.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        der.grid_columnconfigure(1, weight=1)
        r = 0

        def titulo(txt):
            nonlocal r
            ctk.CTkLabel(der, text=txt, font=T.bold(T.FONT_SM), text_color=T.ACCENT2,
                         anchor="w").grid(row=r, column=0, columnspan=2, sticky="ew",
                                          padx=14, pady=(12, 2))
            r += 1

        titulo(t("sorteo_lote"))
        self._campos = {}
        for clave, defecto in (("pn", ""), ("lt", ""), ("dc", ""), ("cant", "180")):
            ctk.CTkLabel(der, text=t(f"sorteo_{clave}"), font=T.font(T.FONT_SM),
                         text_color=T.TEXT_SEC, anchor="w").grid(row=r, column=0, sticky="w",
                                                                 padx=(14, 6), pady=2)
            e = ctk.CTkEntry(der, height=30)
            e.insert(0, defecto)
            e.grid(row=r, column=1, sticky="ew", padx=(0, 14), pady=2)
            self._campos[clave] = e
            r += 1
        ctk.CTkLabel(der, text=t("sorteo_modelo"), font=T.font(T.FONT_SM),
                     text_color=T.TEXT_SEC, anchor="w").grid(row=r, column=0, sticky="w",
                                                             padx=(14, 6), pady=2)
        self._modelo_menu = ctk.CTkOptionMenu(der, values=["-"], command=self._on_modelo)
        self._modelo_menu.grid(row=r, column=1, sticky="ew", padx=(0, 14), pady=2)
        r += 1
        ctk.CTkLabel(der, text=t("sorteo_receta"), font=T.font(T.FONT_SM),
                     text_color=T.TEXT_SEC, anchor="w").grid(row=r, column=0, sticky="nw",
                                                             padx=(14, 6), pady=2)
        self._receta_lbl = ctk.CTkLabel(der, text="", font=T.font(T.FONT_XS),
                                        text_color=T.TEXT_PRI, anchor="w", justify="left",
                                        wraplength=220)
        self._receta_lbl.grid(row=r, column=1, sticky="ew", padx=(0, 14), pady=2)
        r += 1
        ctk.CTkButton(der, text=t("sorteo_receta_btn"), height=28, fg_color=T.BG_INPUT,
                      text_color=T.TEXT_PRI, command=self._on_cargar_receta).grid(
            row=r, column=1, sticky="ew", padx=(0, 14), pady=2)
        r += 1
        self._lote_btn = ctk.CTkButton(der, text=t("sorteo_abrir"), height=36,
                                       font=T.bold(T.FONT_SM), fg_color=T.ACCENT2,
                                       text_color="#000", command=self._on_lote)
        self._lote_btn.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=(6, 2))
        r += 1
        self._lote_lbl = ctk.CTkLabel(der, text=t("sorteo_sin_lote"), font=T.font(T.FONT_XS),
                                      text_color=T.TEXT_DIM, anchor="w", justify="left",
                                      wraplength=330)
        self._lote_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14)
        r += 1

        titulo(t("sorteo_fuente"))
        self._fuente_seg = ctk.CTkSegmentedButton(
            der, values=[t("sorteo_sim"), t("sorteo_carpeta"), t("sorteo_camara")],
            command=self._on_fuente)
        self._fuente_seg.set(t("sorteo_sim"))
        self._fuente_seg.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=2)
        r += 1
        self._fuente_lbl = ctk.CTkLabel(der, text=t("sorteo_sim_hint"), font=T.font(T.FONT_XS),
                                        text_color=T.TEXT_DIM, anchor="w", justify="left",
                                        wraplength=330)
        self._fuente_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14)
        r += 1

        ctrl = ctk.CTkFrame(der, fg_color="transparent")
        ctrl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=(10, 2))
        self._sig_btn = ctk.CTkButton(ctrl, text=t("sorteo_siguiente"), height=40,
                                      font=T.bold(T.FONT_SM), fg_color=T.ACCENT,
                                      text_color="#000", command=self._on_siguiente)
        self._sig_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self._auto_btn = ctk.CTkButton(ctrl, text=t("sorteo_auto"), height=40, width=110,
                                       font=T.bold(T.FONT_SM), fg_color=T.BG_INPUT,
                                       text_color=T.TEXT_PRI, command=self._on_auto)
        self._auto_btn.pack(side="left")
        r += 1
        self._vivo_btn = ctk.CTkButton(der, text=t("sorteo_vivo"), height=28, fg_color=T.BG_INPUT,
                                       text_color=T.TEXT_PRI, command=self._on_vivo)
        self._vivo_fila = r
        r += 1
        ctk.CTkCheckBox(der, text=t("sorteo_guardar_todas"), variable=self._guardar_todas,
                        font=T.font(T.FONT_XS), text_color=T.TEXT_SEC,
                        command=lambda: config.set("sorteo_guardar_todas",
                                                   bool(self._guardar_todas.get()))).grid(
            row=r, column=0, columnspan=2, sticky="w", padx=14, pady=(2, 2))
        r += 1

        titulo(t("sorteo_resultado"))
        self._veredicto = ctk.CTkLabel(der, text="—", anchor="w",
                                       font=ctk.CTkFont(size=48, weight="bold"),
                                       text_color=T.TEXT_DIM)
        self._veredicto.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14)
        r += 1
        self._pos_lbl = ctk.CTkLabel(der, text="", font=T.font(T.FONT_SM),
                                     text_color=T.TEXT_SEC, anchor="w")
        self._pos_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14)
        r += 1
        self._motivo_lbl = ctk.CTkLabel(der, text="", font=T.font(T.FONT_SM),
                                        text_color=T.TEXT_PRI, anchor="w", justify="left",
                                        wraplength=330)
        self._motivo_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=(2, 4))
        r += 1
        # una pieza en REVISAR la ve una persona y aquí deja lo que decidió
        self._rev_frame = ctk.CTkFrame(der, fg_color="transparent")
        self._rev_frame.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 4))
        self._rev_ok_btn = ctk.CTkButton(self._rev_frame, text=t("sorteo_revisada_ok"),
                                         height=30, fg_color=T.COLOR_OK, text_color="#000",
                                         command=lambda: self.resolver(True))
        self._rev_ng_btn = ctk.CTkButton(self._rev_frame, text=t("sorteo_revisada_ng"),
                                         height=30, fg_color=T.COLOR_NOK, text_color="#000",
                                         command=lambda: self.resolver(False))
        self._pz_revisar = None
        r += 1

        titulo(t("sorteo_conteo"))
        self._conteo_lbl = ctk.CTkLabel(der, text="", font=T.bold(T.FONT_MD),
                                        text_color=T.TEXT_PRI, anchor="w", justify="left")
        self._conteo_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14)
        r += 1
        self._ngdef_lbl = ctk.CTkLabel(der, text="", font=T.font(T.FONT_SM),
                                       text_color=T.TEXT_SEC, anchor="w", justify="left",
                                       wraplength=330)
        self._ngdef_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14)
        r += 1
        self._escala_lbl = ctk.CTkLabel(der, text="", font=T.font(T.FONT_XS),
                                        text_color=T.TEXT_DIM, anchor="w", justify="left",
                                        wraplength=330)
        self._escala_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=(6, 0))
        r += 1
        ctk.CTkButton(der, text=t("sorteo_abrir_carpeta"), height=28, fg_color=T.BG_INPUT,
                      text_color=T.TEXT_PRI, command=self._on_abrir_carpeta).grid(
            row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=(8, 2))
        r += 1
        self._alcance_lbl = ctk.CTkLabel(der, text="", font=T.font(T.FONT_XS),
                                         text_color=T.TEXT_DIM, anchor="w", justify="left",
                                         wraplength=330)
        self._alcance_lbl.grid(row=r, column=0, columnspan=2, sticky="ew", padx=14, pady=(10, 14))
        self._refrescar_conteo()

    # ── ciclo de vida ────────────────────────────────────────────────────
    def on_show(self) -> None:
        self._visible = True
        self.after(80, self._poll)

    def on_hide(self) -> None:
        self._visible = False
        self._set_auto(False)
        self._cerrar_camara()

    def on_close(self) -> None:
        self.on_hide()
        if self._lote is not None and self._lote.piezas:
            try:
                self._lote.guardar()
            except Exception:
                pass

    # ── lote ─────────────────────────────────────────────────────────────
    def _on_lote(self) -> None:
        if self._lote is None or self._lote.cerrado:
            self.abrir_lote()
        else:
            self.cerrar_lote()

    def abrir_lote(self) -> None:
        c = {k: e.get().strip() for k, e in self._campos.items()}
        try:
            cant = int(c["cant"] or 0)
        except ValueError:
            cant = 0
        if not c["pn"] or not c["lt"] or cant <= 0:
            self._lote_lbl.configure(text=t("sorteo_faltan_datos"), text_color=T.COLOR_NOK)
            return
        self._lote = LoteSorteo(numero_parte=c["pn"], lote=c["lt"], date_code=c["dc"],
                                cantidad=cant, modelo=self._modelo,
                                receta=self._receta.get("nombre", ""),
                                carpeta=Path(config.get("sorteo_dir", "") or carpeta_sorteos()))
        for e in self._campos.values():
            e.configure(state="disabled")
        self._modelo_menu.configure(state="disabled")
        self._lote_btn.configure(text=t("sorteo_cerrar"), fg_color=T.WARN)
        self._lote_lbl.configure(text=t("sorteo_lote_abierto", dir=self._lote._dir()),
                                 text_color=T.TEXT_SEC)
        self._coinciden = [0, 0]
        self._refrescar_conteo()

    def cerrar_lote(self) -> Optional[Path]:
        if self._lote is None:
            return None
        self._set_auto(False)
        d = self._lote.cerrar()
        for e in self._campos.values():
            e.configure(state="normal")
        self._modelo_menu.configure(state="normal")
        self._lote_btn.configure(text=t("sorteo_abrir"), fg_color=T.ACCENT2)
        self._lote_lbl.configure(
            text=t("sorteo_lote_cerrado", ok=self._lote.ok_count, ng=self._lote.ng_count,
                   rev=self._lote.revisar_count, dir=d), text_color=T.ACCENT)
        self._mostrar_revision(None)
        self._refrescar_conteo()
        return d

    def _on_abrir_carpeta(self) -> None:
        d = self._lote._dir() if self._lote else carpeta_sorteos()
        Path(d).mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(d))          # noqa: S606 (Windows)
        except Exception:
            pass

    # ── fuente ───────────────────────────────────────────────────────────
    def _on_fuente(self, valor: str) -> None:
        if valor != t("sorteo_camara"):
            self._cerrar_camara()
        if valor == t("sorteo_camara"):
            self.usar_camara(int(config.get("sorteo_camara", 0) or 0))
            return
        if valor == t("sorteo_carpeta"):
            d = filedialog.askdirectory(title=t("sorteo_carpeta"))
            if not d:
                self._fuente_seg.set(t("sorteo_sim"))
                return
            self.usar_carpeta(Path(d))
        else:
            self._fuente = "sim"
            self._fuente_lbl.configure(text=t("sorteo_sim_hint"))

    def usar_carpeta(self, d: Path) -> None:
        self._carpeta = Path(d)
        self._archivos = sorted(p for p in self._carpeta.iterdir()
                                if p.suffix.lower() in _EXT)
        self._i_archivo = 0
        self._fuente = "carpeta"
        self._fuente_seg.set(t("sorteo_carpeta"))
        self._fuente_lbl.configure(text=t("sorteo_carpeta_hint", n=len(self._archivos),
                                          dir=self._carpeta))

    # ── cámara ───────────────────────────────────────────────────────────
    def usar_camara(self, idx: int) -> None:
        self._fuente = "camara"
        self._fuente_seg.set(t("sorteo_camara"))
        self._fuente_lbl.configure(text=t("sorteo_camara_abriendo", i=idx))
        self._vivo_btn.grid(row=self._vivo_fila, column=0, columnspan=2, sticky="ew",
                            padx=14, pady=(2, 2))
        if self._cap is not None:
            return

        def abrir():
            from eyve.ui.screens.capture_screen import _open_camera
            cap = _open_camera(idx)
            if cap is None or not cap.isOpened():
                self._pendiente_cam = t("sorteo_camara_no", i=idx)
                return
            # la foto que se inspecciona va a la resolución más alta que dé
            # la cámara: la pide grande y la cámara da la más cercana
            w, h = (int(v) for v in str(config.get("sorteo_camara_res", "3840x2160")).split("x"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self._cap = cap
            self._cam_corre = True
            while self._cam_corre:
                ok, fr = cap.read()
                if ok and fr is not None:
                    self._cuadro = fr
                else:
                    time.sleep(0.05)
            from eyve.camera.release import release_async
            release_async(cap)
        self._pendiente_cam = None
        self._vivo = True
        self._cam_hilo = threading.Thread(target=abrir, daemon=True)
        self._cam_hilo.start()

    def _cerrar_camara(self) -> None:
        self._cam_corre = False
        self._cap = None
        self._cuadro = None
        self._vivo = False
        try:
            self._vivo_btn.grid_remove()
        except Exception:
            pass

    def _on_vivo(self) -> None:
        self._vivo = True

    @staticmethod
    def nitidez(img: np.ndarray) -> float:
        """Qué tan enfocada está la parte central (más alto = mejor foco)."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        g = g[h // 4:3 * h // 4, w // 4:3 * w // 4]
        if max(g.shape) > 1000:
            f = 1000 / max(g.shape)
            g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(g, cv2.CV_32F).var())

    def _pintar_vivo(self) -> None:
        fr = self._cuadro
        if fr is None:
            return
        self._ultimo_vivo = fr
        try:
            cw, ch = self._canvas.winfo_width(), self._canvas.winfo_height()
            fh, fw = fr.shape[:2]
            esc = min(cw / fw, ch / fh)
            chico = cv2.resize(fr, (max(1, int(fw * esc)), max(1, int(fh * esc))),
                               interpolation=cv2.INTER_AREA)
            self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(chico, cv2.COLOR_BGR2RGB)))
            self._canvas.delete("all")
            self._canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
            self._fuente_lbl.configure(text=t("sorteo_camara_vivo", w=fw, h=fh,
                                              n=self.nitidez(fr)))
        except Exception:
            pass

    # ── inspeccionar ─────────────────────────────────────────────────────
    def _on_siguiente(self) -> None:
        self.siguiente()

    def siguiente(self) -> bool:
        """Lanza la inspección de la siguiente pieza (en un hilo)."""
        if self._ocupado:
            return False
        if self._lote is not None and not self._lote.cerrado \
                and self._lote.inspeccionadas >= self._lote.cantidad:
            self.cerrar_lote()
            return False
        cuadro = None
        if self._fuente == "camara":
            if self._cuadro is None:
                self._motivo_lbl.configure(text=t("sorteo_camara_sin"), text_color=T.WARN)
                self._set_auto(False)
                return False
            cuadro = self._cuadro.copy()
            self._vivo = False
        if self._fuente == "carpeta":
            if self._i_archivo >= len(self._archivos):
                self._motivo_lbl.configure(text=t("sorteo_carpeta_fin"), text_color=T.WARN)
                self._set_auto(False)
                return False
            path = self._archivos[self._i_archivo]
            self._i_archivo += 1
        else:
            path = None
        self._ocupado = True
        insp, receta, modelo = self._inspector, self._receta, self._modelo
        rng = self._rng

        def trabajo():
            try:
                if cuadro is not None:
                    esc, img, nombre = None, cuadro, ""
                elif path is None:
                    esc = GD.pieza_al_azar(receta, modelo, rng)
                    img, nombre = esc.img, ""
                else:
                    esc = None
                    data = np.fromfile(str(path), np.uint8)
                    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    nombre = path.name
                    if img is None:
                        raise ValueError(f"no se pudo leer {path.name}")
                res = insp.inspeccionar(img)
                res.original = img
                anot = dibujar(res)
                self._pendiente = ("ok", res, esc, nombre, anot)
            except Exception as e:                  # se muestra, no revienta
                self._pendiente = ("error", str(e))
        threading.Thread(target=trabajo, daemon=True).start()
        return True

    def _poll(self) -> None:
        if not self._visible or not self.winfo_exists():
            return
        if getattr(self, "_pendiente_cam", None):
            self._fuente_lbl.configure(text=self._pendiente_cam)
            self._pendiente_cam = None
            self._cerrar_camara()
        if self._vivo and self._fuente == "camara" and time.time() - self._t_vivo > 0.12:
            self._t_vivo = time.time()
            self._pintar_vivo()
        if self._pendiente is not None:
            p, self._pendiente = self._pendiente, None
            self._ocupado = False
            if p[0] == "error":
                self._motivo_lbl.configure(text=p[1], text_color=T.COLOR_NOK)
                self._set_auto(False)
            else:
                self._mostrar(*p[1:])
                if self._auto:
                    self.after(int(_PAUSA_AUTO * 1000), self._auto_paso)
        self.after(60, self._poll)

    def _auto_paso(self) -> None:
        if self._auto and self._visible:
            if not self.siguiente() and not self._ocupado:
                self._set_auto(False)

    def _on_auto(self) -> None:
        self._set_auto(not self._auto)
        if self._auto:
            self.siguiente()

    def _set_auto(self, v: bool) -> None:
        self._auto = v
        self._auto_btn.configure(text=t("sorteo_parar") if v else t("sorteo_auto"),
                                 fg_color=T.ACCENT2 if v else T.BG_INPUT,
                                 text_color="#000" if v else T.TEXT_PRI)

    # ── mostrar ──────────────────────────────────────────────────────────
    def _mostrar(self, res, esc, nombre, anot) -> None:
        self._ultimo = (res, esc, nombre, anot)
        imagen_guardada = ""
        if self._lote is not None and not self._lote.cerrado:
            if not res.ok:
                n = self._lote.inspeccionadas + 1
                d = self._lote._dir() / ("revisar" if res.revisar else "ng")
                d.mkdir(exist_ok=True)
                imagen_guardada = str(d / f"{n:04d}.jpg")
                cv2.imencode(".jpg", anot)[1].tofile(imagen_guardada)
            if self._guardar_todas.get() and getattr(res, "original", None) is not None:
                d = self._lote._dir() / "fotos"
                d.mkdir(exist_ok=True)
                foto = d / f"{self._lote.inspeccionadas + 1:04d}.jpg"
                cv2.imencode(".jpg", res.original, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tofile(str(foto))
                imagen_guardada = imagen_guardada or str(foto)
            pz = self._lote.registrar(res.ok, res.hallazgos,
                                      imagen=nombre or imagen_guardada, revisar=res.revisar)
            self._pos_lbl.configure(text=t("sorteo_pos", n=pz.n, b=pz.bolsa, a=pz.arreglo,
                                           p=pz.posicion))
            # al ajustar (se guardan todas) la persona juzga cada pieza
            self._mostrar_revision(pz if res.revisar or self._guardar_todas.get() else None)
        else:
            self._pos_lbl.configure(text=t("sorteo_sin_registro") + (f"  ·  {nombre}" if nombre else ""))
            self._mostrar_revision(None)
        ver = res.veredicto
        self._veredicto.configure(text=ver, text_color={"OK": T.COLOR_OK, "NG": T.COLOR_NOK}
                                  .get(ver, T.WARN))
        if res.ok:
            tol = len(res.hallazgos)
            self._motivo_lbl.configure(
                text=t("sorteo_ok_tol", n=tol) if tol else t("sorteo_ok_limpia"),
                text_color=T.TEXT_SEC)
        elif res.revisar:
            self._motivo_lbl.configure(
                text=t("sorteo_revisar_motivo") + "\n" + "\n".join(h["motivo"] for h in res.dudosos),
                text_color=T.WARN)
        else:
            self._motivo_lbl.configure(text="\n".join(h["motivo"] for h in res.ng),
                                       text_color=T.COLOR_NOK)
        # hallazgos, de los que rechazan a los tolerados
        lineas = []
        for h in sorted(res.hallazgos, key=_orden):
            marca = "?" if h.get("dudoso") else ("✔" if h["ok"] else "✘")
            pad = f"pad {h['pad']} · " if h.get("pad") is not None else ""
            nota = f"  ({h['nota']})" if h.get("nota") else ""
            lineas.append(f"{marca} {pad}{h['motivo']}{nota}")
        self._hall_box.configure(state="normal")
        self._hall_box.delete("1.0", "end")
        self._hall_box.insert("1.0", "\n".join(lineas) or t("sorteo_nada"))
        self._hall_box.configure(state="disabled")
        # la verdad, si es sintética
        if esc is not None:
            self._coinciden[1] += 1
            igual = res.veredicto == ("OK" if esc.ok else "NG")
            self._coinciden[0] += igual
            sembr = "\n".join(("✘ " if not d["ok"] else "✔ ") + d["motivo"] for d in esc.verdad) \
                or t("sorteo_sin_sembrado")
            self._verdad_lbl.configure(
                text=t("sorteo_verdad", v="OK" if esc.ok else "NG", sembr=sembr,
                       a=self._coinciden[0], n=self._coinciden[1]),
                text_color=T.TEXT_SEC if igual or res.revisar else T.WARN)
        else:
            self._verdad_lbl.configure(text="")
        if res.px_por_mm:
            k = res.geom.get("kapton", {})
            tras = k.get("traslape_mm")
            um = 1000 / res.px_por_mm
            txt = t("sorteo_escala", s=res.px_por_mm, um=um, ms=res.ms,
                    tras=f"{tras:.2f}" if tras is not None else "—")
            lejos = um > ESCALA_MIN_UM * 1.04
            if lejos:
                txt += "\n" + t("sorteo_escala_lejos", um=um, max=ESCALA_MIN_UM)
            self._escala_lbl.configure(text=txt, text_color=T.WARN if lejos else T.TEXT_DIM)
        self._repintar()
        self._pintar_lupas(res)
        self._refrescar_conteo()

    # ── revisión de una persona ──────────────────────────────────────────
    def _mostrar_revision(self, pz) -> None:
        self._pz_revisar = pz
        if pz is None:
            self._rev_ok_btn.pack_forget()
            self._rev_ng_btn.pack_forget()
        else:
            self._rev_ok_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
            self._rev_ng_btn.pack(side="left", expand=True, fill="x")

    def resolver(self, ok: bool) -> None:
        """La persona revisó la pieza que está en pantalla (en REVISAR, o al ajustar)."""
        pz = self._pz_revisar
        if pz is None or self._lote is None:
            return
        self._lote.corregir(pz.n, ok)
        self._veredicto.configure(text="OK" if ok else "NG",
                                  text_color=T.COLOR_OK if ok else T.COLOR_NOK)
        self._motivo_lbl.configure(text=t("sorteo_revisada", n=pz.n, r=pz.resultado),
                                   text_color=T.TEXT_SEC)
        self._mostrar_revision(None)
        self._refrescar_conteo()

    def _refrescar_conteo(self) -> None:
        L = self._lote
        if L is None:
            self._conteo_lbl.configure(text="—")
            self._ngdef_lbl.configure(text="")
            return
        self._conteo_lbl.configure(text=t("sorteo_cuenta", n=L.inspeccionadas, tot=L.cantidad,
                                          ok=L.ok_count, ng=L.ng_count, rev=L.revisar_count))
        ng = L.ng_por_defecto()
        self._ngdef_lbl.configure(text="\n".join(f"{GR.DEFECTOS.get(k, k)}: {v}"
                                                 for k, v in ng.most_common()))

    def _repintar(self) -> None:
        if self._ultimo is None:
            return
        frame = self._ultimo[3]
        try:
            cw, ch = self._canvas.winfo_width(), self._canvas.winfo_height()
            if cw < 10 or ch < 10:
                return
            fh, fw = frame.shape[:2]
            esc = min(cw / fw, ch / fh)
            nw, nh = max(1, int(fw * esc)), max(1, int(fh * esc))
            chico = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(chico, cv2.COLOR_BGR2RGB)))
            self._canvas.delete("all")
            self._canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
        except Exception:
            pass

    def _pintar_lupas(self, res) -> None:
        self._lupas = []
        orden = sorted([h for h in res.hallazgos if "bbox" in h], key=_orden)[:3]
        for k, c in enumerate(self._lupa_cv):
            c.delete("all")
            if k >= len(orden):
                continue
            h = orden[k]
            rec = lupa(res, h, 170)
            if rec is None:
                continue
            ph = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(rec, cv2.COLOR_BGR2RGB)))
            self._lupas.append(ph)
            c.create_image(85, 85, image=ph, anchor="center")
            col = T.WARN if h.get("dudoso") else (T.COLOR_NOK if not h["ok"] else T.TEXT_SEC)
            c.create_rectangle(1, 1, 169, 169, outline=col, width=2)
            c.create_text(6, 6, text=GR.DEFECTOS.get(h["tipo"], h["tipo"]).split(" (")[0],
                          anchor="nw", fill=col, font=("Segoe UI", 9, "bold"))
