"""
Producción: la cara del IC (Polaridad con máscara) y el sello de la cinta.

Aparte de production_screen.py para no engordarlo más: aquí van los
controles, el aprender/revisar/aprobar de las dos cosas y lo que el bucle
de producción les pasa en cada cuadro.  ProductionScreen hereda de esto.

El flujo es el de la máscara de impresión de la Demo:

    Aprender  -> junta piezas (o cuadros) buenas mientras corre la línea
    Revisar   -> una ventana con lo aprendido, sus anclas o franjas y la holgura
    Aprobar   -> con el nombre de quien aprueba; sin esto no se juzga nada
"""
from __future__ import annotations

import threading
from typing import Optional

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from eyve.core.logger import log
from eyve.i18n import t
from eyve.modules.mascara import SIN_APRENDER
from eyve.modules.sello_cinta import EJE_POCKET_MM
from eyve.production.ok_nok_logic import InspectionResult, InspectionStatus
from eyve.ui import theme as T

#: cuadros buenos para aprender el sello, y cada cuántos del bucle se toma uno
_SELLO_N = 12
_SELLO_CADA = 3


def _a_ctk(img_bgr):
    img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    return ctk.CTkImage(light_image=img, dark_image=img, size=img.size)


class CaraSelloMixin:
    # ── estado (lo llama ProductionScreen.__init__) ───────────────────────
    def _init_cara_sello(self) -> None:
        self._cara_buf: Optional[list] = None      # recortes mientras aprende
        self._cara_ids: set = set()
        self._cara_cand: dict = {}                 # track -> [veces quieta, nitidez, recorte]
        self._cara_listo = None                   # lo que deja el hilo
        self._cara_pend = None                     # versión por aprobar
        self._sello_left = 0
        self._sello_buf: list = []
        self._sello_i = 0
        self._last_frame: Optional[np.ndarray] = None
        self._meta_target = "count"                # a quién va el rectángulo dibujado
        self._sello_last = ""

    # ── controles de la cara (dentro de Polaridad) ────────────────────────
    def _build_cara(self, parent) -> None:
        self._cara_box = ctk.CTkFrame(parent, fg_color="transparent")
        row = ctk.CTkFrame(self._cara_box, fg_color="transparent")
        row.pack(fill="x", pady=1)
        self._cara_btn = ctk.CTkButton(
            row, text=t("cara_learn", n=self._polarity.CARA_PIEZAS), height=26,
            fg_color=T.BG_INPUT, border_width=1, border_color=T.BORDER,
            font=T.font(T.FONT_XS), command=self._cara_learn_click)
        self._cara_btn.pack(side="left", fill="x", expand=True)
        self._cara_rev_btn = ctk.CTkButton(
            row, text=t("cara_review_btn"), height=26, width=70,
            fg_color=T.BG_INPUT, border_width=1, border_color=T.BORDER,
            font=T.font(T.FONT_XS), command=self._cara_review)
        self._cara_rev_btn.pack(side="right", padx=(4, 0))
        self._cara_lbl = ctk.CTkLabel(
            self._cara_box, text="", font=T.font(T.FONT_XS), text_color=T.TEXT_DIM,
            wraplength=210, justify="left", anchor="w")
        self._cara_lbl.pack(fill="x")
        self._cara_visible()

    def _cara_visible(self) -> None:
        if self._polarity.method == "mascara":
            if not self._cara_box.winfo_ismapped():
                self._cara_box.pack(fill="x", padx=12, pady=(0, 2), after=self._pol_status)
            self._refresh_cara()
        else:
            self._cara_box.pack_forget()

    def _refresh_cara(self) -> None:
        cara = self._polarity.cara
        if self._cara_buf is not None:
            txt = t("cara_learning", k=len(self._cara_buf), n=self._polarity.CARA_PIEZAS)
            col = T.ACCENT2
        elif self._cara_listo == "pensando":
            txt, col = t("cara_thinking"), T.ACCENT2
        else:
            vs = [f"{v.nombre}: " + (t("cara_ok_by", who=v.aprobada_por) if v.lista
                                    else t("cara_pending")) for v in cara.versiones]
            txt = "\n".join(vs) if vs else t("cara_none")
            col = T.TEXT_DIM if cara.listas else T.WARN
        self._cara_lbl.configure(text=txt, text_color=col)
        pend = any(not v.lista for v in cara.versiones)
        self._cara_rev_btn.configure(state="normal" if pend else "disabled")

    def _cara_learn_click(self) -> None:
        if not self._pro_ok and not self._polarity.enabled:
            self._cara_lbl.configure(text=t("lic_pro_required"), text_color=T.WARN)
            return
        cls = self._pol_class.get()
        if not cls or cls == "—":
            self._cara_lbl.configure(text=t("prod_mod_need_class"), text_color=T.WARN)
            return
        self._polarity.target_class = cls
        self._polarity.set_method("mascara")
        self._polarity.enabled = True
        self._pol_var.set(True)
        self._cara_buf, self._cara_ids, self._cara_cand = [], set(), {}
        self._refresh_cara()

    def _cara_tick(self, frame, tracks) -> None:
        """Junta piezas QUIETAS, una por track (ver PolarityModule.juntar_cara)."""
        self._last_frame = frame
        self._cara_poll()
        if self._cara_buf is None:
            return
        self._polarity.juntar_cara(tracks, frame, self._cara_buf, self._cara_ids,
                                   self._cara_cand)
        if len(self._cara_buf) < self._polarity.CARA_PIEZAS:
            if len(self._cara_buf) != getattr(self, "_cara_k", -1):
                self._cara_k = len(self._cara_buf)
                self._refresh_cara()
            return
        recortes, self._cara_buf = self._cara_buf, None
        self._cara_listo = "pensando"
        self._refresh_cara()
        pol = self._polarity

        def work():
            try:
                m = pol.aprender_cara(recortes)
                if m.estado == SIN_APRENDER:
                    raise ValueError("; ".join(m.informe.avisos) or "?")
                self._cara_listo = ("revisar", m, recortes[-1])
            except Exception as e:
                log.error(f"Polaridad mascara: {e}")
                self._cara_listo = ("fallo", str(e)[:80])

        threading.Thread(target=work, daemon=True).start()

    def _cara_poll(self) -> None:
        r = self._cara_listo
        if r is None or r == "pensando":
            return
        self._cara_listo = None
        if r[0] == "revisar":
            self._cara_pend = (r[1], r[2])
            self._refresh_cara()
            self._cara_review()
        else:
            self._refresh_cara()
            self._cara_lbl.configure(text=t("cara_failed", err=r[1]), text_color=T.WARN)

    def _cara_review(self) -> None:
        """Cara promedio con sus anclas | tinta con holgura | una pieza contra ella."""
        cara = self._polarity.cara
        m = next((v for v in cara.versiones if not v.lista), None)
        if m is None:
            return
        muestra = (self._cara_pend[1] if self._cara_pend and self._cara_pend[0] is m else None)
        top = ctk.CTkToplevel(self)
        top.title(t("cara_window"))
        top.configure(fg_color=T.BG_DARK)
        top.attributes("-topmost", True)
        ctk.CTkLabel(top, text=t("cara_window") + f"  ({m.nombre})", font=T.bold(T.FONT_MD),
                     text_color=T.ACCENT2).pack(padx=14, pady=(12, 2))
        inf = m.informe
        info = t("cara_info", n=inf.piezas, d=inf.descartadas, p=f"{inf.parecido:.0%}")
        if inf.avisos:
            info += "\n" + "\n".join(inf.avisos)
        ctk.CTkLabel(top, text=info, font=T.font(T.FONT_XS), text_color=T.TEXT_SEC,
                     justify="left").pack(padx=14)
        alertas = list(getattr(inf, "alertas", []) or [])
        if alertas:
            # lo primero que se lee: así como salió, no hay que aprobarla
            txt = "\n".join([t("cara_bad_title")] + ["• " + a for a in alertas]
                            + [t("cara_bad_hint")])
            ctk.CTkLabel(top, text=txt,
                         font=T.bold(T.FONT_XS), text_color=T.COLOR_NOK, justify="left",
                         wraplength=520).pack(padx=14, pady=(4, 0))
        lab = ctk.CTkLabel(top, text="")
        lab.pack(padx=14, pady=4)

        def pintar():
            lab._foto = _a_ctk(m.vista(muestra, lado=220))
            lab.configure(image=lab._foto)

        anc = ctk.CTkFrame(top, fg_color="transparent")
        anc.pack(fill="x", padx=14)
        ctk.CTkLabel(anc, text=t("cara_anchors"), font=T.bold(T.FONT_XS),
                     text_color=T.TEXT_PRI).pack(anchor="w")
        for a in m.anclas:
            v = ctk.BooleanVar(value=a.activa)
            tipo = t("cara_t_" + a.tipo)

            def cambia(nombre=a.nombre, var=v):
                m.activar(nombre, var.get())
                pintar()
            ctk.CTkCheckBox(anc, text=f"{a.nombre}  ({tipo})", variable=v,
                            font=T.font(T.FONT_XS), command=cambia).pack(anchor="w")
        ctk.CTkLabel(anc, text=t("cara_anchor_hint"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_DIM, wraplength=420, justify="left").pack(anchor="w")

        hol = ctk.CTkFrame(top, fg_color="transparent")
        hol.pack(fill="x", padx=14, pady=4)
        hl = ctk.CTkLabel(hol, text=t("cara_gap", v=f"{m.holgura:.1f}"), width=110,
                          font=T.font(T.FONT_XS), text_color=T.TEXT_SEC)
        hl.pack(side="left")

        def mueve(val):
            m.holgura = float(val)
            hl.configure(text=t("cara_gap", v=f"{m.holgura:.1f}"))
            pintar()
        sl = ctk.CTkSlider(hol, from_=0, to=5, number_of_steps=10, command=mueve)
        sl.set(m.holgura)
        sl.pack(side="left", fill="x", expand=True)

        quien = self._fila_aprobar(top, lambda nombre: aprobar(nombre), lambda: rechazar(),
                                   alertas=bool(alertas),
                                   otra_vez=lambda: (rechazar(), self._cara_learn_click()))

        def aprobar(nombre):
            try:
                m.aprobar(nombre)
            except ValueError as e:
                quien.configure(placeholder_text=str(e))
                return
            self._cara_pend = None
            top.destroy()
            self._rearm_polarity()
            self._refresh_cara()

        def rechazar():
            cara.quitar(m.nombre)
            self._cara_pend = None
            top.destroy()
            self._refresh_cara()

        pintar()

    def _fila_aprobar(self, top, aprobar, rechazar, alertas: bool = False, otra_vez=None):
        """
        Quién aprueba, Aprobar y Rechazar.  Con alertas, lo fácil es aprender
        de nuevo: Aprobar queda gris y apagado hasta marcar que se aprueba
        aunque salió mal.
        """
        forzar = None
        if alertas:
            arriba = ctk.CTkFrame(top, fg_color="transparent")
            arriba.pack(fill="x", padx=14, pady=(6, 0))
            if otra_vez is not None:
                ctk.CTkButton(arriba, text=t("cara_relearn"), height=30,
                              fg_color=T.ACCENT, text_color="#000", font=T.bold(T.FONT_XS),
                              command=otra_vez).pack(side="left")
            forzar = ctk.BooleanVar(value=False)
        fila = ctk.CTkFrame(top, fg_color="transparent")
        fila.pack(fill="x", padx=14, pady=(6, 12))
        ctk.CTkLabel(fila, text=t("cara_who"), font=T.font(T.FONT_XS),
                     text_color=T.TEXT_SEC).pack(side="left")
        quien = ctk.CTkEntry(fila, width=150, height=28, font=T.font(T.FONT_XS))
        quien.pack(side="left", padx=6)

        def ok():
            nombre = quien.get().strip()
            if not nombre:
                quien.configure(border_color=T.WARN)
                return
            aprobar(nombre)
        btn = ctk.CTkButton(fila, text=t("cara_approve"), width=90, height=28,
                            fg_color=T.ACCENT, text_color="#000", font=T.bold(T.FONT_XS),
                            command=ok)
        btn.pack(side="left", padx=4)
        ctk.CTkButton(fila, text=t("cara_reject"), width=90, height=28,
                      fg_color=T.BG_INPUT, font=T.font(T.FONT_XS),
                      command=rechazar).pack(side="left", padx=4)
        if forzar is not None:
            btn.configure(state="disabled", fg_color=T.BG_INPUT, text_color=T.TEXT_DIM)

            def cambia():
                if forzar.get():
                    btn.configure(state="normal", fg_color=T.WARN, text_color="#000")
                else:
                    btn.configure(state="disabled", fg_color=T.BG_INPUT, text_color=T.TEXT_DIM)
            ctk.CTkCheckBox(top, text=t("cara_force"), variable=forzar, command=cambia,
                            font=T.font(T.FONT_XS), text_color=T.WARN).pack(anchor="w", padx=14,
                                                                            pady=(0, 12))
        return quien

    # ── sello de la cinta ─────────────────────────────────────────────────
    def _build_sello(self, parent) -> None:
        mod = self._sello
        self._sello_var = ctk.BooleanVar(value=False)
        self._sello_chk = ctk.CTkCheckBox(
            parent, text=mod.name, variable=self._sello_var,
            font=T.font(T.FONT_XS), text_color=T.TEXT_PRI, command=self._sello_toggle)
        self._sello_chk.pack(padx=12, anchor="w", pady=(4, 0))
        if not self._pro_ok:
            self._sello_chk.configure(state="disabled", text=f"{mod.name}  (Pro)")
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", padx=12, pady=(2, 0))
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(fill="x", pady=1)
        ctk.CTkLabel(row, text=t("sello_width"), width=64, anchor="w",
                     font=T.font(T.FONT_XS), text_color=T.TEXT_DIM).pack(side="left")
        self._sello_ancho = ctk.CTkOptionMenu(
            row, values=[f"{k} mm" for k in EJE_POCKET_MM], width=120, height=24,
            fg_color=T.BG_INPUT, button_color=T.BG_INPUT,
            dropdown_fg_color=T.BG_CARD, font=T.font(T.FONT_XS),
            command=self._sello_ancho_change)
        self._sello_ancho.set(f"{mod.sello.ancho_cinta} mm")
        self._sello_ancho.pack(side="right")
        row2 = ctk.CTkFrame(box, fg_color="transparent")
        row2.pack(fill="x", pady=1)
        kw = dict(height=26, fg_color=T.BG_INPUT, border_width=1, border_color=T.BORDER,
                  font=T.font(T.FONT_XS))
        self._sello_draw_btn = ctk.CTkButton(row2, text=t("sello_draw"), width=80,
                                             command=self._sello_draw_click, **kw)
        self._sello_draw_btn.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row2, text=t("sello_dup"), width=64,
                      command=self._sello_dup, **kw).pack(side="left", padx=3)
        ctk.CTkButton(row2, text=t("sello_learn"), width=64,
                      command=self._sello_learn_click, **kw).pack(side="left")
        self._sello_lbl = ctk.CTkLabel(box, text="", font=T.font(T.FONT_XS),
                                       text_color=T.TEXT_DIM, wraplength=210,
                                       justify="left", anchor="w")
        self._sello_lbl.pack(fill="x")
        self._refresh_sello()

    def _refresh_sello(self, texto: str = "", color=None) -> None:
        s = self._sello.sello
        if not texto:
            if self._sello_left > 0:
                texto, color = t("sello_learning", k=_SELLO_N - self._sello_left, n=_SELLO_N), T.ACCENT2
            else:
                franjas = ", ".join(f"{f.nombre} {f.v_mm:.2f} mm" for f in s.franjas) or t("sello_no_strips")
                texto = franjas + "\n" + self._sello.estado_texto
                color = T.TEXT_DIM if s.lista else T.WARN
        self._sello_lbl.configure(text=texto, text_color=color or T.TEXT_DIM)

    def _sello_toggle(self) -> None:
        if self._sello_var.get() and not self._pro_ok:
            self._sello_var.set(False)
            return
        self._sello.enabled = self._sello_var.get()
        self._refresh_sello()

    def _sello_ancho_change(self, label: str) -> None:
        self._sello.sello.ancho_cinta = int(label.split()[0])
        self._refresh_sello()

    def _sello_draw_click(self) -> None:
        self._meta_target = "sello"
        self._meta_kind = "rect"
        self._meta_drawing = True
        self._sello_draw_btn.configure(fg_color=T.ACCENT2, text_color="#000")
        self._refresh_sello(t("sello_draw_hint"), T.ACCENT2)

    def _sello_rect(self, p1, p2) -> None:
        """El rectángulo dibujado se vuelve la primera franja (o la reemplaza)."""
        self._meta_target = "count"
        self._sello_draw_btn.configure(fg_color=T.BG_INPUT, text_color=T.TEXT_PRI)
        if self._last_frame is None:
            return
        caja = (min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1]))
        s = self._sello.sello
        nombre = s.franjas[0].nombre if s.franjas else t("sello_strip_a")
        f = s.franja_de_caja(self._last_frame, caja, nombre)
        if f is None:
            self._refresh_sello(t("sello_no_holes"), T.WARN)
            return
        # la primera se dibuja; la otra sale de duplicar
        s.franjas = []
        s.poner_franja(f)
        self._refresh_sello()

    def _sello_dup(self) -> None:
        s = self._sello.sello
        if not s.franjas:
            self._refresh_sello(t("sello_no_strips"), T.WARN)
            return
        s.franjas = s.franjas[:1]
        s.duplicar(s.franjas[0].nombre, t("sello_strip_b"))
        self._refresh_sello()

    def _sello_learn_click(self) -> None:
        if not self._pro_ok and not self._sello.enabled:
            self._refresh_sello(t("lic_pro_required"), T.WARN)
            return
        if not self._sello.sello.franjas:
            self._refresh_sello(t("sello_no_strips"), T.WARN)
            return
        self._sello_buf, self._sello_left, self._sello_i = [], _SELLO_N, 0
        self._sello.enabled = True
        self._sello_var.set(True)
        self._refresh_sello()

    def _sello_tick(self, frame, detections, annotated, inspection):
        """Lo que el bucle le pasa al sello en cada cuadro; puede vetar."""
        mod = self._sello
        if not mod.enabled:
            return inspection
        if self._sello_left > 0:
            self._sello_i += 1
            if self._sello_i % _SELLO_CADA == 0:
                self._sello_buf.append(frame.copy())
                self._sello_left -= 1
                self._refresh_sello()
                if self._sello_left == 0:
                    avisos = mod.sello.aprender(self._sello_buf)
                    self._sello_review(self._sello_buf[-1], avisos)
                    self._sello_buf = []
            return inspection
        v = mod.process(frame, detections, annotated)
        if v.label != self._sello_last:
            self._sello_last = v.label
            self._refresh_sello(v.label or self._sello.estado_texto,
                                T.COLOR_NOK if not v.ok else T.TEXT_DIM)
        if not v.ok and inspection.status != InspectionStatus.NOT_OK:
            inspection = InspectionResult(status=InspectionStatus.NOT_OK,
                                          triggered_by=v.triggered_by or "sello",
                                          confidence=1.0,
                                          detections=inspection.detections)
        return inspection

    def _sello_review(self, frame, avisos) -> None:
        s = self._sello.sello
        if s.estado == SIN_APRENDER:
            self._refresh_sello(t("cara_failed", err="; ".join(avisos)), T.WARN)
            return
        top = ctk.CTkToplevel(self)
        top.title(t("sello_window"))
        top.configure(fg_color=T.BG_DARK)
        top.attributes("-topmost", True)
        ctk.CTkLabel(top, text=t("sello_window"), font=T.bold(T.FONT_MD),
                     text_color=T.ACCENT2).pack(padx=14, pady=(12, 2))
        if avisos:
            ctk.CTkLabel(top, text="\n".join(avisos), font=T.font(T.FONT_XS),
                         text_color=T.WARN, justify="left").pack(padx=14)
        img = frame.copy()
        s._juzgar(frame)            # para tener la línea de los agujeros
        s.dibujar(img, [])
        h, w = img.shape[:2]
        esc = 520.0 / max(w, h)
        img = cv2.resize(img, (int(w * esc), int(h * esc)))
        lab = ctk.CTkLabel(top, text="")
        lab.pack(padx=14, pady=4)
        lab._foto = _a_ctk(img)
        lab.configure(image=lab._foto)

        def aprobar(nombre):
            s.aprobar(nombre)
            top.destroy()
            self._refresh_sello()

        def rechazar():
            s.rechazar()
            top.destroy()
            self._refresh_sello()

        self._fila_aprobar(top, aprobar, rechazar)
        self._refresh_sello()

    # ── al cargar un job ──────────────────────────────────────────────────
    def _apply_cara_sello_to_ui(self) -> None:
        self._cara_visible()
        self._sello_var.set(bool(self._sello.enabled))
        self._sello_ancho.set(f"{self._sello.sello.ancho_cinta} mm")
        self._refresh_sello()
