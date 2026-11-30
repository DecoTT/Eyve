"""
Polarity inspection module — first Eyve Pro module, ported from 2.0.

Wraps eyve.inference.polarity.PolarityAnalyzer (the proven 2.0 engine:
stripe/half/vector/dot/notch with weighted voting and auto-learned
reference) behind the InspectionModule contract so the production loop
can run it per-detection without knowing anything about polarity.

Typical use: capacitores SMD en cinta — detect class "IC", the stripe
method finds the cathode band, the learned reference says which side is
correct, and any flipped part vetoes the frame to NOT_OK.

Método "mascara" (2.1.8): la cara del IC aprendida de piezas buenas, con
anclas (logo, número de parte, punto) y cuadrante + vector que tienen que
coincidir (ver eyve.modules.mascara_cara).  Las versiones aprobadas viajan
con el job como adjunto ("cara.npz"); sin una aprobada no juzga.
"""
from __future__ import annotations
from typing import List, Optional

import numpy as np

from eyve.inference.polarity import PolarityAnalyzer, PolarityResult
from eyve.modules.base import InspectionModule, ModuleVerdict
from collections import Counter

from eyve.modules.mascara_cara import (AL_REVES, GIRADA_90, NO_CALZA, OK, REVISAR,
                                       CaraSKU, MascaraCara, ResultadoCara,
                                       SIN_MASCARA)

#: veredictos de un cuadro CLARO (la pieza se reconoció en alguna orientación)
_CLAROS = (OK, AL_REVES, GIRADA_90)


class PolarityModule(InspectionModule):
    name = "Polaridad"
    key = "polarity"
    pro = True

    #: analyzer methods surfaced in the UI (subset of PolarityAnalyzer.METHODS,
    #: plus "mascara", which is this module's own)
    METHODS = ("stripe", "auto", "dot", "notch", "mascara")
    #: reference options: auto-learn from first confident samples, or fixed side
    REFERENCES = ("auto", "top", "bottom", "left", "right")
    _SIDE_TO_QUAD = {"top": 1, "right": 2, "bottom": 3, "left": 4}
    #: piezas buenas para aprender una versión de la cara
    CARA_PIEZAS = 14

    def __init__(self) -> None:
        super().__init__()
        self._analyzer = PolarityAnalyzer(method="stripe")
        self._method = "stripe"
        self._reference = "auto"
        self._last: Optional[PolarityResult] = None
        #: debug image of the most recent analysis (picture-in-picture preview)
        self.last_debug = None
        #: las versiones de la cara de este SKU (método "mascara")
        self.cara = CaraSKU()
        self.ultimo_cara: Optional[ResultadoCara] = None
        #: track -> veredictos por cuadro, mientras la pieza no se decide
        self._votos: dict = {}

    # ── configuration (called from UI) ────────────────────────────────────
    def set_method(self, method: str) -> None:
        if method == "mascara":
            self._method = method
            return
        if method in PolarityAnalyzer.METHODS:
            self._method = method
            self._analyzer.set_method(method)

    def set_reference(self, ref: str) -> None:
        """'auto' re-enters learning mode; a side name fixes the reference."""
        self._reference = ref
        if ref == "auto":
            self._analyzer.reset_reference()
        elif ref in self._SIDE_TO_QUAD:
            self._analyzer.set_reference(self._SIDE_TO_QUAD[ref])

    def set_arc_thickness(self, value: float) -> None:
        """Stripe arc thickness (fraction of cap radius sampled at the rim)."""
        self._analyzer.set_arc_thickness(value)

    @property
    def arc_thickness(self) -> float:
        return self._analyzer.arc_thickness

    # ── configuracion guardable (jobs) ────────────────────────────────────
    @property
    def method(self) -> str:
        return self._method

    @property
    def reference(self) -> str:
        return self._reference

    def config(self) -> dict:
        d = super().config()
        d.update(method=self.method, reference=self._reference,
                 arc_thickness=float(self.arc_thickness))
        return d

    def apply_config(self, cfg: dict) -> None:
        super().apply_config(cfg)
        if cfg.get("method") in self.METHODS:
            self.set_method(cfg["method"])
        if cfg.get("reference") in self.REFERENCES:
            self.set_reference(cfg["reference"])
        if cfg.get("arc_thickness") is not None:
            try:
                self.set_arc_thickness(float(cfg["arc_thickness"]))
            except (TypeError, ValueError):
                pass

    # ── adjuntos del job: las versiones de la cara ────────────────────────
    def adjuntos(self) -> dict:
        if not any(v._media is not None for v in self.cara.versiones):
            return {}
        return {"cara.npz": self.cara.a_bytes()}

    def cargar_adjuntos(self, adj: dict) -> None:
        datos = adj.get("cara.npz")
        self.cara = CaraSKU.de_bytes(datos) if datos else CaraSKU()

    # ── la cara: aprender y aprobar ───────────────────────────────────────
    def aprender_cara(self, recortes: List[np.ndarray]) -> MascaraCara:
        """Una versión nueva, por aprobar. Las aprobadas siguen trabajando."""
        m = self.cara.nueva()
        m.aprender(recortes)
        if m._media is None:
            self.cara.quitar(m.nombre)
        return m

    def reset(self) -> None:
        if self._reference == "auto":
            self._analyzer.reset_reference()
        self._last = None
        self.last_debug = None
        self._votos = {}

    # ── per-track analysis (used with InstanceTracker) ────────────────────
    def _por_mascara(self, roi) -> PolarityResult:
        r = self.cara.analizar(roi)
        self.ultimo_cara = r
        return self._resultado(r)

    # ── método "mascara" en producción: varios cuadros por pieza ──────────
    #: cuadros claros que tienen que coincidir para decidir una pieza
    VOTOS_ACUERDO = 2
    #: cuadros juzgados por pieza como máximo
    VOTOS_MAX = 40

    def votar(self, track_id: int, roi) -> Optional[PolarityResult]:
        """
        Un cuadro más de la pieza `track_id`; el resultado cuando ya hay.

        Con la cinta corriendo, muchos cuadros salen barridos o con el brillo
        de la lámpara encima (cinta real, 30-nov: 46 % de los cuadros no
        calzaban, pero piezas sin un solo cuadro claro hubo 2 de 117, las dos
        entrando al cuadro).  Un cuadro movido no decide: deciden los cuadros
        CLAROS (OK, al revés, girada) cuando `VOTOS_ACUERDO` coinciden.  Una
        pieza mala nunca dio un cuadro OK, ni en sintéticos ni en real.
        """
        if roi is None:
            return None
        try:
            r = self.cara.analizar(roi)
        except Exception:
            return None
        self.ultimo_cara = r
        if r.veredicto == SIN_MASCARA:
            return self._resultado(r)
        vs = self._votos.setdefault(track_id, [])
        vs.append(r)
        claros = [x for x in vs if x.veredicto in _CLAROS]
        if claros:
            top = Counter(x.veredicto for x in claros).most_common(1)[0]
            if top[1] >= self.VOTOS_ACUERDO:
                return self._final(track_id)
        if len(vs) >= self.VOTOS_MAX:
            return self._final(track_id)
        return None

    def cerrar(self, track_id: int) -> Optional[PolarityResult]:
        """La pieza se fue sin decidir: se decide con lo que hubo."""
        if track_id not in self._votos:
            return None
        return self._final(track_id)

    def _final(self, track_id: int) -> PolarityResult:
        vs = self._votos.pop(track_id, [])
        claros = [x for x in vs if x.veredicto in _CLAROS]
        if not claros:
            # ni un cuadro claro: mejor avisar que dejarla pasar
            r = next((x for x in reversed(vs) if x.veredicto == NO_CALZA), vs[-1])
            return self._resultado(r, f"{len(vs)} cuadros, ninguno claro")
        c = Counter(x.veredicto for x in claros).most_common()
        if len(c) > 1 and c[0][1] == c[1][1]:
            r = ResultadoCara(veredicto=REVISAR, version=claros[-1].version)
            return self._resultado(r, "los cuadros no coinciden")
        r = next(x for x in reversed(claros) if x.veredicto == c[0][0])
        return self._resultado(r)

    def _resultado(self, r: ResultadoCara, nota: str = "") -> PolarityResult:
        sin = r.veredicto == SIN_MASCARA
        txt = r.texto + (f"  {r.version}" if r.version and not sin else "")
        if nota:
            txt += f" ({nota})"
        return PolarityResult(method="mascara", angle_deg=r.angulo,
                              confidence=0.0 if sin else 1.0,
                              verdict_ok=None if sin else r.ok, verdict_text=txt)

    def analyze_roi(self, roi) -> Optional[PolarityResult]:
        """
        Analyze one ROI directly (per-track path: the production loop calls
        this ONCE per tracked instance instead of every frame).
        Stores the debug image for the picture-in-picture preview.
        """
        if roi is None:
            return None
        try:
            if self._method == "mascara":
                result = self._por_mascara(roi)
            else:
                result = self._analyzer.analyze(roi)
        except Exception:
            return None
        self._last = result
        if result.debug_img is not None:
            self.last_debug = result.debug_img
        return result

    @property
    def learning_status(self) -> str:
        """Short status for the UI: learning progress or locked reference."""
        if self._method == "mascara":
            n = len(self.cara.listas)
            pend = sum(1 for v in self.cara.versiones if not v.lista)
            if not n:
                return "sin máscara aprobada" + (f" ({pend} por aprobar)" if pend else "")
            return f"máscara: {n} versión(es) aprobada(s)"
        a = self._analyzer
        if a._reference is not None:
            side = {1: "top", 2: "right", 3: "bottom", 4: "left"}.get(a._reference, "?")
            return f"ref: {side}"
        return f"aprendiendo {len(a._ref_samples)}/6"

    # ── production-loop hook ──────────────────────────────────────────────
    def process(self, frame: np.ndarray, detections: list,
                annotated: np.ndarray) -> ModuleVerdict:
        if not self.enabled or not self.target_class:
            return ModuleVerdict()

        fh, fw = frame.shape[:2]
        analyzed = 0
        wrong = 0
        label = ""

        for det in detections:
            if det.class_name != self.target_class:
                continue
            x1 = max(0, int(det.x1)); y1 = max(0, int(det.y1))
            x2 = min(fw, int(det.x2)); y2 = min(fh, int(det.y2))
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue   # ROI too small to analyze
            result = self.analyze_roi(frame[y1:y2, x1:x2])
            if result is None:
                continue   # never let a module kill the production loop
            analyzed += 1
            if result.method == "mascara":
                label = result.verdict_text
            elif result.quadrant is not None:
                label = f"{result.side} Q{result.quadrant} {result.confidence:.0%}"
            if result.is_correct is False:
                wrong += 1
            PolarityAnalyzer.draw_on_frame(annotated, (x1, y1, x2, y2), result)

        if wrong:
            return ModuleVerdict(
                ok=False,
                label=f"⚠ polaridad ×{wrong}" + (f": {label}" if label else ""),
                triggered_by=f"polaridad {self.target_class}",
                analyzed=analyzed,
            )
        return ModuleVerdict(ok=True, label=label, analyzed=analyzed)
