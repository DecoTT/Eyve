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
from eyve.modules.mascara_cara import (CaraSKU, MascaraCara, ResultadoCara,
                                       SIN_MASCARA)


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

    # ── per-track analysis (used with InstanceTracker) ────────────────────
    def _por_mascara(self, roi) -> PolarityResult:
        r = self.cara.analizar(roi)
        self.ultimo_cara = r
        sin = r.veredicto == SIN_MASCARA
        txt = r.texto + (f"  {r.version}" if r.version and not sin else "")
        return PolarityResult(
            method="mascara",
            angle_deg=r.angulo,
            confidence=1.0 if not sin else 0.0,
            verdict_ok=None if sin else r.ok,
            verdict_text=txt,
        )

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
