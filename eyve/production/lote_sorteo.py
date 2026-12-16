"""
Registro de un lote de sorteo: qué llegó, qué se inspeccionó, OK y NG.

Lo que pide un sorteo en la recepción: número de parte, lote, date code,
cantidad, fecha de recepción y de sorteo.  Luego, pieza por pieza, OK o NG
con el defecto y la regla que la rechazó, y al cerrar: cuántas OK (se
entregan) y cuántas NG (se segregan), y las NG por defecto.

El empaque se lleva solo: una caja trae `bolsas` bolsas de `por_bolsa`
piezas en arreglos de `por_arreglo`; cada pieza registrada queda con su
bolsa, su arreglo y su posición en el arreglo, para encontrarla al segregar.

Se guarda conforme se inspecciona (una línea por pieza en un CSV), así que
si la PC se apaga a media bolsa no se pierde lo hecho.  Al cerrar se
escribe el resumen en JSON y en CSV.
"""
from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from eyve.modules import gf_receta as GR


def carpeta_sorteos() -> Path:
    return Path.home() / "Documents" / "Eyve" / "Sorteos"


@dataclass
class Pieza:
    n: int
    bolsa: int
    arreglo: int
    posicion: int
    ok: bool
    defectos: list = field(default_factory=list)   # tipos de los NG (o de lo dudoso)
    motivos: list = field(default_factory=list)    # la regla de cada uno
    tolerados: list = field(default_factory=list)  # lo visto que sí pasa
    hora: str = ""
    imagen: str = ""
    #: la máquina no decide: algo cae junto a su límite; la ve una persona
    revisar: bool = False
    #: lo que decidió la persona al revisarla ("OK" / "NG"; "" = pendiente)
    decision: str = ""

    @property
    def maquina(self) -> str:
        """Lo que dijo la máquina: OK / NG / REVISAR."""
        if self.revisar:
            return "REVISAR"
        return "OK" if self.ok else "NG"

    @property
    def resultado(self) -> str:
        """OK / NG / REVISAR (pendiente); si la vio una persona, vale lo que decidió."""
        return self.decision or self.maquina


@dataclass
class LoteSorteo:
    numero_parte: str
    lote: str
    date_code: str
    cantidad: int
    modelo: str = ""
    receta: str = ""
    fecha_recepcion: str = ""
    fecha_sorteo: str = ""
    por_bolsa: int = 60
    por_arreglo: int = 3
    piezas: list = field(default_factory=list)
    cerrado: bool = False
    carpeta: Optional[Path] = None

    def __post_init__(self):
        hoy = time.strftime("%Y-%m-%d")
        self.fecha_sorteo = self.fecha_sorteo or hoy
        self.fecha_recepcion = self.fecha_recepcion or hoy

    # ── posición en el empaque ───────────────────────────────────────────
    def posicion_de(self, n: int) -> tuple[int, int, int]:
        """(bolsa, arreglo, posición) de la pieza n (desde 1)."""
        k = n - 1
        bolsa = k // self.por_bolsa + 1
        en_bolsa = k % self.por_bolsa
        return bolsa, en_bolsa // self.por_arreglo + 1, en_bolsa % self.por_arreglo + 1

    @property
    def siguiente(self) -> tuple[int, int, int]:
        return self.posicion_de(len(self.piezas) + 1)

    # ── registrar ────────────────────────────────────────────────────────
    def registrar(self, ok: bool, hallazgos: list, imagen: str = "",
                  revisar: bool = False) -> Pieza:
        if self.cerrado:
            raise RuntimeError("el lote ya está cerrado")
        n = len(self.piezas) + 1
        b, a, p = self.posicion_de(n)
        if revisar:
            # lo que hay que mirar: lo dudoso; lo demás pasó
            clave = [h for h in hallazgos if h.get("dudoso")]
        else:
            clave = [h for h in hallazgos if not h.get("ok", True)]
        tol = [h for h in hallazgos if h not in clave]
        pz = Pieza(n=n, bolsa=b, arreglo=a, posicion=p, ok=ok and not revisar,
                   defectos=[h["tipo"] for h in clave],
                   motivos=[h.get("motivo", h["tipo"]) for h in clave],
                   tolerados=[h.get("motivo", h["tipo"]) for h in tol],
                   hora=time.strftime("%H:%M:%S"), imagen=imagen, revisar=revisar)
        self.piezas.append(pz)
        self._anexar(pz)
        return pz

    def resolver(self, n: int, ok: bool) -> Pieza:
        """Lo que decidió la persona que revisó la pieza n (una en REVISAR)."""
        pz = self.piezas[n - 1]
        if not pz.revisar:
            raise ValueError(f"la pieza {n} no estaba en revisión")
        pz.decision = "OK" if ok else "NG"
        self._anexar(pz, nota="revisada")
        return pz

    def corregir(self, n: int, ok: bool) -> Pieza:
        """
        Lo que dijo una persona de la pieza n, aunque la máquina sí la haya
        decidido (al ajustar con tablillas reales se juzga cada una a 15×).
        Vale sobre lo de la máquina; la máquina queda en `maquina`.
        """
        if self.piezas[n - 1].revisar:
            return self.resolver(n, ok)
        pz = self.piezas[n - 1]
        pz.decision = "OK" if ok else "NG"
        self._anexar(pz, nota="persona")
        return pz

    def comparacion(self) -> dict:
        """Máquina contra persona, en las piezas que juzgó una persona."""
        vistas = [p for p in self.piezas if p.decision]
        return {"juzgadas": len(vistas),
                "coinciden": sum(1 for p in vistas if p.maquina == p.decision),
                "maquina_ng_persona_ok": sum(1 for p in vistas
                                            if p.maquina == "NG" and p.decision == "OK"),
                "maquina_ok_persona_ng": sum(1 for p in vistas
                                            if p.maquina == "OK" and p.decision == "NG"),
                "revisar": sum(1 for p in vistas if p.maquina == "REVISAR")}

    @property
    def ok_count(self) -> int:
        return sum(1 for p in self.piezas if p.resultado == "OK")

    @property
    def ng_count(self) -> int:
        return sum(1 for p in self.piezas if p.resultado == "NG")

    @property
    def revisar_count(self) -> int:
        """Las que esperan a la persona."""
        return sum(1 for p in self.piezas if p.resultado == "REVISAR")

    @property
    def inspeccionadas(self) -> int:
        return len(self.piezas)

    def ng_por_defecto(self) -> Counter:
        """Piezas NG por defecto (una pieza con dos defectos cuenta en los dos)."""
        c = Counter()
        for p in self.piezas:
            if p.resultado != "NG":
                continue
            for t in set(p.defectos):
                c[t] += 1
        return c

    # ── archivos ─────────────────────────────────────────────────────────
    def nombre_base(self) -> str:
        limpio = lambda s: re.sub(r"[^A-Za-z0-9._-]+", "-", s or "x").strip("-")
        return f"{self.fecha_sorteo}_{limpio(self.numero_parte)}_{limpio(self.lote)}"

    def _dir(self) -> Path:
        d = self.carpeta or carpeta_sorteos()
        d = Path(d) / self.nombre_base()
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def csv_piezas(self) -> Path:
        return self._dir() / "piezas.csv"

    _CAMPOS = ["n", "bolsa", "arreglo", "posicion", "resultado", "defectos",
               "motivos", "tolerados", "hora", "imagen"]

    def _anexar(self, p: Pieza, nota: str = "") -> None:
        path = self.csv_piezas
        nuevo = not path.exists()
        with open(path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(self._CAMPOS)
            res = p.resultado + (f" ({nota})" if nota else "")
            w.writerow([p.n, p.bolsa, p.arreglo, p.posicion, res,
                        "; ".join(GR.DEFECTOS.get(t, t) for t in p.defectos),
                        " | ".join(p.motivos), " | ".join(p.tolerados), p.hora, p.imagen])

    def resumen(self) -> dict:
        return {
            "numero_parte": self.numero_parte, "lote": self.lote,
            "date_code": self.date_code, "cantidad_recibida": self.cantidad,
            "fecha_recepcion": self.fecha_recepcion, "fecha_sorteo": self.fecha_sorteo,
            "modelo": self.modelo, "receta": self.receta,
            "empaque": f"{self.por_bolsa} por bolsa, arreglos de {self.por_arreglo}",
            "inspeccionadas": self.inspeccionadas,
            "ok": self.ok_count, "ng": self.ng_count, "revisar": self.revisar_count,
            "pendientes": max(0, self.cantidad - self.inspeccionadas),
            "ng_por_defecto": {GR.DEFECTOS.get(k, k): v
                               for k, v in self.ng_por_defecto().most_common()},
            "cerrado": self.cerrado,
            **({"maquina_vs_persona": self.comparacion()}
               if any(p.decision for p in self.piezas) else {}),
        }

    def guardar(self) -> Path:
        d = self._dir()
        res = self.resumen()
        res["piezas"] = [dict(asdict(p), resultado=p.resultado, maquina=p.maquina)
                         for p in self.piezas]
        (d / "lote.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), "utf-8")
        with open(d / "resumen.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            for k, v in self.resumen().items():
                if k in ("ng_por_defecto", "maquina_vs_persona"):
                    for kk, vv in v.items():
                        w.writerow([f"NG {kk}" if k == "ng_por_defecto" else kk, vv])
                else:
                    w.writerow([k, v])
        return d

    def cerrar(self) -> Path:
        self.cerrado = True
        return self.guardar()
