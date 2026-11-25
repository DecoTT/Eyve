"""
Mascara de impresion en vivo, con sus dos deslizadores.

    python mascaras/ver_impresion.py [motivo] [tejido] [paleta]

Arriba: la mascara limpia | con su holgura en verde | la tela contra ella (rojo =
tinta de mas, azul = falta tinta).  Abajo: la tela corriendo, de OTRO rollo.
Nada se reaprende al mover los deslizadores.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from eyve.demo.tela_real import FALLAS_REALES, TelaRealista
from eyve.modules.mascara_impresion import MascaraImpresion

ctk.set_appearance_mode("dark")
MOTIVO = sys.argv[1] if len(sys.argv) > 1 else "diamantes"
TEJIDO = sys.argv[2] if len(sys.argv) > 2 else "sarga"
PALETA = sys.argv[3] if len(sys.argv) > 3 else "azul"


class Ver(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Mascara de impresion")
        self.geometry("1340x1010")
        self.tela = TelaRealista(motif=MOTIVO, weave=TEJIDO, paleta=PALETA, rollo=0, seed=7)
        aprende = TelaRealista(motif=MOTIVO, weave=TEJIDO, paleta=PALETA, rollo=1, seed=5)
        buenos = []
        for _ in range(24):
            buenos.append(aprende.frame())
            aprende.advance(0.33)
        self.m = MascaraImpresion()
        self.m.aprender(buenos)
        self.m.aprobar("ver")
        self.arriba = ctk.CTkLabel(self, text="")
        self.arriba.pack(pady=(10, 2))
        ctk.CTkLabel(self, text="mascara limpia                                                    "
                     "con su holgura                                                    la tela contra ella").pack()
        fila = ctk.CTkFrame(self)
        fila.pack(fill="x", padx=12, pady=6)
        self.lh = ctk.CTkLabel(fila, width=420, anchor="w")
        self.lh.grid(row=0, column=0, padx=10)
        sh = ctk.CTkSlider(fila, from_=1, to=10, number_of_steps=36, width=360, command=self.holgura)
        sh.set(self.m.holgura)
        sh.grid(row=1, column=0, padx=10, pady=(0, 8))
        self.lt = ctk.CTkLabel(fila, width=420, anchor="w")
        self.lt.grid(row=0, column=1, padx=10)
        st = ctk.CTkSlider(fila, from_=0.06, to=0.6, number_of_steps=54, width=360, command=self.tinta)
        st.set(self.m.tinta_min)
        st.grid(row=1, column=1, padx=10, pady=(0, 8))
        self.estado = ctk.CTkLabel(fila, text="", font=ctk.CTkFont(size=26, weight="bold"), width=340)
        self.estado.grid(row=0, column=2, rowspan=2)
        bt = ctk.CTkFrame(self)
        bt.pack(fill="x", padx=12)
        for i, f in enumerate(FALLAS_REALES):
            ctk.CTkButton(bt, text=f.replace("_", " "), width=132,
                          command=lambda f=f: self.falla(f)).grid(row=0, column=i, padx=3, pady=6)
        ctk.CTkButton(self, text="Limpiar tela", width=160, command=self.tela.clear_defects).pack(pady=4)
        self.abajo = ctk.CTkLabel(self, text="")
        self.abajo.pack(pady=4)
        self.holgura(self.m.holgura)
        self.tinta(self.m.tinta_min)
        self.after(50, self.paso)

    def holgura(self, v):
        self.m.holgura = float(v)
        self.lh.configure(text=f"Que tanto se acerca o aleja: {float(v):.1f} px")

    def tinta(self, v):
        self.m.tinta_min = float(v)
        self.lt.configure(text=f"Cuanta tinta cuenta: {100 * float(v):.0f} %")

    def falla(self, f):
        p = self.tela
        fx, fy = p.screen_to_fabric(760, 270)
        p.falla(f, fx, fy)

    def paso(self):
        self.tela.advance(0.08)
        f = self.tela.frame()
        r = self.m.analizar(f)
        v = self.m.vista(f, lado=420)
        g = f.copy()
        for (x1, y1, x2, y2), t in zip(r, self.m.tipos):
            cv2.rectangle(g, (x1, y1), (x2, y2), (40, 40, 255) if "más" in t else (255, 140, 0), 2)
        for lab, im, w in ((self.arriba, v, 1260), (self.abajo, g, 640)):
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            h = int(im.shape[0] * w / im.shape[1])
            foto = ctk.CTkImage(Image.fromarray(im), size=(w, h))
            lab.configure(image=foto)
            lab.imagen = foto
        self.estado.configure(text="LIMPIO" if not r else f"{len(r)} fuera de la mascara",
                              text_color="#2fe08f" if not r else "#ff4f5e")
        self.after(20, self.paso)


if __name__ == "__main__":
    Ver().mainloop()
