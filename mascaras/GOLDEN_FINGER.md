# Sorteo de golden finger con cinta Kapton

Inspección cosmética de la tira de pads dorados (golden finger) de una
tablilla, con la cinta Kapton puesta, que dice OK/NG por pieza según un
criterio por **zona** (bonding / non-bonding) y por **medida en mm**, y lleva
el registro del lote.

| Pieza | Archivo |
|---|---|
| Receta (modelos y reglas), evaluación de un hallazgo | `eyve/modules/gf_receta.py` |
| Inspección | `eyve/modules/golden_finger.py` |
| Escena sintética con defectos y verdad | `eyve/demo/golden_finger.py` |
| Registro del lote | `eyve/production/lote_sorteo.py` |
| Pantalla «Sorteo» | `eyve/ui/screens/sorteo_screen.py` |
| Medición contra la verdad | `mascaras/medir_golden_finger.py` |
| Pruebas | `tests/test_golden_finger.py`, `tests/test_sorteo_screen.py` |

## Receta

JSON con `modelos` (geometría en mm: pads, paso, ancho, largos, pads con
quiebre, alto de la zona bonding, pads de prueba que la cinta no debe tapar)
y `reglas` por defecto y zona (`"no"`, `"si"`, `{"max_mm"}`,
`{"max_pct_lado"}`, rayón por ancho y por exposición), más las de la cinta
(`kapton`).  Ver el docstring de `gf_receta.py`.

El repo trae solo `RECETA_EJEMPLO`, con valores inventados.  **Los criterios
de un cliente se cargan desde su archivo y no entran al repo.**  La pantalla
recuerda la última receta cargada (`sorteo_receta` en `~/.eyve/config.json`).

## Cómo decide

1. Pads por el canal rojo; se endereza con el borde inferior de los pads.
2. **Escala** por el paso de los pads (sobre toda la tira) contra el paso del
   modelo: no hace falta un patrón de calibración por pieza.  Los umbrales en
   pixeles se afinaron a 40 px/mm (25 µm/px) y se escalan con
   `k = px_por_mm / 40`: la misma receta sirve con una cámara más fina.
3. Orillas de cada pad por mediana sobre todo su tramo recto (un peel off o
   un nick no la mueven); zonas por pad desde su borde inferior.
4. Defectos:
   - **nick**: lo que le falta a la orilla, fila por fila, en px con decimales;
   - **peel off**: metal fuera del contorno o cobre (más rojo que el oro)
     pegado a la orilla;
   - **superficie**: cada pixel contra el fondo de su pad (perfil por fila
     común a todos los pads × perfil por columna del pad); lo que se aparta se
     agrupa por pad y se clasifica: claro (punto blanco), oscuro (material
     extraño / mancha), otro color (cobre o níquel expuesto), alargado
     (rayón, con o sin exposición), claro y oscuro juntos (dent o nódulo según
     de qué lado cae la sombra respecto a `luz_desde`), oscuro tenue (oxidación);
   - **cinta**: cubre la máscara si le quita el azul; se mide si falta entre
     pads, cuánto pasa del final de los pads (traslape), si tapa los pads de
     prueba y si sale del borde de la tablilla.
5. Cada hallazgo se juzga con su regla; la pieza es NG si uno no pasa.  El
   motivo dice la medida, el límite y la referencia de la receta.
6. **La duda junto al límite** (opcional; todo en 0 = apagado).  Un hallazgo
   es *dudoso* si su medida cae tan cerca del límite que el error de medir
   puede cambiar el veredicto:
   - `"margen_revisar_incert": k` → a ±k veces la incertidumbre de ese
     defecto (`gf_receta.INCERTIDUMBRE_DEF`, p90 del error medido contra la
     verdad, por tipo y zona, en las unidades de su regla; la receta puede
     traer la suya en `"incertidumbre"`).  Es lo recomendado: no depende del
     tamaño del límite.
   - `"margen_revisar_pct": m` → a ±m % del límite.
   - `"duda_va_a"`: `"revisar"` (la pieza va a REVISAR: la mira una persona a
     15× y la marca OK o NG en la pantalla; el lote cuenta las pendientes y
     guarda la decisión, `piezas.csv`: «NG (revisada)»), `"ng"` (en la duda
     se rechaza) u `"ok"` (en la duda se acepta).  Con `ng`/`ok` el motivo
     dice «junto al límite: se rechaza/acepta por la duda».
   La incertidumbre por defecto sale de la escena sintética a 25 µm/px; con
   una cámara real hay que volver a medirla con piezas de referencia.

## La IA (detector entrenado)

El clásico mide bien pero no ve lo chico y de poco contraste (nódulos y
cobre de 0.1 mm) y a veces se equivoca de tipo (rayón con cobre a la vista).
Un YOLO entrenado hace esas dos cosas y nada más (`eyve/modules/gf_ia.py`):

- **Encuentra** lo que el clásico no vio → hallazgo nuevo (`ia_sola`), con
  la medida aproximada por la caja.
- **Corrige el tipo** de un hallazgo del clásico, solo entre tipos que se
  miden igual (diámetro con diámetro; rayón con/sin exposición).

La medida que decide y el veredicto siguen siendo del inspector y la receta;
nick, peel off y la cinta no pasan por la IA.  La IA ve la imagen enderezada
a 40 px/mm en tramos de 640 px; aprendió con la luz desde arriba-izquierda y,
si la receta dice otra esquina, se le da la foto en espejo.

Receta: `"detector_ia": {"modelo": "GF_Sorteo/models/best.pt", "conf": 0.35,
"conf_tipo": 0.5}` (ruta relativa a la receta).  Sin la clave o sin
Ultralytics, el inspector trabaja solo.

**Dataset**: `python -m eyve.demo.gf_dataset --out <proyecto> --piezas 2400
--receta R.json --receta ejemplo` hace un proyecto Eyve normal (tramos +
etiquetas YOLO, clases `CLASES_IA`, `train_args: {fliplr: 0}` porque en espejo
un dent parece nódulo).  Semillas desde 2 000 000: no se cruzan con las de
medir.  Se entrena como cualquier proyecto (pantalla Entrenamiento o
`python -m eyve.demo.train --out <proyecto> --skip-dataset`).

**Fotos reales** (ajuste a una cámara y una luz):
1. En Sorteo, fuente **Cámara**, lote de ajuste con **Guardar todas las
   fotos**: cada pieza deja su foto sin dibujos en `<lote>/fotos/` y la
   persona la juzga (botones Revisada OK/NG en todas; el lote guarda
   `maquina_vs_persona`).
2. `python -m eyve.modules.gf_ajuste --proyecto <proyecto> --fotos
   <lote>/fotos --receta R.json --modelo "Modelo 1"`: endereza, lleva a
   40 px/mm, corta en tramos y pre-etiqueta con lo que vio la inspección
   (`raw/images/reales/`).
3. Etiquetado: corregir las cajas.  Entrenamiento: reentrenar desde el
   modelo actual.

**Cámara** en Sorteo: vista en vivo con la nitidez (para enfocar), foto a la
resolución más alta que dé (`sorteo_camara_res`, `sorteo_camara` en
config).  La escala no se calibra (se mide con el paso de los pads); si sale
más gruesa que 25 µm/px la pantalla avisa.

## Lo que no hace

- Pad opaco (dull pad) y rugosidad: se deciden con microscopio/SEM o
  rugosímetro.  La receta los lista como fuera de alcance y la pantalla lo dice.
- Material extraño y mancha bajo la cinta salen como un solo defecto: desde
  arriba no se sabe si está sobre o bajo la cinta (si la regla es la misma, no
  cambia el veredicto).
- Dent contra nódulo depende de la dirección de la luz.  Con luz difusa
  (`"luz_desde": null`) se juzga con la regla más estricta de las dos.
- "Sin desprenderse" (material extraño) no se puede ver en una foto.
- Donde falta la cinta, la superficie del oro descubierto no se juzga (tiene
  otro color que el resto y saldría como cobre o rayón): la pieza ya es NG
  por la cinta.

## Medir

```
python mascaras/medir_golden_finger.py --receta R.json --set dev --n 300
python mascaras/medir_golden_finger.py --receta R.json --set holdout --n 400 --json out.json
```

`dev` (semillas 0..) es con lo que se ajustó; `holdout` (semillas 900000..)
no se usó para ajustar y es el número que cuenta; `holdout2` (950000..) es
otro sin usar, para volver a medir después de corregir algo que salió en el
primero.  `--px-mm 100` hace la escena a 10 µm/px (mismas piezas, otra
cámara); `--ia best.pt` (o `--ia no`) mide con o sin la IA; `--margenes 0,10,u1,u2` compara márgenes de duda (N = % del límite,
uK = K veces la incertidumbre) y las tres políticas sobre las mismas piezas.
El JSON trae `errores_regla` por tipo y zona: de ahí sale la incertidumbre.  Se reportan aparte las
piezas con un defecto a ±15 % de su límite: ahí un pixel de error de medida
cambia el veredicto.

La escena sintética es honesta pero no es física del oro ni de la cinta: el
número que sale de aquí no sustituye a probar con tablillas reales.
