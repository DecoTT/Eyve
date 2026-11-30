# Polaridad con máscara (y sellos de la cinta)

Rama `claude/polaridad-mascara-a2a01c`, sobre `mascaras-proto` (9e3c0df). 30-nov-2026.

## Por qué

Se mandó un carrete con un IC al revés. Polaridad decidía con un solo cue. En esos IC, el punto de
marcado es una mancha blanca grande que cambia de forma y de lugar en cada pieza, y tapa parte del
número de parte.

## Qué hay

| Archivo | Qué es |
|---|---|
| `eyve/modules/mascara_cara.py` | La máscara de la cara: zona que varía, anclas, cuadrante + vector, letra por letra, aprobar con huella, versiones por SKU (`CaraSKU`) |
| `eyve/modules/polarity_module.py` | Método nuevo `mascara` en Polaridad (Pro): votación por pieza en Producción; las versiones viajan con el job (`<job>.cara.npz`) |
| `eyve/ui/screens/prod_cara_sello.py` | Producción: aprender, revisar y aprobar la cara (y el sello) |
| `eyve/modules/sello_cinta.py` | Sello de la cinta (Pro): franjas amarradas a los agujeros de arrastre, duplicar, aprender/aprobar (`<job>.sello.npz`) |
| `eyve/core/job.py`, `job_package.py` | Adjuntos de módulos en el job y en el paquete de job |
| `eyve/demo/cinta_ic.py` | IC sintéticos en cinta de 12 mm (número de parte inventado `XQ7041A`) |
| `mascaras/medir_polaridad.py` | Medición sintética → `mascaras/resultados/polaridad.json` |
| `mascaras/medir_polaridad_real.py` | Medición con video real de cinta y el YOLO de la cinta → `mascaras/resultados/polaridad_real.json` (solo cifras) |
| `tests/test_mascara_cara.py`, `test_sello_cinta.py`, `test_prod_cara_sello_ui.py` | Pruebas |

## Cómo decide la cara

- **Lo que varía no cuenta para nada.** Al aprender se mide qué tanto se sale cada pieza de la cara
  promedio, con ±2 px de tolerancia: el temblor de una letra queda adentro, y un date code distinto
  o la mancha de marcado quedan afuera. Esa zona no se usa para alinear, no puede ser ancla y no
  se juzga. Lo lleno que la toca (el centro de la mancha, que sale en todas las piezas) también
  entra en la zona. Además, en cada pieza que se juzga, la mancha de *esa* pieza (algo lleno y
  brillante que la cara aprendida no tiene) tampoco se juzga, caiga donde caiga.
- **Anclas** (se proponen solas, la persona puede prender o apagar en la ventana de revisar):
  - **punto de pin 1**: una marca chica y redonda, igual en todas las piezas, cerca de una esquina;
  - **logo**: lo compacto más grande que se repite;
  - **número de parte**: la PRIMERA línea de texto. Debajo van el lote y el date code, que cambian
    de lote en lote aunque al aprender no hayan cambiado, y a veces son la línea más ancha;
  - lo demás queda apagado; lo que cambia de forma de pieza en pieza, apagado y nombrado "variable".
- **Cuadrante**: la cara se pone en 0/90/180/270 y gana la orientación donde calzan las anclas.
- **Vector**: cada ancla se busca libre en todo el recorte, sin suponer la orientación. De dónde
  cayeron unas respecto de otras sale un ángulo. Solo votan las anclas que se encontraron con buen
  parecido.
- Cuadrante y vector tienen que dar el mismo cuadrante (±40°). Si coinciden: OK, "al revés
  (180 grados)" o "girada 90 grados". Si ninguna orientación calza: "no calza con esta pieza". Si
  no coinciden: "revisar". Solo OK es OK.
- **Letra por letra** y **holgura en px** (deslizador en la ventana de revisar): separan
  `XQ7041A` de `XQ7014B`, que el parecido global no separa.
- **Versiones**: cada serigrafía (lote, fabricante, años) se aprende y se aprueba aparte. En
  producción se compara contra todas las aprobadas, empezando por la que calzó la última vez. No
  hay que elegir lote al arrancar.
- **En Producción, varios cuadros por pieza**: con la cinta corriendo, muchos cuadros salen
  barridos o con el brillo de la lámpara. Un cuadro movido no decide: deciden 2 cuadros claros que
  coincidan (OK, al revés, girada). Si la pieza sale de cuadro sin un solo cuadro claro, el
  resultado es "no calza", no OK.

## Cinta real (video de SBC, 30-nov)

`python mascaras/medir_polaridad_real.py <video> <yolo_de_la_cinta> [video_pockets_vacios]`

Video de la cinta llena, 1920×1080, IC de ~120 px, la cinta corriendo bajo una lámpara. YOLO del
proyecto de la cinta cada 15 cuadros; cada pieza se sigue por el corrimiento de la cinta (paso
335 px). Aprende con 14 piezas distintas del primer 30 % del video y juzga 119 piezas del resto.

| | Por cuadro (2,466) | Por pieza (119), votando como Producción |
|---|---|---|
| Buenas, como vienen | 936 OK, 1,285 no calza, 245 revisar | **117 OK**, 2 no calza |
| Al revés (recorte girado 180) | 936 al revés, ninguna OK | **117 al revés**, 2 no calza |
| Girada 90 / 270 | 936 girada, ninguna OK | **117 girada**, 2 no calza |
| Pockets vacíos (otro video, 455 cuadros) | ninguno OK | |

- Mediana: 7 cuadros para decidir una pieza.
- Las 2 piezas que no se decidieron son las últimas del video: van entrando, sobreexpuestas, y el
  video se acaba antes de que pasen bajo la luz.
- Lo que el video real enseñó y se corrigió: la propuesta automática tomaba la mancha de marcado
  como "logo"; la mancha jalaba la alineación y la cara promedio salía borrosa; el número de parte
  quedaba tapado; el logo borroso parecía simétrico; y un cuadro movido no debe decidir. Las
  cifras de antes de corregir: 46 % de cuadros buenos OK, con la mancha como ancla.

## Sintéticos

`python mascaras/medir_polaridad.py 3 100`: 3 corridas, cada una aprende con 14 piezas de una línea
y juzga piezas de otra (otro date code, otro punto, otra luz), con error de caja de 1.5 px.

| Caso | Piezas | Debe decir | Lo dijo | Malas que salieron OK |
|---|---:|---|---:|---:|
| Buena, 0 grados | 900 | OK | 898 (2 no calza) | (falsas alarmas: 2) |
| Al revés, 180 | 300 | al revés | 300 | 0 |
| Girada 90 / 270 | 300 | girada 90 | 300 | 0 |
| Otro número de parte, mismo logo (`XQ7014B`) | 300 | no calza | 300 | 0 |
| Otra marca | 300 | no calza | 300 | 0 |
| Cara de abajo | 300 | no calza | 300 | 0 |
| Pocket vacío | 300 | no calza | 300 | 0 |
| Otra serigrafía, misma pieza | 300 | no calza | 98 (202 OK) | no aplica: es pieza buena |

- Con la versión de la otra serigrafía aprobada, pasan las dos (30/30 y 30/30) y la al revés sigue
  al revés (30/30).
- Con una pieza al revés colada entre las 14 de aprender: se descarta en las 3 corridas, y la
  máscara sale bien (30/30 OK, 30/30 al revés).
- Línea base, el método de un solo cue (`dot`), en las mismas piezas: de 900 buenas dijo OK a 164
  y NO OK a 182 (20 % de falsas); de 300 al revés, a 106 (35 %) las dio por buenas.
- Tiempo: 14 ms por cuadro en promedio, 51 ms en el p95.

## Sello de la cinta

Se hizo y se midió en sintéticos (900 cuadros buenos sin alarma; 1,200 huecos y tramos sin sellar,
todos marcados en su franja; la segunda franja configurada duplicando la primera). En el video
real no se ven los agujeros de arrastre ni el sello (la cinta va entre dos guías), así que **no se
probó en real**. El usuario dice que casi no se usará: el problema es la polaridad.

## Lo que esto NO dice

- En el video real no hay piezas al revés: se giró el recorte. La impresión es real; la luz y la
  sombra de una pieza de verdad al revés, no.
- En el real no hay otro número de parte: que el número de parte separe dos piezas parecidas solo
  está medido en sintéticos. En este IC, la mancha tapa buena parte del número de parte.
- Es un solo carrete y un solo número de parte real, con la cinta corriendo. En una revisadora
  que detiene cada pocket los cuadros saldrían más claros; no está medido.
- Pocket vacío: aquí se juzgó el recorte del pocket. En producción, si YOLO no ve pieza, Polaridad
  no corre: el pocket vacío lo tiene que ver el detector (el YOLO de la cinta tiene la clase
  "Pocket").
- La app con cámara no se probó: las pruebas de pantalla manejan los controles con cuadros.
