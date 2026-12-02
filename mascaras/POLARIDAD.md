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

## Producción de punta a punta (1-dic)

En la app 2.1.8 falló con el mismo video: piezas buenas salían "al revés" y "no calza (40
cuadros, ninguno claro)". La medición del 30-nov recortaba directo de YOLO; la app no.

Lo que estaba mal y cómo quedó:

| En la app 2.1.8 | Ahora |
|---|---|
| YOLO corre aparte; la app recortaba el cuadro ACTUAL con cajas de un cuadro anterior, y además con la caja suavizada del tracker (va atrasada) | El resultado de YOLO trae su cuadro (`InferenceResult.frame`); Producción dibuja y recorta sobre ese cuadro, con la caja de YOLO de ese cuadro (`TrackedInstance.det_roi`), entera dentro de la imagen |
| Aprendía con el primer recorte de cada pieza, moviéndose | Aprende solo con piezas quietas (el centro se movió < 2 % del lado entre dos detecciones, 3 veces) y nítidas (≥ 40 % de la pieza quieta más nítida vista: la cámara no enfoca igual todo el cuadro). De cada una, el recorte más nítido (`PolarityModule.juntar_cara`) |
| La pared brillante del pocket salió de "logo" | Ninguna ancla en la orilla del recorte (fuera de la caja de YOLO); logo y punto de pin 1 tienen que ser compactos; el punto de pin 1 es una marca sola, no una de una fila (patas) |
| La mancha (lo más brillante) fijaba la escala de "tinta": el texto y el punto de pin 1 no llegaban | La escala sale de lo que no varía |
| La mancha partía el número de parte y un pedazo del date code quedaba de "logo" | Los pedazos de una misma línea que la mancha separa se juntan; una línea y algo compacto que apenas se rozan no se juntan (el logo se tragaba el número de parte) |
| Con la luz de la lámpara toda la cara "variaba" y la mancha no destacaba; o la mancha tapaba el número de parte en unas piezas y toda la línea salía "variable" | Lo que varía se mide con cada pieza llevada al brillo y contraste de la cara promedio, y sin la mancha de esa pieza |
| Anclas automáticas: punto de pin 1, logo, número de parte | Por decisión del usuario, deciden el **logo** y el **texto impreso** (número de parte). El punto de pin 1 y la zona del punto se proponen apagados (se pueden prender a mano) |
| El vector buscaba cada ancla en su mejor lugar: el número de parte calzaba a veces en el date code, que se le parece, y la pieza buena salía "revisar" | Cada ancla da sus 3 mejores lugares y se elige la combinación con las distancias entre anclas aprendidas |
| Letra por letra con la mediana: con la mancha encima, piezas buenas quedaban abajo | Umbral con el percentil 25; la mancha de la pieza se toma más ancha (su brillo suelto pisa letras) y la ventana de letra se salta si la mancha tapa 15 % |
| Se podía aprobar una máscara cuya propia muestra decía "revisar" | Al aprender se juzgan las mismas piezas derechas, giradas 180 y 90 (autoprueba). Si salen mal, o hay una sola ancla, o se descartó más de la cuarta parte: aviso en rojo, el botón principal es "Aprender de nuevo" y "Aprobar" queda apagado hasta marcar "Sé que salió mal y la apruebo de todos modos" |
| 40 cuadros por pieza, contando los turbios: una pieza que esperaba en la orilla (desenfocada) los gastaba antes de llegar al centro | Los turbios no gastan el tope: deciden 2 claros que coincidan; si la pieza se va sin uno claro, "no calza" (NO OK). Un pedazo de track (menos de 30 cuadros, ninguno claro) no se juzga: la pieza la decide su track entero |

`python mascaras/simular_produccion.py <video> <yolo> [cada] [desde_s]` corre la pieza por lo mismo
que la app (tracker, `det_roi`, `juntar_cara`, `votar`/`cerrar`), con YOLO en todos los cuadros.
Con `cinta_smt_llena.mp4`, aprendiendo desde el segundo 3 (como en la app): aprende en el 65 con
12 piezas quietas (2 descartadas), anclas **número de parte y logo**, autoprueba 12/12 derechas,
12/12 al revés y 12/12 giradas, sin alertas. Empezando a aprender en 0, 20, 35 o 50 s sale igual.

| Tracks juzgados después de aprobar (262 s) | OK | al revés / girada | no calza |
|---|---:|---:|---:|
| Buenas como vienen (167) | 135 | 0 | 32 |
| Las mismas giradas 180 | 0 | 135 al revés | 32 |
| Las mismas giradas 90 | 0 | 135 girada | 32 |

- Ninguna girada salió OK y ninguna buena salió "al revés".
- Los 32 "no calza" son 4 por vuelta del video, siempre las mismas: piezas que cruzan el centro
  sin detenerse (paran solo en las orillas, desenfocadas) o tracks que solo vivieron en la orilla.
  Una pieza que nunca se ve clara sale NO OK a propósito: si fuera una al revés, dejarla pasar
  sería un escape.
- Piezas buenas con barrido (3, 5, 7 px) o sombra (al 70 % y 50 % en una esquina): 14/14 OK en
  todo, salvo barrido de 3 px (12 OK, 2 no calza); giradas 180, al revés igual.

En la app (escenario prod_26 de `grabar_eyve.py`, toma `26/_prueba_polaridad_fix.mp4`): las dos
versiones salieron con número de parte y logo, autoprueba 12/12, sin alertas, y se aprobaron.
Con la v1 aprobada: 50 piezas OK, 0 "al revés", 15 "no calza", de las cuales 9 eran pedazos
de track de 2 a 31 cuadros (esos ya no se juzgan; el cambio es posterior a esa toma).

**Ojo con este video:** son los primeros ~82 s repetidos ~4 veces (55 % de los cuadros tiene un
gemelo exacto en otra parte del video), y en esos 82 s pasan unas pocas piezas físicas que se ven
en varias paradas. Las "piezas" de arriba y las del 30-nov son tracks, no piezas distintas, y
las de prueba incluyen las mismas con que aprendió. Además, la cámara solo enfoca bien el centro
(x 640–1600 de 1920): en la orilla izquierda una pieza quieta da nitidez ~10, en el centro ~400.
Para medir de verdad hace falta el carrete digitalizado (piezas distintas, buenas y malas).

## Capacitores electrolíticos en cinta (videos de entrenamiento de 2.0, 1-dic)

Videos de Eyve 2.0 (`D:\Desarrollo\Eyve_2_0\Videos Training`, 17-feb): capacitores SMD de bote
plateado con letras negras y la banda oscura del negativo. Se juntaron los 5 videos con la misma
cámara (2.5 min) y se corrieron con `simular_produccion.py` y el YOLO de 2.0
(`v7/models/best.pt`, clase "IC").

- Primero las anclas salían en los **reflejos del bote**: el motor tomaba como impresión lo más
  extremo de la cara, y en el capacitor lo más extremo es el brillo. Ahora el lado de la tinta
  (clara u oscura) se elige por cuál tiene más trazos delgados sueltos, o sea letras. En el IC
  sigue saliendo la impresión clara (mismas cifras); prueba nueva con las escenas invertidas.
- Aprende en el segundo 25 (12 piezas, 2 descartadas), anclas en el texto impreso, sin alertas.

| Tracks juzgados (128 s) | OK | al revés | girada 90 |
|---|---:|---:|---:|
| Como vienen (54) | 51 | 1 | 2 |
| Giradas 180 | 1 | 51 | 2 |
| Giradas 90 | 0 | 2 | 52 |

- Las 3 que no salieron OK están de verdad mal puestas en la cinta (están en el video): una con
  la banda del negativo abajo (dijo "al revés") y dos con la banda a un lado (dijo "girada 90").
  La "OK" de las giradas 180 es esa misma pieza al revés, que girada queda derecha.
- Ningún "no calza" en estos videos.
- Son pocas piezas y un solo número de parte; los dos videos con zoom y el de pockets vacíos no
  se usaron.

## Cinta real (video de SBC, 30-nov)

**Ver arriba: el video se repite; las cifras de esta sección están infladas.**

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
- La app se probó con el video (escenario prod_26), no con cámara.
