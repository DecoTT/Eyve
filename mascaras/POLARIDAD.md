# Polaridad con máscara y sellos de la cinta

Rama `claude/polaridad-mascara-a2a01c`, sobre `mascaras-proto` (9e3c0df). 30-nov-2026.

## Por qué

Se mandó un carrete con un IC al revés. Polaridad decidía con un solo cue, y en esos IC el punto
de pin 1 es una mancha que cambia de forma, tamaño, brillo y lugar de pieza en pieza.

## Qué hay

| Archivo | Qué es |
|---|---|
| `eyve/modules/mascara_cara.py` | La máscara de la cara: anclas, cuadrante + vector, letra por letra, aprobar con huella, versiones por SKU (`CaraSKU`) |
| `eyve/modules/polarity_module.py` | Método nuevo `mascara` en Polaridad (Pro); las versiones viajan con el job (`<job>.cara.npz`) |
| `eyve/modules/sello_cinta.py` | Sello de la cinta (Pro): franjas amarradas a los agujeros de arrastre, duplicar, aprender/aprobar (`<job>.sello.npz`) |
| `eyve/ui/screens/prod_cara_sello.py` | Producción: aprender, revisar y aprobar la cara y el sello; dibujar la franja y duplicarla |
| `eyve/core/job.py`, `job_package.py` | Adjuntos de módulos en el job y en el paquete de job |
| `eyve/demo/cinta_ic.py` | IC sintéticos en cinta de 12 mm (número de parte inventado `XQ7041A`) |
| `mascaras/medir_polaridad.py` | La medición; resultados en `mascaras/resultados/polaridad.json` |
| `tests/test_mascara_cara.py`, `test_sello_cinta.py`, `test_prod_cara_sello_ui.py` | Pruebas |

## Cómo decide la cara

- **Anclas de impresión**: el logo y el número de parte. Se proponen solas al aprender (la línea de
  texto más grande es el número de parte; las demás, como el date code, quedan propuestas pero
  apagadas). La persona puede prender o apagar cualquiera en la ventana de revisar.
- **Ancla de punto**: la zona donde cae la mancha de pin 1 en las piezas buenas. Si no se ve, el
  resultado no cambia; solo se anota.
- **Lo demás es neutral**: el date code y el lote no se marcan ni se juzgan. Quedan libres para
  leerlos después.
- **Cuadrante**: la cara se pone en 0/90/180/270 y gana la orientación donde calzan las anclas.
- **Vector**: cada ancla se busca libre en todo el recorte en sus cuatro giros, sin suponer la
  orientación. De dónde cayeron unas respecto de otras sale un ángulo continuo.
- Si cuadrante y vector coinciden, el veredicto es OK, "al revés (180 grados)" o "girada 90 grados".
  Si no calza ninguna orientación, es "no calza con esta pieza". Si no coinciden, es "revisar".
  Solo OK es OK.
- **Holgura en px** a la vista (deslizador en la ventana de revisar): la orilla de lo impreso se
  puede mover eso. Además se compara **letra por letra** (la peor ventana del alto del texto): es
  lo que separa `XQ7041A` de `XQ7014B`, que el parecido global no separa.
- **Versiones**: la serigrafía cambia con los años y el fabricante. Cada versión se aprende y se
  aprueba aparte. En producción se compara contra todas las aprobadas, empezando por la que calzó
  la última vez, así que con un carrete de una sola versión es una comparación por pieza. No hay
  que elegir lote al arrancar.
- **Al aprender**: la referencia es la pieza que más se parece a las demás, y las que no calzan
  (una al revés colada entre las buenas) se descartan y se dice cuántas.

## Cómo decide el sello

- Las franjas se amarran a la fila de agujeros de arrastre, no a la pieza (la pieza baila en el
  pocket). Los agujeros dan la línea, el giro y la escala: el paso es 4 mm en toda cinta EIA-481.
- La primera franja se dibuja con un rectángulo sobre el video. La segunda sale de **Duplicar**:
  se refleja en el eje del pocket, que sale del ancho de cinta (3.5 / 5.5 / 7.5 / 11.5 mm del
  agujero en 8 / 12 / 16 / 24 mm).
- No hay umbral a mano. Se aprende de 12 cuadros buenos: un mapa de cómo se ve el sello con esa
  luz (la cámara no se mueve) y cuánto varía. Lo que sube o baja todo el cuadro se quita con una
  ganancia por cuadro.
- Un tramo es malo cuando la mayoría del ancho de la franja se sale de lo aprendido y eso sigue
  por lo menos 0.6 mm. Se nombra "hueco / sin sellar" (más oscuro) o "blanco en el sello" (brillo:
  la cinta se levantó).
- Si en un cuadro no se ven los agujeros, el sello no se juzga y se dice.

## Medición (IC sintéticos, NO cinta real)

`python mascaras/medir_polaridad.py 3 100`: 3 corridas. Cada una aprende con 14 piezas buenas de
una línea y juzga piezas de otra línea (otro date code, otro punto, otra luz), con error de la caja
del detector de 1.5 px.

**Polaridad con máscara** (3 corridas sumadas):

| Caso | Piezas | Debe decir | Lo dijo | Malas que salieron OK |
|---|---:|---|---:|---:|
| Buena, 0 grados | 900 | OK | 900 (100 %) | (falsas alarmas: 0) |
| Al revés, 180 | 300 | al revés | 300 | 0 |
| Girada 90 / 270 | 300 | girada 90 | 300 | 0 |
| Otro número de parte, mismo logo (`XQ7014B`) | 300 | no calza | 300 | 0 |
| Otra marca | 300 | no calza | 300 | 0 |
| Cara de abajo | 300 | no calza | 300 | 0 |
| Pocket vacío (recorte del pocket) | 300 | no calza | 300 | 0 |
| Otra serigrafía, misma pieza | 300 | no calza | 291 (4 OK, 5 revisar) | no aplica: es pieza buena |

- En todas las piezas el date code y la forma, tamaño, brillo y lugar del punto cambian.
- Con la versión de la otra serigrafía aprobada, pasan las dos (30/30 y 30/30) y la pieza al
  revés sigue saliendo al revés (30/30).
- Aprendiendo con una pieza al revés colada entre las 14 buenas: se descarta (1-2 descartadas por
  corrida, alguna buena incluida) y la máscara sale igual de bien (30/30 OK, 30/30 al revés).
- Tiempo: 15 ms por pieza en promedio, 44 ms en el p95. En producción corre una vez por pieza
  (track), no por cuadro.

**Línea base, el método de un solo cue (`dot`)** en las mismas piezas: de 900 buenas dijo OK a 164,
NO OK a 182 (20 % de falsas alarmas) y no decidió en 554. De 300 al revés, a 106 (35 %) las dio por
buenas. Es la falla del carrete, en números.

**Sello de la cinta** (3 corridas sumadas; la segunda franja configurada duplicando la primera):

| Caso | Cuadros | Resultado |
|---|---:|---|
| Cuadros buenos | 900 | 900 sin alarma |
| Hueco con brillo, franja de arriba | 300 | 300 marcados, en esa franja |
| Tramo tenue sin sellar (4-9 mm), franja de arriba | 300 | 300 |
| Hueco con brillo, franja de abajo | 300 | 300 |
| Tramo tenue sin sellar, franja de abajo | 300 | 300 |
| Pockets vacíos (sello bueno) | 300 | 300 sin alarma |

11 ms por cuadro. En 300 cuadros con brillos en el sello no hubo ninguno sin agujeros encontrados,
después de dos arreglos: el brillo torcía la línea, y las patas de los IC también son cuadritos en
fila a paso parejo.

### Lo que esto NO dice

- Es todo sintético. Las piezas, la luz y las fallas las generé yo, y el motor se afinó viéndolas.
  Las cifras dicen que el método hace lo que dice en una escena honesta, no qué tan bien le irá en
  una revisadora real. Falta cinta real (SBC, `cinta_smt_llena.mp4`, o un carrete de prueba).
- En lo sintético, el láser varía ~1 % de tamaño dentro de un lote. Con más variación (probé 3 %
  por pieza) las piezas buenas empezaban a salir "no calza". Si en la línea el marcado varía más,
  hay que medirlo.
- El "otro lote" es la misma pieza con otra letra y tamaño. Que salga OK no es un escape (es pieza
  buena); lo que importa es que nunca salga al revés ni girada.
- La línea base "dot" se corrió con la referencia puesta a mano en el cuadrante del punto. Es el
  método de un solo cue tal como está, no un rival afinado.
- Pocket vacío: aquí se juzgó el recorte del pocket como si el detector lo hubiera marcado. En
  producción, si YOLO no ve pieza en un pocket vacío, Polaridad no corre. Detectar el pocket vacío
  sin YOLO (por la posición de los agujeros) queda pendiente.
- Todavía no se probó en la app con cámara: las pruebas de pantalla manejan los controles con
  cuadros sintéticos.
