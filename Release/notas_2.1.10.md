## Eyve 2.1.10

**Sorteo de tablillas: golden finger con cinta Kapton**

Una pantalla nueva, **Sorteo**, para revisar tablillas en recepción pieza por pieza: OK, NG o REVISAR, con el defecto, su medida en mm, la zona (bonding / non-bonding) y la regla que la rechazó.

- **Inspección por zona con escala calibrada sola.** La escala se mide en cada foto con el paso de los pads; no hay que calibrar la distancia de la cámara. Defectos: rayón (con y sin cobre a la vista), cobre/níquel expuesto, nick, dent, nódulo, punto blanco, oxidación, material extraño, peel off y la cinta (faltante, corta, de más, sobre otro pad).
- **Criterios por receta (JSON).** Modelos de tablilla (pads, paso, zonas) y límites por zona. El repo trae una receta de ejemplo con valores inventados; los criterios de cada cliente van en su propia receta.
- **REVISAR:** si una medida cae tan cerca de su límite que el error de medir puede cambiar el veredicto, la pieza la decide una persona (botones *Revisada: OK / NG*). También se puede configurar que en la duda se rechace o se acepte.
- **Detector entrenado (opcional).** Un modelo YOLO encuentra los defectos chicos y de poco contraste y corrige el tipo; la medida y el veredicto siguen siendo de la inspección y la receta.
- **Cámara:** vista en vivo con un número de nitidez para enfocar, foto a la resolución más alta de la cámara y aviso si queda lejos para lo que hay que ver.
- **Lote:** número de parte, lote, date code y cantidad; posición de cada pieza en el empaque (bolsa, arreglo, posición); resumen con NG por defecto; fotos de las NG y REVISAR.
- **Ajuste con tablillas reales:** "Guardar todas las fotos" guarda la foto de cada pieza y deja que la persona marque su juicio en cada una; el lote compara máquina contra persona. Las fotos se importan al proyecto del detector ya pre-etiquetadas para corregir y reentrenar.
- **Entrenamiento:** un proyecto puede fijar aumentos de datos (por ejemplo, sin espejo cuando la luz viene de un lado).
- **Sorteo no se esconde** con "Esconder las demos": es una herramienta de producción.

**Instalación:** descarga `Eyve-2.1-setup.zip`, descomprímelo y corre `setup.bat`. Si ya tienes Eyve, el actualizador te ofrece esta versión y no toca tus proyectos.
