## Eyve 2.1.8

Esta versión trae también lo de la 2.1.7, que no se publicó.

**Máscaras aprendidas (Eyve Pro, en prueba)**

Una máscara se aprende con piezas o tela buena, una persona la revisa y la aprueba con su nombre, y desde ahí se compara cada cuadro contra ella. Sin aprobar no juzga nada. Si alguien cambia lo aprendido, la aprobación se pierde.

- **Polaridad con máscara.** Nuevo método `mascara` en Polaridad. En vez de decidir con un solo punto, aprende la cara de la pieza (14 piezas buenas) y usa varias anclas: el punto del pin 1, el logo y el número de parte. Lo que cambia de pieza en pieza (la mancha de marcado, el lote, el date code) no cuenta. Cada pieza sale OK, "al revés (180 grados)", "girada 90 grados" o "no calza con esta pieza". Con la cinta corriendo, deciden dos cuadros claros que coincidan; una pieza sin un cuadro claro no sale OK. Cada serigrafía se aprende y se aprueba como una versión aparte, y las versiones viajan con el job.
- **Máscara de impresión en la Demo textil.** La tela realista (dos tintas, trama chueca, luz desigual, ruido de cámara) con su propio modelo YOLO. La máscara marca la tinta de más y la que falta, con una holgura en pixeles que se ajusta con un deslizador.
- **Sello de la cinta.** Módulo nuevo en Producción: se dibuja la franja del sello, se duplica para la segunda y se aprende con cuadros buenos. Marca huecos y tramos sin sellar. Probado solo con cinta sintética.

**Producción**

- **Patrón se ve en Producción.** Sus anomalías pasan por el tracker, como en la demo: recuadro magenta, ID y conteo. Antes el cuadro salía NO OK sin ningún recuadro.
- **Etiquetas sin "??".** Los textos con acento que se dibujan sobre la imagen ya no salen con signos de interrogación. Se dibujan sin acento; los nombres de tus clases no cambian.
- **El paquete de job lleva las máscaras aprobadas** de sus módulos.

**Entrenamiento**

- **"Crear Paquete" funciona en otra PC.** El `data.yaml` llevaba la ruta de la PC de origen y entrenar en otra máquina fallaba. Si ya tienes un paquete hecho con una versión anterior, vuelve a crearlo, o borra la línea `path:` de su `dataset/data.yaml`.

**Instalación:** descarga `Eyve-2.1-setup.zip`, descomprímelo y corre `setup.bat`. Si ya tienes Eyve, el actualizador te ofrece esta versión y no toca tus proyectos.
