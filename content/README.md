# Globo de Conocimiento

Visualizador de escritorio (Python + OpenGL) que convierte una bóveda de Obsidian en
un **globo 3D de nodos y enlaces**: cada nota es un punto de la esfera y cada
`[[wikilink]]` es un arco que los une. Las notas relacionadas se agrupan formando
constelaciones, y el globo gira libremente como un mapa holográfico.

![Vista del globo](captura.jpg)

## Qué hace

- Lee la carpeta de la bóveda directamente: **no requiere Obsidian abierto ni plugins**.
- Reconoce `[[wikilinks]]` (con alias, encabezados y rutas), enlaces relativos a
  otros `.md`, `aliases`, `tags` del frontmatter y `#etiquetas` dentro del texto.
- Calcula un **layout de fuerzas sobre la esfera**: repulsión entre todas las notas y
  atracción entre las que están enlazadas, así que las notas afines quedan juntas.
- Dibuja el globo con retícula de meridianos/paralelos, nodos luminosos, arcos de
  círculo máximo y las notas del hemisferio oculto atenuadas.
- Color por carpeta (leyenda en la esquina), tamaño del nodo según número de conexiones.
- Buscador por título, carpeta o etiqueta; panel con metadatos y conexiones
  entrantes (`←`) y salientes (`→`), navegables.
- Abre la nota seleccionada en Obsidian con doble clic o con el botón.
- Recuerda la última bóveda abierta en `.globo_config.json`.

## Instalación

Necesita Python 3.10 o superior (probado con 3.14) y una GPU con OpenGL 3.3.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Uso

```bash
python main.py                     # abre la bóveda recordada o esta carpeta
python main.py "C:/ruta/a/mi-boveda"
```

Al arrancar se abre la bóveda recordada; si no hay ninguna, la carpeta de la app.
Con el botón **Abrir bóveda…** puedes apuntar a cualquier otra bóveda.

### Controles

| Acción | Cómo |
| --- | --- |
| Girar el globo | Arrastrar con el botón izquierdo |
| Acercar / alejar | Rueda del ratón |
| Seleccionar una nota | Clic sobre su nodo (o en la lista izquierda) |
| Abrir en Obsidian | Doble clic sobre el nodo o botón **Abrir en Obsidian** |
| Reiniciar vista | Botón **Centrar vista** o tecla `R` |
| Auto-giro | Botón **Auto-giro** o `Espacio` |
| Etiquetas de los nodos | Botón **Etiquetas** |
| Rotar con teclado | Flechas |
| Deseleccionar | `Esc` |

## Cómo funciona

| Archivo | Responsabilidad |
| --- | --- |
| `globo/vault.py` | Lee los `.md`, extrae enlaces/metadatos y construye el grafo. |
| `globo/layout.py` | Distribuye los nodos sobre la esfera con un modelo de fuerzas. |
| `globo/renderer.py` | Shaders GLSL, esfera, retícula, arcos y sprites de nodos. |
| `globo/globe.py` | Widget OpenGL: cámara orbital, selección, hover y overlay 2D. |
| `globo/window.py` | Ventana, buscador, panel de nota y estilos. |
| `main.py` | Punto de entrada y configuración de la superficie OpenGL. |

Los nodos se dibujan en **modo aditivo** y sin buffer de profundidad: así el globo
funciona como una esfera translúcida donde las notas del lado oculto se intuyen
tenues en lugar de desaparecer. La transparencia de la cara oculta se ajusta con
`GlobeView.set_back_alpha()`.

## Notas y límites

- Las notas de 400 nodos o más usan repulsión por muestreo para mantener el
  arranque en pocos segundos; el resultado sigue siendo determinista.
- Los enlaces a notas inexistentes no crean nodo (se cuentan en la barra de estado).
- El motor gráfico es OpenGL 3.3 *core*; en equipos sin soporte la ventana mostrará
  un error en lugar del globo.
