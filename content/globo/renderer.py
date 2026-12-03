"""Recursos OpenGL: programas, mallas de la esfera, retícula, arcos y nodos.

El estilo es "globo holográfico": cuerpo apenas insinuado, retícula luminosa,
nodos que brillan en la cara visible y se atenúan al girar al otro lado.
Todo se dibuja en modo aditivo y sin buffer de profundidad, de modo que las
notas del hemisferio oculto se siguen percibiendo tenues a través del globo.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
from OpenGL import GL

# ---------------------------------------------------------------- programas --

VS_SPHERE = """
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uMVP;
uniform mat3 uRot;
uniform float uDist;
uniform float uScale;
out float vFacing;
void main() {
    vec3 n = normalize(aPos);
    vec3 world = aPos * uScale;
    vec3 vp = uRot * world + vec3(0.0, 0.0, -uDist);
    vFacing = dot(normalize(uRot * n), normalize(-vp));
    gl_Position = uMVP * vec4(world, 1.0);
}
"""

FS_SPHERE = """
#version 330 core
in float vFacing;
uniform vec3 uBaseColor;
uniform vec3 uRimColor;
uniform float uIntensity;
out vec4 frag;
void main() {
    // Sólo la cara visible: así el globo no se vuelve un disco de luz.
    if (vFacing <= 0.0) discard;
    float f = clamp(vFacing, 0.0, 1.0);
    float rim = pow(1.0 - f, 4.0);
    vec3 col = uBaseColor * (0.16 + 0.22 * f) + uRimColor * rim;
    frag = vec4(col * uIntensity, 1.0);
}
"""

VS_LINE = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aGlow;
uniform mat4 uMVP;
uniform mat3 uRot;
uniform float uDist;
uniform float uBackAlpha;
uniform float uAlpha;
out vec3 vColor;
out float vFade;
void main() {
    vec3 n = normalize(uRot * aPos);
    vec3 vp = uRot * aPos + vec3(0.0, 0.0, -uDist);
    float facing = dot(n, normalize(-vp));
    vFade = mix(uBackAlpha, 1.0, smoothstep(-0.10, 0.35, facing));
    vColor = aColor * aGlow * uAlpha;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
"""

FS_LINE = """
#version 330 core
in vec3 vColor;
in float vFade;
out vec4 frag;
void main() {
    frag = vec4(vColor * vFade, 1.0);
}
"""

VS_POINT = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aSize;
uniform mat4 uMVP;
uniform mat3 uRot;
uniform float uDist;
uniform float uPXPerUnit;
uniform float uSizeScale;
uniform float uBackAlpha;
out vec3 vColor;
out float vFade;
void main() {
    vec3 n = normalize(uRot * aPos);
    vec3 vp = uRot * aPos + vec3(0.0, 0.0, -uDist);
    float facing = dot(n, normalize(-vp));
    vFade = mix(uBackAlpha, 1.0, smoothstep(-0.12, 0.32, facing));
    gl_Position = uMVP * vec4(aPos, 1.0);
    float px = aSize * uSizeScale * uPXPerUnit / max(0.001, gl_Position.w);
    gl_PointSize = clamp(px, 2.0, 180.0);
    vColor = aColor;
}
"""

FS_POINT = """
#version 330 core
in vec3 vColor;
in float vFade;
uniform float uMode;      // 0 = halo del nodo, 1 = anillo de resalte
out vec4 frag;
void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float d = length(uv);
    if (d > 1.0) discard;
    float intensity;
    if (uMode < 0.5) {
        float core = pow(max(0.0, 1.0 - d), 2.4);
        float halo = pow(max(0.0, 1.0 - d), 0.7) * 0.28;
        intensity = core * 0.92 + halo;
    } else {
        float ring = smoothstep(1.0, 0.88, d) * smoothstep(0.62, 0.80, d);
        intensity = ring * 0.95;
    }
    frag = vec4(vColor * intensity * vFade, 1.0);
}
"""


def _compile(source: str, kind: int) -> int:
    shader = GL.glCreateShader(kind)
    GL.glShaderSource(shader, source)
    GL.glCompileShader(shader)
    if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(shader).decode("utf-8", "replace")
        raise RuntimeError(f"Error al compilar el shader:\n{log}")
    return shader


class Program:
    """Programa GLSL con caché de localizaciones de uniformes."""

    def __init__(self, vertex_src: str, fragment_src: str) -> None:
        vs = _compile(vertex_src, GL.GL_VERTEX_SHADER)
        fs = _compile(fragment_src, GL.GL_FRAGMENT_SHADER)
        self.id = GL.glCreateProgram()
        GL.glAttachShader(self.id, vs)
        GL.glAttachShader(self.id, fs)
        GL.glLinkProgram(self.id)
        if not GL.glGetProgramiv(self.id, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(self.id).decode("utf-8", "replace")
            raise RuntimeError(f"Error al enlazar el programa:\n{log}")
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        self._locations: dict[str, int] = {}

    def use(self) -> None:
        GL.glUseProgram(self.id)

    def _loc(self, name: str) -> int:
        if name not in self._locations:
            self._locations[name] = GL.glGetUniformLocation(self.id, name.encode())
        return self._locations[name]

    def f(self, name: str, value: float) -> None:
        GL.glUniform1f(self._loc(name), float(value))

    def v3(self, name: str, value) -> None:
        GL.glUniform3f(self._loc(name), *(float(v) for v in value))

    def mat4(self, name: str, value: np.ndarray) -> None:
        GL.glUniformMatrix4fv(self._loc(name), 1, GL.GL_TRUE,
                              np.ascontiguousarray(value, dtype=np.float32))

    def mat3(self, name: str, value: np.ndarray) -> None:
        GL.glUniformMatrix3fv(self._loc(name), 1, GL.GL_TRUE,
                              np.ascontiguousarray(value, dtype=np.float32))

    def release(self) -> None:
        GL.glDeleteProgram(self.id)


class Mesh:
    """VAO + VBO (y opcionalmente EBO) con datos intercalados float32."""

    def __init__(self, data: np.ndarray, attrib_sizes: tuple[int, ...],
                 mode: int = GL.GL_LINES, indices: np.ndarray | None = None,
                 dynamic: bool = False) -> None:
        self.mode = mode
        self.attrib_sizes = attrib_sizes
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = int(GL.glGenBuffers(1)) if indices is not None else 0
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        data = np.ascontiguousarray(data, dtype=np.float32).reshape(len(data), -1)
        self.set_data(data, dynamic)
        stride = sum(attrib_sizes) * 4
        offset = 0
        for index, size in enumerate(attrib_sizes):
            GL.glEnableVertexAttribArray(index)
            GL.glVertexAttribPointer(index, size, GL.GL_FLOAT, GL.GL_FALSE,
                                     stride, ctypes.c_void_p(offset))
            offset += size * 4
        self.count = len(data)
        if self.ebo:
            idx = np.ascontiguousarray(indices, dtype=np.uint32)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)
            self.count = len(idx)
        GL.glBindVertexArray(0)

    def set_data(self, data: np.ndarray, dynamic: bool = False) -> None:
        data = np.ascontiguousarray(data, dtype=np.float32).reshape(len(data), -1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data,
                        GL.GL_DYNAMIC_DRAW if dynamic else GL.GL_STATIC_DRAW)
        self.count = len(data)

    def draw(self) -> None:
        if self.count == 0:
            return
        GL.glBindVertexArray(self.vao)
        if self.ebo:
            GL.glDrawElements(self.mode, self.count, GL.GL_UNSIGNED_INT, None)
        else:
            GL.glDrawArrays(self.mode, 0, self.count)
        GL.glBindVertexArray(0)

    def release(self) -> None:
        GL.glDeleteBuffers(1, [self.vbo])
        if self.ebo:
            GL.glDeleteBuffers(1, [self.ebo])
        GL.glDeleteVertexArrays(1, [self.vao])


# ---------------------------------------------------------------- geometría --

def build_sphere(radius: float = 1.0, lat: int = 48, lon: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Esfera con sólo posiciones; la normal se deduce como ``normalize(pos)``."""
    phi = np.linspace(-np.pi / 2, np.pi / 2, lat + 1)
    theta = np.linspace(0.0, 2.0 * np.pi, lon + 1)
    tp, tt = np.meshgrid(phi, theta, indexing="ij")
    x = np.cos(tp) * np.cos(tt)
    y = np.sin(tp)
    z = np.cos(tp) * np.sin(tt)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3) * radius

    grid = np.arange((lat + 1) * (lon + 1)).reshape(lat + 1, lon + 1)
    a = grid[:-1, :-1].ravel()
    b = grid[:-1, 1:].ravel()
    c = grid[1:, :-1].ravel()
    d = grid[1:, 1:].ravel()
    indices = np.concatenate([
        np.stack([a, c, b], axis=1),
        np.stack([b, c, d], axis=1),
    ]).ravel().astype(np.uint32)
    return verts.astype(np.float32), indices


def _line_rows(points: np.ndarray, color, glow: float) -> np.ndarray:
    """Convierte una polilínea en pares de vértices (GL_LINES)."""
    if len(points) < 2:
        return np.zeros((0, 7), dtype=np.float32)
    starts = points[:-1]
    ends = points[1:]
    rows = np.empty((len(starts) * 2, 7), dtype=np.float32)
    rows[0::2, 0:3] = starts
    rows[1::2, 0:3] = ends
    rows[:, 3:6] = np.asarray(color, dtype=np.float32)
    rows[:, 6] = glow
    return rows


def build_grid(radius: float = 1.0, lat_step: int = 15, lon_step: int = 15,
               segments: int = 160) -> np.ndarray:
    """Retícula de paralelos y meridianos."""
    chunks: list[np.ndarray] = []
    color_lat = (0.26, 0.60, 0.92)
    color_lon = (0.20, 0.45, 0.75)
    for lat_deg in range(-90 + lat_step, 90, lat_step):
        phi = np.radians(lat_deg)
        theta = np.linspace(0.0, 2.0 * np.pi, segments + 1)
        pts = np.stack([np.cos(phi) * np.cos(theta),
                        np.full_like(theta, np.sin(phi)),
                        np.cos(phi) * np.sin(theta)], axis=1) * radius
        glow = 0.55 if lat_deg == 0 else 0.20
        chunks.append(_line_rows(pts.astype(np.float32), color_lat, glow))
    for lon_deg in range(0, 180, lon_step):
        phi = np.linspace(-np.pi / 2, np.pi / 2, segments // 2 + 1)
        for direction in (1.0, -1.0):
            theta = np.radians(lon_deg * direction)
            pts = np.stack([np.cos(phi) * np.cos(theta),
                            np.sin(phi),
                            np.cos(phi) * np.sin(theta)], axis=1) * radius
            if len(pts) > 1:
                pts = np.concatenate([pts, pts[::-1]])
            glow = 0.34 if lon_deg == 0 else 0.15
            chunks.append(_line_rows(pts.astype(np.float32), color_lon, glow))
    return np.concatenate(chunks) if chunks else np.zeros((0, 7), dtype=np.float32)


def _slerp(a: np.ndarray, b: np.ndarray, angle: float, steps: int, bulge: float) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps + 1)[:, None]
    sin_angle = np.sin(angle)
    if abs(sin_angle) < 1e-6:
        pts = a + (b - a) * t
    else:
        pts = (np.sin((1.0 - t) * angle) / sin_angle) * a + (np.sin(t * angle) / sin_angle) * b
    radius = 1.0 + bulge * np.sin(np.pi * t) * min(1.0, angle / 2.0)
    return pts * radius


def build_arcs(pos: np.ndarray, edges: np.ndarray, colors: np.ndarray,
               weights: np.ndarray | None = None, bulge: float = 0.16,
               glow: float = 0.30, highlighted: bool = False,
               index: int | None = None,
               degrees: np.ndarray | None = None) -> np.ndarray:
    """Arcos de círculo máximo entre nodos enlazados.

    Si ``index`` se indica, sólo se construyen las aristas de ese nodo.
    """
    if len(edges) == 0:
        return np.zeros((0, 7), dtype=np.float32)
    if weights is None:
        weights = np.ones(len(edges), dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    scale = float(np.percentile(weights, 90)) or 1.0

    chunks: list[np.ndarray] = []
    for k, (i, j) in enumerate(edges):
        if index is not None and i != index and j != index:
            continue
        a, b = pos[i], pos[j]
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        angle = float(np.arccos(dot))
        if angle < 1e-3:
            continue
        steps = int(np.clip(angle * 24.0, 6, 48))
        pts = _slerp(a, b, angle, steps, bulge)
        color = (colors[i] + colors[j]) * 0.5
        if highlighted:
            line_glow = 1.10
        else:
            line_glow = glow * (0.65 + 0.75 * min(1.0, weights[k] / scale))
            if degrees is not None and len(degrees):
                # Los nodos con muchas conexiones reparten su luz entre todas:
                # sin esto los grandes índices forman un destello blanco.
                damping = math.sqrt(max(1.0, (float(degrees[i]) + float(degrees[j])) / 16.0))
                line_glow /= damping
        chunks.append(_line_rows(pts.astype(np.float32), color, line_glow))
    if not chunks:
        return np.zeros((0, 7), dtype=np.float32)
    return np.concatenate(chunks)


def build_points(pos: np.ndarray, colors: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Buffer de nodos: posición, color y radio en unidades de mundo."""
    rows = np.empty((len(pos), 7), dtype=np.float32)
    rows[:, 0:3] = pos
    rows[:, 3:6] = colors
    rows[:, 6] = sizes
    return rows
