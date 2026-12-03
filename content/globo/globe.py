"""Widget OpenGL del globo: cámara orbital, selección y dibujo del overlay."""

from __future__ import annotations

import math

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QPainter, QPen,
                           QRadialGradient)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import renderer as rn

FOV = 45.0
MIN_DIST = 1.35
MAX_DIST = 6.5


def _rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return rx @ ry


def _perspective(fov_deg: float, aspect: float, near: float = 0.05,
                 far: float = 100.0) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


class GlobeView(QOpenGLWidget):
    """Globo interactivo con los nodos de la bóveda."""

    nodeClicked = Signal(int)
    nodeActivated = Signal(int)
    hoverChanged = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(620, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self._pos = np.zeros((0, 3), dtype=np.float32)
        self._edges = np.zeros((0, 2), dtype=np.int32)
        self._colors = np.zeros((0, 3), dtype=np.float32)
        self._sizes = np.zeros((0,), dtype=np.float32)
        self._weights = np.zeros((0,), dtype=np.float32)
        self._titles: list[str] = []
        self._degrees: np.ndarray = np.zeros((0,), dtype=np.int32)
        self._legend: list[tuple[str, tuple[float, float, float]]] = []

        self._yaw = 18.0
        self._pitch = 14.0
        self._dist = 3.6
        self._target_yaw = self._yaw
        self._target_pitch = self._pitch
        self._target_dist = self._dist

        self._auto_rotate = True
        self._show_labels = True
        self._selected = -1
        self._hover = -1
        self._cursor = QPoint(-1, -1)
        self._press_pos: QPoint | None = None
        self._drag_node = -1
        self._dragging = False
        self._back_alpha = 0.12

        self._programs: dict[str, rn.Program] = {}
        self._meshes: dict[str, rn.Mesh] = {}
        self._gl_ready = False
        self._dirty = True

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ------------------------------------------------------------- escena --
    def set_scene(self, pos: np.ndarray, edges: np.ndarray, colors: np.ndarray,
                  sizes: np.ndarray, weights: np.ndarray, titles: list[str],
                  degrees: np.ndarray) -> None:
        self._pos = np.ascontiguousarray(pos, dtype=np.float32)
        self._edges = np.ascontiguousarray(edges, dtype=np.int32).reshape(-1, 2)
        self._colors = np.ascontiguousarray(colors, dtype=np.float32)
        self._sizes = np.ascontiguousarray(sizes, dtype=np.float32)
        self._weights = np.ascontiguousarray(weights, dtype=np.float32).reshape(-1)
        self._titles = list(titles)
        self._degrees = np.ascontiguousarray(degrees, dtype=np.int32)
        self._selected = -1
        self._hover = -1
        self._dirty = True
        if self._gl_ready:
            self._rebuild_buffers()
        self.update()

    def set_legend(self, legend: list[tuple[str, tuple[float, float, float]]]) -> None:
        self._legend = legend
        self.update()

    @property
    def auto_rotate(self) -> bool:
        return self._auto_rotate

    @auto_rotate.setter
    def auto_rotate(self, value: bool) -> None:
        self._auto_rotate = bool(value)

    @property
    def show_labels(self) -> bool:
        return self._show_labels

    @show_labels.setter
    def show_labels(self, value: bool) -> None:
        self._show_labels = bool(value)
        self.update()

    def set_back_alpha(self, value: float) -> None:
        self._back_alpha = float(value)
        self.update()

    # ------------------------------------------------------------- cámara --
    def _rotation_matrix(self) -> np.ndarray:
        return _rotation(self._yaw, self._pitch)

    def _matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rot = self._rotation_matrix()
        width = max(1, self.width())
        height = max(1, self.height())
        view = np.eye(4)
        view[:3, :3] = rot
        view[2, 3] = -self._dist
        proj = _perspective(FOV, width / height)
        return rot, view, proj

    def project(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coordenadas de pantalla, factor de visibilidad y profundidad."""
        if len(self._pos) == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty
        rot, view, proj = self._matrices()
        mvp = proj @ view
        hom = np.hstack([self._pos, np.ones((len(self._pos), 1), dtype=np.float32)])
        clip = hom @ mvp.T
        w = clip[:, 3]
        ndc = clip[:, :3] / np.where(np.abs(w) < 1e-9, 1e-9, w)[:, None]
        sx = (ndc[:, 0] * 0.5 + 0.5) * self.width()
        sy = (0.5 - ndc[:, 1] * 0.5) * self.height()

        camera = rot.T @ np.array([0.0, 0.0, self._dist])
        to_cam = camera - self._pos
        to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True) + 1e-9
        facing = np.sum(self._pos * to_cam, axis=1)
        return np.stack([sx, sy], axis=1), facing, w

    def _pick(self, x: float, y: float) -> int:
        if len(self._pos) == 0:
            return -1
        screen, facing, depth = self.project()
        if len(screen) == 0:
            return -1
        radius = np.clip(self._sizes * 900.0, 6.0, 26.0)
        d = np.hypot(screen[:, 0] - x, screen[:, 1] - y)
        inside = (d < radius) & (depth > 0) & (facing > -0.1)
        if not np.any(inside):
            return -1
        score = d + (1.0 - np.clip(facing, 0, 1)) * 40.0
        score = np.where(inside, score, np.inf)
        return int(np.argmin(score))

    def focus_node(self, index: int, animate: bool = True) -> None:
        if not (0 <= index < len(self._pos)):
            return
        p = self._pos[index]
        norm = np.linalg.norm(p) or 1.0
        p = p / norm
        yaw = math.degrees(math.atan2(-float(p[0]), float(p[2])))
        pitch = math.degrees(math.atan2(float(p[1]), math.hypot(p[0], p[2])))
        yaw = self._yaw + ((yaw - self._yaw + 180.0) % 360.0) - 180.0
        self._target_yaw, self._target_pitch = yaw, pitch
        self._target_dist = min(self._target_dist, 2.6)
        if not animate:
            self._yaw, self._pitch, self._dist = yaw, pitch, self._target_dist
        self.set_selected(index)

    def set_selected(self, index: int) -> None:
        if index != self._selected:
            self._selected = index
            self._rebuild_highlight()
            self.update()

    def reset_view(self) -> None:
        self._target_yaw = 18.0
        self._target_pitch = 14.0
        self._target_dist = 3.6
        self._selected = -1
        self._hover = -1
        self._rebuild_highlight()
        self.update()

    # ---------------------------------------------------------- OpenGL API --
    def initializeGL(self) -> None:
        try:
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
            GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
            self._programs = {
                "sphere": rn.Program(rn.VS_SPHERE, rn.FS_SPHERE),
                "line": rn.Program(rn.VS_LINE, rn.FS_LINE),
                "point": rn.Program(rn.VS_POINT, rn.FS_POINT),
            }
            verts, indices = rn.build_sphere(1.0, 56, 112)
            self._meshes["sphere"] = rn.Mesh(verts, (3,), GL.GL_TRIANGLES, indices=indices)
            self._meshes["grid"] = rn.Mesh(rn.build_grid(1.0, 15, 15), (3, 3, 1))
            self._gl_ready = True
            self._rebuild_buffers()
        except Exception as error:  # pragma: no cover - depende del driver
            print(f"[globo] No se pudo inicializar OpenGL: {error}")
            raise

    def _rebuild_buffers(self) -> None:
        if not self._gl_ready:
            return
        arcs = rn.build_arcs(self._pos, self._edges, self._colors, self._weights,
                             degrees=self._degrees)
        self._replace("arcs", rn.Mesh(arcs, (3, 3, 1)) if len(arcs) else None)
        points = rn.build_points(self._pos, self._colors, self._sizes)
        self._replace("nodes", rn.Mesh(points, (3, 3, 1), mode=GL.GL_POINTS))
        self._dirty = False
        self._rebuild_highlight()
        self._rebuild_rings()

    def _replace(self, key: str, mesh: rn.Mesh | None) -> None:
        old = self._meshes.pop(key, None)
        if old is not None:
            old.release()
        if mesh is not None:
            self._meshes[key] = mesh

    def _rebuild_highlight(self) -> None:
        if not self._gl_ready:
            return
        if 0 <= self._selected < len(self._pos):
            data = rn.build_arcs(self._pos, self._edges, self._colors, self._weights,
                                 highlighted=True, index=self._selected)
            self._replace("highlight",
                          rn.Mesh(data, (3, 3, 1), mode=GL.GL_LINES) if len(data) else None)
        else:
            self._replace("highlight", None)

    def _rebuild_rings(self) -> None:
        if not self._gl_ready:
            return
        indices = [i for i in (self._selected, self._hover) if 0 <= i < len(self._pos)]
        if not indices:
            self._replace("rings", None)
            return
        pos = self._pos[indices]
        colors = np.tile(np.array([0.55, 0.95, 1.0], dtype=np.float32), (len(indices), 1))
        sizes = self._sizes[indices] * 2.1
        data = rn.build_points(pos, colors, sizes)
        self._replace("rings", rn.Mesh(data, (3, 3, 1), mode=GL.GL_POINTS))

    def resizeGL(self, width: int, height: int) -> None:
        GL.glViewport(0, 0, max(1, width), max(1, height))

    def paintGL(self) -> None:  # noqa: N802
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
        GL.glClearColor(0.004, 0.010, 0.025, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)

        if not self._gl_ready or len(self._pos) == 0:
            return
        if self._dirty:
            self._rebuild_buffers()

        rot, view, proj = self._matrices()
        mvp = proj @ view
        px_per_unit = (self.height() * dpr * 0.5) / math.tan(math.radians(FOV) / 2.0)

        sphere = self._programs["sphere"]
        sphere.use()
        sphere.mat4("uMVP", mvp)
        sphere.mat3("uRot", rot)
        sphere.f("uDist", self._dist)
        # Halo atmosférico + cuerpo del globo.
        sphere.f("uScale", 1.07)
        sphere.v3("uBaseColor", (0.0, 0.0, 0.0))
        sphere.v3("uRimColor", (0.030, 0.150, 0.300))
        sphere.f("uIntensity", 0.55)
        self._meshes["sphere"].draw()

        sphere.f("uScale", 1.0)
        sphere.v3("uBaseColor", (0.038, 0.095, 0.165))
        sphere.v3("uRimColor", (0.045, 0.230, 0.480))
        sphere.f("uIntensity", 1.0)
        self._meshes["sphere"].draw()

        line = self._programs["line"]
        line.use()
        line.mat4("uMVP", mvp)
        line.mat3("uRot", rot)
        line.f("uDist", self._dist)
        line.f("uBackAlpha", 0.12)
        line.f("uAlpha", 1.0)
        self._meshes["grid"].draw()

        line.f("uBackAlpha", self._back_alpha)
        line.f("uAlpha", 1.0)
        if "arcs" in self._meshes:
            self._meshes["arcs"].draw()
        if "highlight" in self._meshes:
            line.f("uAlpha", 1.0)
            self._meshes["highlight"].draw()

        point = self._programs["point"]
        point.use()
        point.mat4("uMVP", mvp)
        point.mat3("uRot", rot)
        point.f("uDist", self._dist)
        point.f("uPXPerUnit", px_per_unit)
        point.f("uSizeScale", 1.6)
        point.f("uBackAlpha", self._back_alpha)
        if "nodes" in self._meshes:
            point.f("uMode", 0.0)
            self._meshes["nodes"].draw()
        if "rings" in self._meshes:
            point.f("uMode", 1.0)
            self._meshes["rings"].draw()

        GL.glDisable(GL.GL_BLEND)
        self._paint_overlay()

    # ------------------------------------------------------------- overlay --
    def _paint_overlay(self) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        rect = QRectF(0, 0, self.width(), self.height())
        gradient = QRadialGradient(rect.center(), max(rect.width(), rect.height()) * 0.75)
        gradient.setColorAt(0.0, QColor(0, 0, 0, 0))
        gradient.setColorAt(0.65, QColor(1, 4, 10, 40))
        gradient.setColorAt(1.0, QColor(1, 3, 8, 165))
        painter.fillRect(rect, gradient)

        screen, facing, depth = self.project()
        if len(screen):
            self._paint_labels(painter, screen, facing, depth)
        self._paint_legend(painter)
        self._paint_hint(painter)
        painter.end()

    def _paint_labels(self, painter: QPainter, screen: np.ndarray,
                      facing: np.ndarray, depth: np.ndarray) -> None:
        if not self._show_labels or len(self._titles) == 0:
            return
        painter.setFont(QFont("Segoe UI", 8))
        metrics = QFontMetrics(painter.font())
        candidates = np.argsort(-self._degrees)[:40]
        labels: list[int] = []
        for i in candidates:
            if len(labels) >= 12:
                break
            if facing[i] > 0.30 and depth[i] > 0:
                if all(np.hypot(*(screen[i] - screen[j])) > 70 for j in labels):
                    labels.append(int(i))

        for i in (self._selected, self._hover):
            if 0 <= i < len(screen) and facing[i] > -0.2 and i not in labels:
                labels.append(i)

        for i in labels:
            x, y = float(screen[i][0]), float(screen[i][1])
            if not (0 <= x <= self.width() and 0 <= y <= self.height()):
                continue
            selected = i in (self._selected, self._hover)
            alpha = 235 if selected else int(80 + 120 * max(0.0, float(facing[i])))
            color = QColor.fromRgbF(*(float(c) for c in self._colors[i]))
            title = self._titles[i]
            text = metrics.elidedText(title, Qt.ElideRight, 240)
            width = metrics.horizontalAdvance(text)
            x = min(x, self.width() - width - 26)
            box = QRectF(x + 9, y - 12, width + 8, 17)
            if not selected:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(2, 8, 18, 120))
                painter.drawRoundedRect(box, 4, 4)
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), alpha)))
            painter.drawText(box.adjusted(4, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, text)

    def _paint_legend(self, painter: QPainter) -> None:
        if not self._legend:
            return
        painter.setFont(QFont("Segoe UI", 8))
        metrics = QFontMetrics(painter.font())
        x = 18
        y = self.height() - 18 - 16 * len(self._legend)
        title_font = QFont("Segoe UI", 7, QFont.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(150, 190, 220, 170))
        painter.drawText(QPoint(x, y - 12), "CARPETAS")
        painter.setFont(QFont("Segoe UI", 8))
        for name, color in self._legend:
            rgb = [int(255 * min(1.0, c)) for c in color]
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(*rgb, 220))
            painter.drawEllipse(QRectF(x, y - 5, 7, 7))
            painter.setPen(QColor(205, 222, 238, 205))
            painter.drawText(QPoint(x + 13, y + 2), metrics.elidedText(name, Qt.ElideRight, 150))
            y += 16

    def _paint_hint(self, painter: QPainter) -> None:
        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor(140, 180, 210, 130))
        text = "Arrastra para girar · rueda para acercar · clic en un nodo · R reinicia"
        width = QFontMetrics(painter.font()).horizontalAdvance(text)
        painter.drawText(QPoint(self.width() - width - 18, self.height() - 16), text)

    # ----------------------------------------------------------- interacción --
    def _tick(self) -> None:
        if self._auto_rotate and not self._dragging:
            self._target_yaw += 0.16

        self._yaw += (self._target_yaw - self._yaw) * 0.14
        self._pitch += (self._target_pitch - self._pitch) * 0.14
        self._dist += (self._target_dist - self._dist) * 0.14

        if self._cursor.x() >= 0 and not self._dragging:
            index = self._pick(self._cursor.x(), self._cursor.y())
            if index != self._hover:
                self._hover = index
                self._rebuild_rings()
                self.hoverChanged.emit(index)
        self.update()

    def _update_hover(self, position: QPoint) -> None:
        index = self._pick(position.x(), position.y())
        if index != self._hover:
            self._hover = index
            self._rebuild_rings()
            self.hoverChanged.emit(index)
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._press_pos = event.position().toPoint()
            self._last_drag = event.position().toPoint()
            self._dragging = False
            self._drag_node = self._pick(event.position().x(), event.position().y())
            self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._cursor = event.position().toPoint()
        if self._press_pos is not None and event.buttons() & Qt.LeftButton:
            delta = event.position().toPoint() - self._press_pos
            if not self._dragging and delta.manhattanLength() > 4:
                self._dragging = True
                self.setCursor(Qt.ClosedHandCursor)
            if self._dragging:
                step = event.position().toPoint() - self._last_drag
                self._yaw += step.x() * 0.32
                self._pitch = float(np.clip(self._pitch + step.y() * 0.28, -85.0, 85.0))
                self._target_yaw, self._target_pitch = self._yaw, self._pitch
                self._last_drag = event.position().toPoint()
                self.update()
                return
            self._last_drag = event.position().toPoint()
        else:
            self._update_hover(event.position().toPoint())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.setCursor(Qt.ArrowCursor)
            if not self._dragging:
                index = self._pick(event.position().x(), event.position().y())
                self._selected = index
                self._rebuild_highlight()
                self._rebuild_rings()
                self.nodeClicked.emit(index)
            self._press_pos = None
            self._drag_node = -1
            self._dragging = False
            self._last_drag = event.position().toPoint()
            self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        index = self._pick(event.position().x(), event.position().y())
        if index >= 0:
            self.nodeActivated.emit(index)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._cursor = QPoint(-1, -1)
        if self._hover != -1:
            self._hover = -1
            self._rebuild_rings()
            self.hoverChanged.emit(-1)
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120.0
        self._target_dist = float(np.clip(self._target_dist * (0.88 ** steps),
                                          MIN_DIST, MAX_DIST))
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key_R:
            self.reset_view()
        elif key == Qt.Key_Space:
            self._auto_rotate = not self._auto_rotate
        elif key == Qt.Key_Escape:
            self._selected = -1
            self._rebuild_highlight()
            self._rebuild_rings()
            self.nodeClicked.emit(-1)
        elif key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            step = 6.0
            if key == Qt.Key_Left:
                self._target_yaw -= step
            elif key == Qt.Key_Right:
                self._target_yaw += step
            elif key == Qt.Key_Up:
                self._target_pitch = float(np.clip(self._target_pitch + step, -85, 85))
            else:
                self._target_pitch = float(np.clip(self._target_pitch - step, -85, 85))
        else:
            super().keyPressEvent(event)
