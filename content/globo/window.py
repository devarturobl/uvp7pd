"""Ventana principal: globo, buscador de notas y panel de detalle."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPushButton,
                               QSizePolicy, QToolBar, QVBoxLayout, QWidget)

from .globe import GlobeView
from .layout import spherical_layout
from .vault import Graph, load_vault

PALETTE = [
    (0.32, 0.80, 1.00),
    (1.00, 0.68, 0.26),
    (1.00, 0.45, 0.62),
    (0.55, 0.95, 0.58),
    (0.72, 0.58, 1.00),
    (0.36, 1.00, 0.86),
    (1.00, 0.87, 0.38),
    (0.56, 0.72, 1.00),
    (1.00, 0.56, 0.40),
    (0.82, 1.00, 0.48),
]
ROOT_COLOR = (0.86, 0.94, 1.00)

STYLE = """
QMainWindow, QWidget#root { background: #050a12; }
QWidget#panel { background: #080f1b; border: 1px solid #122133; border-radius: 12px; }
QLabel { color: #b9cfe3; font-family: "Segoe UI"; font-size: 12px; }
QLabel#title { color: #e7f7ff; font-size: 20px; font-weight: 600; }
QLabel#subtle { color: #6a8299; font-size: 11px; }
QLabel#section { color: #5f7b93; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
QLabel#badge { color: #9fd8f2; background: #0d2233; border: 1px solid #18405a;
               border-radius: 8px; padding: 3px 8px; font-size: 11px; }
QLineEdit { background: #0b1524; border: 1px solid #1b2d44; border-radius: 9px;
            padding: 7px 10px; color: #dff3ff; font-size: 12px;
            selection-background-color: #1d5f86; }
QLineEdit:focus { border: 1px solid #35a3d3; }
QListWidget { background: transparent; border: none; color: #b9cfe3;
              font-size: 12px; outline: 0; }
QListWidget::item { padding: 5px 6px; border-radius: 6px; margin: 1px 0; }
QListWidget::item:hover { background: #0f2033; }
QListWidget::item:selected { background: #113347; color: #eaffff; }
QPushButton { background: #0e2135; border: 1px solid #1d3d58; border-radius: 8px;
              color: #c8e6f6; padding: 6px 12px; font-size: 12px; }
QPushButton:hover { background: #143c56; border-color: #2f7ba1; }
QPushButton:disabled { color: #43586a; border-color: #142434; background: #0a1420; }
QToolBar { background: #070d17; border-bottom: 1px solid #122133;
           spacing: 6px; padding: 6px 10px; }
QToolButton { color: #b9cfe3; background: transparent; border: 1px solid transparent;
              border-radius: 8px; padding: 6px 12px; font-size: 12px; }
QToolButton:hover { background: #0f2133; border-color: #1b3a52; }
QToolButton:checked { background: #123a52; border-color: #2f7ba1; color: #eaffff; }
QStatusBar { background: #070d17; color: #6a8299; border-top: 1px solid #122133;
             font-size: 11px; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #1b3348; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QSplitter::handle { background: transparent; }
"""


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def _dot_icon(color: tuple[float, float, float]) -> QIcon:
    pixmap = QPixmap(10, 10)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QColor.fromRgbF(*color))
    painter.setPen(Qt.NoPen)
    painter.drawEllipse(1, 1, 8, 8)
    painter.end()
    return QIcon(pixmap)


def _config_path() -> Path:
    return Path(__file__).resolve().parent.parent / ".globo_config.json"


class MainWindow(QMainWindow):
    def __init__(self, vault_path: str | Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Globo de Conocimiento — Obsidian")
        self.resize(1440, 880)
        self.setStyleSheet(STYLE)

        self._graph: Graph | None = None
        self._colors = np.zeros((0, 3), dtype=np.float32)
        self._folder_colors: dict[str, tuple[float, float, float]] = {}
        self._filtered: list[int] = []
        self._selected = -1

        self._build_ui()
        self._load(vault_path or self._remembered_vault())

    # ------------------------------------------------------------------ UI --
    def _build_ui(self) -> None:
        root = QWidget(objectName="root")
        layout = QHBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        layout.addWidget(self._build_left_panel())
        self.globe = GlobeView()
        self.globe.nodeClicked.connect(self._on_globe_click)
        self.globe.nodeActivated.connect(self._open_in_obsidian)
        layout.addWidget(self.globe, 1)
        layout.addWidget(self._build_right_panel())

        self.setCentralWidget(root)
        self._build_toolbar()

        self.status = self.statusBar()
        self.status.showMessage("Listo")

    def _build_toolbar(self) -> None:
        bar = QToolBar("Principal")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonTextOnly)
        bar.setIconSize(QSize(16, 16))
        self.addToolBar(bar)

        open_action = bar.addAction("Abrir bóveda…")
        open_action.triggered.connect(self._choose_vault)
        reload_action = bar.addAction("Reindexar")
        reload_action.triggered.connect(lambda: self._load(self._vault_path))

        bar.addSeparator()
        self.action_spin = bar.addAction("Auto-giro")
        self.action_spin.setCheckable(True)
        self.action_spin.setChecked(True)
        self.action_spin.toggled.connect(self._toggle_spin)

        self.action_labels = bar.addAction("Etiquetas")
        self.action_labels.setCheckable(True)
        self.action_labels.setChecked(True)
        self.action_labels.toggled.connect(self._toggle_labels)

        bar.addSeparator()
        reset_action = bar.addAction("Centrar vista")
        reset_action.triggered.connect(self._reset_view)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(spacer)
        self.vault_label = QLabel("")
        self.vault_label.setObjectName("subtle")
        self.vault_label.setContentsMargins(0, 0, 12, 0)
        bar.addWidget(self.vault_label)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget(objectName="panel")
        panel.setFixedWidth(300)
        box = QVBoxLayout(panel)
        box.setContentsMargins(14, 16, 14, 14)
        box.setSpacing(10)

        heading = QLabel("NODOS DE LA BÓVEDA")
        heading.setObjectName("section")
        box.addWidget(heading)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Buscar nota, carpeta o #etiqueta…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._fill_list)
        box.addWidget(self.search)

        self.list = QListWidget()
        self.list.setUniformItemSizes(True)
        self.list.setTextElideMode(Qt.ElideRight)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setWordWrap(False)
        self.list.currentRowChanged.connect(self._on_row_changed)
        box.addWidget(self.list, 1)

        self.stats_label = QLabel("")
        self.stats_label.setObjectName("subtle")
        self.stats_label.setWordWrap(True)
        box.addWidget(self.stats_label)
        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget(objectName="panel")
        panel.setFixedWidth(330)
        box = QVBoxLayout(panel)
        box.setContentsMargins(16, 16, 16, 16)
        box.setSpacing(8)

        self.info_title = QLabel("Selecciona una nota")
        self.info_title.setObjectName("title")
        self.info_title.setWordWrap(True)
        box.addWidget(self.info_title)

        self.info_meta = QLabel("Haz clic en un nodo del globo o usa el buscador.")
        self.info_meta.setObjectName("subtle")
        self.info_meta.setWordWrap(True)
        box.addWidget(self.info_meta)

        self.info_tags = QLabel("")
        self.info_tags.setObjectName("badge")
        self.info_tags.setWordWrap(True)
        self.info_tags.setVisible(False)
        box.addWidget(self.info_tags)

        divider = QFrame()
        divider.setFrameShape(QFrame.HLine)
        divider.setStyleSheet("color: #122133;")
        box.addWidget(divider)

        connections = QLabel("CONEXIONES")
        connections.setObjectName("section")
        box.addWidget(connections)

        self.links = QListWidget()
        self.links.setTextElideMode(Qt.ElideRight)
        self.links.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.links.setWordWrap(False)
        self.links.itemDoubleClicked.connect(self._on_link_activated)
        self.links.itemClicked.connect(self._on_link_activated)
        box.addWidget(self.links, 1)

        self.open_button = QPushButton("Abrir en Obsidian")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(lambda: self._open_in_obsidian(self._selected))
        box.addWidget(self.open_button)

        self.focus_button = QPushButton("Centrar este nodo")
        self.focus_button.setEnabled(False)
        self.focus_button.clicked.connect(self._focus_selected)
        box.addWidget(self.focus_button)
        return panel

    # --------------------------------------------------------------- datos --
    @property
    def _vault_path(self) -> Path:
        return self._graph.vault if self._graph else Path.cwd()

    def _remembered_vault(self) -> Path:
        try:
            data = json.loads(_config_path().read_text(encoding="utf-8"))
            candidate = Path(data.get("vault", ""))
            if candidate.is_dir():
                return candidate
        except (OSError, ValueError):
            pass
        return Path(__file__).resolve().parent.parent

    def _remember_vault(self, path: Path) -> None:
        try:
            _config_path().write_text(json.dumps({"vault": str(path)}), encoding="utf-8")
        except OSError:
            pass

    def _choose_vault(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Elige la carpeta de la bóveda",
                                                  str(self._vault_path))
        if folder:
            self._load(Path(folder))

    def _load(self, path: str | Path) -> None:
        path = Path(path).expanduser()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.status.showMessage(f"Leyendo {path} …")
        QApplication.processEvents()
        try:
            graph = load_vault(path)
        except Exception as error:  # noqa: BLE001 - se informa al usuario
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "No se pudo abrir la bóveda", str(error))
            return

        if not graph.notes:
            QApplication.restoreOverrideCursor()
            QMessageBox.information(self, "Bóveda vacía",
                                    "No se encontraron notas .md en esa carpeta.")
            return

        self.status.showMessage(f"Calculando constelaciones de {len(graph.notes)} notas …")
        QApplication.processEvents()
        positions = spherical_layout(len(graph.notes), graph.edges, graph.weights)

        self.status.showMessage("Generando el globo …")
        QApplication.processEvents()
        self._graph = graph
        self._remember_vault(graph.vault)
        self._folder_colors = self._make_folder_colors(graph)
        self._colors = np.array([self._folder_colors[n.folder] for n in graph.notes],
                                dtype=np.float32)
        degrees = np.array([n.degree for n in graph.notes], dtype=np.float32)
        sizes = 0.0082 + 0.0017 * np.sqrt(degrees)
        titles = [n.title for n in graph.notes]

        self.globe.set_scene(positions, graph.edges, self._colors, sizes,
                             graph.weights, titles, degrees.astype(np.int32))
        self.globe.set_legend([(name, color) for name, color in
                               sorted(self._folder_colors.items(),
                                      key=lambda kv: (kv[0] == "Raíz", kv[0]))])
        self.vault_label.setText(str(graph.vault))
        self._fill_list()
        self._clear_info()
        self._selected = -1

        self.status.showMessage(
            f"{len(graph.notes)} notas · {graph.link_count} enlaces · "
            f"{len(graph.edges)} conexiones · {len(graph.unresolved)} enlaces sin resolver"
        )
        QApplication.restoreOverrideCursor()

    def _make_folder_colors(self, graph: Graph) -> dict[str, tuple[float, float, float]]:
        folders = sorted({n.folder for n in graph.notes})
        colors: dict[str, tuple[float, float, float]] = {}
        index = 0
        for folder in folders:
            if folder == "Raíz":
                colors[folder] = ROOT_COLOR
                continue
            colors[folder] = PALETTE[index % len(PALETTE)]
            index += 1
        return colors

    # -------------------------------------------------------------- listas --
    def _fill_list(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        self._filtered = []
        if not self._graph:
            self.list.blockSignals(False)
            return
        query = _plain(self.search.text().strip())
        notes = self._graph.notes
        for index, note in enumerate(notes):
            haystack = _plain(" ".join([note.title, note.folder, note.tipo,
                                        " ".join(note.tags)]))
            if query and query not in haystack:
                continue
            item = QListWidgetItem(note.title)
            item.setIcon(_dot_icon(self._folder_colors.get(note.folder, ROOT_COLOR)))
            item.setToolTip(f"{note.folder}\n{note.degree} conexiones"
                            + (f"\n#{' #'.join(note.tags[:6])}" if note.tags else ""))
            item.setData(Qt.UserRole, index)
            self.list.addItem(item)
            self._filtered.append(index)
        self.list.blockSignals(False)

        total = len(notes)
        shown = len(self._filtered)
        self.stats_label.setText(
            f"Mostrando {shown} de {total} notas" if query else f"{total} notas en el globo"
        )
        if query and shown:
            self.list.setCurrentRow(0)

    def _select_note(self, index: int, focus: bool = False) -> None:
        if not self._graph:
            return
        self._selected = index
        if 0 <= index < len(self._graph.notes):
            note = self._graph.notes[index]
            self.info_title.setText(note.title)
            tipo = f" · {note.tipo}" if note.tipo else ""
            self.info_meta.setText(f"{note.folder}{tipo} · {note.degree} conexiones")
            if note.tags:
                tags = "  ".join(f"#{tag}" for tag in note.tags[:10])
                self.info_tags.setText(tags)
                self.info_tags.setVisible(True)
            else:
                self.info_tags.setVisible(False)
            self._fill_connections(index)
            self.open_button.setEnabled(True)
            self.focus_button.setEnabled(True)
            self.globe.set_selected(index)
            if focus:
                self.globe.focus_node(index)

            row = self._filtered.index(index) if index in self._filtered else -1
            if row >= 0 and row != self.list.currentRow():
                self.list.blockSignals(True)
                self.list.setCurrentRow(row)
                self.list.blockSignals(False)
        else:
            self._clear_info()

    def _clear_info(self) -> None:
        self._selected = -1
        self.info_title.setText("Selecciona una nota")
        self.info_meta.setText("Haz clic en un nodo del globo o usa el buscador.")
        self.info_tags.setVisible(False)
        self.links.clear()
        self.open_button.setEnabled(False)
        self.focus_button.setEnabled(False)

    def _fill_connections(self, index: int) -> None:
        self.links.clear()
        if not self._graph:
            return
        note = self._graph.notes[index]
        entries: list[tuple[str, int]] = [(f"→ {self._graph.notes[j].title}", j)
                                          for j in note.links]
        incoming = [j for j in note.backlinks if j not in set(note.links)]
        entries += [(f"← {self._graph.notes[j].title}", j) for j in incoming]
        if not entries:
            item = QListWidgetItem("Sin conexiones")
            item.setFlags(Qt.NoItemFlags)
            self.links.addItem(item)
            return
        for text, target in entries:
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, target)
            item.setForeground(QColor.fromRgbF(*self._folder_colors.get(
                self._graph.notes[target].folder, ROOT_COLOR)))
            self.links.addItem(item)

    # ------------------------------------------------------------- eventos --
    def _on_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._filtered):
            self._select_note(self._filtered[row], focus=True)

    def _on_globe_click(self, index: int) -> None:
        if index < 0:
            self._clear_info()
            self.list.clearSelection()
            return
        self._select_note(index)

    def _on_link_activated(self, item: QListWidgetItem) -> None:
        target = item.data(Qt.UserRole)
        if isinstance(target, int) and 0 <= target < len(self._graph.notes):
            self._select_note(target, focus=True)

    def _focus_selected(self) -> None:
        if self._selected >= 0:
            self.globe.focus_node(self._selected, animate=False)

    def _reset_view(self) -> None:
        self.globe.reset_view()
        self._clear_info()
        self.list.clearSelection()

    def _toggle_spin(self, checked: bool) -> None:
        self.globe.auto_rotate = checked

    def _toggle_labels(self, checked: bool) -> None:
        self.globe.show_labels = checked

    def _open_in_obsidian(self, index: int) -> None:
        if not self._graph or not (0 <= index < len(self._graph.notes)):
            return
        note = self._graph.notes[index]
        path = str(note.path).replace("\\", "/")
        url = QUrl("obsidian://open?path=" + quote(path, safe=""))
        if not QDesktopServices.openUrl(url):
            QMessageBox.information(self, "Obsidian",
                                    "No se pudo abrir Obsidian.\n"
                                    "Comprueba que la aplicación esté instalada.")
