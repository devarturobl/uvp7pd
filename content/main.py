"""Globo de Conocimiento: visualiza una bóveda de Obsidian como una esfera de nodos.

Uso:
    python main.py [ruta_de_la_boveda]
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from globo.window import MainWindow


def main() -> int:
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    app.setApplicationName("Globo de Conocimiento")
    app.setApplicationDisplayName("Globo de Conocimiento")

    vault = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else None
    window = MainWindow(vault)
    window.show()
    window.raise_()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
