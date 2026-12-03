"""Lectura de una bóveda de Obsidian: notas, enlaces y metadatos.

Convierte una carpeta con notas Markdown en un grafo:

* cada nota es un nodo,
* cada ``[[wikilink]]`` (o enlace relativo a otro ``.md``) es una arista.

No necesita Obsidian abierto ni plugins: sólo lee los archivos.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WIKILINK_RE = re.compile(r"!?\[\[([^\[\]\n]+?)\]\]")
MDLINK_RE = re.compile(r"!?\[[^\]\n]*\]\(([^)\n]+?)\)")
FENCE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.S)
CODE_SPAN_RE = re.compile(r"`[^`\n]*`")
INLINE_TAG_RE = re.compile(r"(?<![\w/#])#([\wÁÉÍÓÚÜÑáéíóúüñ][\wÁÉÍÓÚÜÑáéíóúüñ/\-]*)")

SKIP_DIRS = {
    ".obsidian", ".trash", ".git", ".venv", "venv", "__pycache__",
    "node_modules", ".idea", ".vscode", "globo",
}


def _norm(text: str) -> str:
    """Clave de comparación tolerante a mayúsculas y acentos."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("_", " ")
    text = text.replace("\\", "/")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip().strip("'\"") for v in value if str(v).strip()]
    raw = str(value).strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    return [p.strip().strip("'\"") for p in raw.split(",") if p.strip()]


def _parse_front_matter(text: str) -> tuple[dict, str]:
    """Extrae el YAML inicial (versión mínima) y devuelve el cuerpo."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    block = text[3:end]
    body = text[end + 4:]
    meta: dict[str, object] = {}
    current_key: str | None = None
    for line in block.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.lstrip().startswith("- ") and current_key:
            value = meta.setdefault(current_key, [])
            if not isinstance(value, list):
                value = [value]
                meta[current_key] = value
            value.append(line.lstrip()[2:].strip().strip("'\""))
            continue
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        current_key = key
        if value:
            meta[key] = _as_list(value) if value.startswith("[") else value.strip("'\"")
    return meta, body


def _clean_body(body: str) -> str:
    body = FENCE_RE.sub(" ", body)
    body = CODE_SPAN_RE.sub(" ", body)
    return body


def _wikilink_target(inner: str) -> str:
    inner = inner.replace("\\|", "|")
    inner = inner.split("|", 1)[0]
    inner = inner.split("#", 1)[0]
    # Algunas notas escriben el guion del listado dentro del enlace: [[ - Título]]
    return re.sub(r"^[\s\-•*·]+|\s+$", "", inner)


def _mdlink_target(inner: str) -> str:
    inner = inner.strip().strip("<>").split("#", 1)[0]
    if inner.startswith(("http://", "https://", "mailto:", "obsidian:")):
        return ""
    return inner.replace("%20", " ").strip()


@dataclass
class Note:
    """Una nota del vault."""

    path: Path
    rel: str                      # ruta relativa POSIX, con .md
    title: str                    # nombre del archivo sin extensión
    folder: str                   # carpeta de primer nivel (o "Raíz")
    tipo: str = ""
    tags: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    links: list[int] = field(default_factory=list)      # enlaces salientes
    backlinks: list[int] = field(default_factory=list)  # enlaces entrantes

    @property
    def degree(self) -> int:
        return len(self.links) + len(self.backlinks)


@dataclass
class Graph:
    vault: Path
    notes: list[Note]
    edges: np.ndarray          # (E, 2) int32
    weights: np.ndarray        # (E,) float32
    unresolved: list[str] = field(default_factory=list)

    @property
    def link_count(self) -> int:
        return int(self.weights.sum())

    def neighbors(self, index: int) -> list[int]:
        note = self.notes[index]
        out = [j for j in note.links]
        back = [j for j in note.backlinks if j not in set(note.links)]
        return out + back


def load_vault(root: str | Path) -> Graph:
    """Lee todas las notas de ``root`` y devuelve el grafo resuelto."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"No es una carpeta: {root}")

    paths = sorted(
        p for p in root.rglob("*.md")
        if not any(part in SKIP_DIRS for part in p.relative_to(root).parts)
    )

    notes: list[Note] = []
    bodies: list[str] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        meta, body = _parse_front_matter(text)
        parts = Path(rel).parts
        folder = parts[0] if len(parts) > 1 else "Raíz"
        tags = [t.lstrip("#") for t in _as_list(meta.get("tags"))]
        tags += [t for t in INLINE_TAG_RE.findall(_clean_body(body))]
        seen: dict[str, None] = {}
        for tag in tags:
            if tag and not tag.replace(".", "").isdigit():
                seen.setdefault(tag, None)
        notes.append(Note(
            path=path,
            rel=rel,
            title=path.stem,
            folder=folder,
            tipo=str(meta.get("tipo", "") or ""),
            tags=list(seen),
            aliases=_as_list(meta.get("aliases")) + _as_list(meta.get("alias")),
        ))
        bodies.append(body)

    by_rel: dict[str, int] = {}
    by_name: dict[str, int] = {}
    by_alias: dict[str, int] = {}
    for i, note in enumerate(notes):
        by_rel.setdefault(_norm(note.rel[:-3]), i)
        by_rel.setdefault(_norm(note.rel), i)
        by_name.setdefault(_norm(note.title), i)
        for alias in note.aliases:
            by_alias.setdefault(_norm(alias), i)

    def resolve(target: str) -> int | None:
        if not target:
            return None
        key = _norm(target)
        if key.endswith(".md"):
            key = key[:-3]
        key = key.strip("/")
        for table in (by_rel, by_name, by_alias):
            if key in table:
                return table[key]
        leaf = key.rsplit("/", 1)[-1]
        for table in (by_name, by_alias):
            if leaf in table:
                return table[leaf]
        return None

    out_links: list[set[int]] = [set() for _ in notes]
    pair_weights: dict[tuple[int, int], float] = {}
    unresolved: set[str] = set()

    for i, (note, body) in enumerate(zip(notes, bodies)):
        clean = _clean_body(body)
        targets: list[str] = [_wikilink_target(m) for m in WIKILINK_RE.findall(clean)]
        for raw in MDLINK_RE.findall(clean):
            target = _mdlink_target(raw)
            if not target:
                continue
            candidate = (note.path.parent / target)
            try:
                target = candidate.resolve().relative_to(root).as_posix()
            except (ValueError, OSError):
                pass
            targets.append(target)

        for target in targets:
            j = resolve(target)
            if j is None:
                if target and not target.startswith(("#", "http")):
                    unresolved.add(target)
                continue
            if j == i:
                continue
            out_links[i].add(j)
            key = (min(i, j), max(i, j))
            pair_weights[key] = pair_weights.get(key, 0.0) + 1.0

    for i, targets in enumerate(out_links):
        notes[i].links = sorted(targets)
        for j in targets:
            notes[j].backlinks.append(i)
    for note in notes:
        note.backlinks.sort()

    if pair_weights:
        keys = sorted(pair_weights)
        edges = np.array(keys, dtype=np.int32)
        weights = np.array([pair_weights[k] for k in keys], dtype=np.float32)
    else:
        edges = np.zeros((0, 2), dtype=np.int32)
        weights = np.zeros((0,), dtype=np.float32)

    return Graph(vault=root, notes=notes, edges=edges, weights=weights,
                 unresolved=sorted(unresolved))
