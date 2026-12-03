"""Distribución de los nodos sobre la superficie de la esfera.

Se usa un modelo de fuerzas restringido a la esfera unidad:

* repulsión entre todos los pares (los nodos se separan),
* atracción tipo muelle entre notas enlazadas (los nodos relacionados se acercan).

El resultado son "constelaciones" de notas afines repartidas por el globo.
"""

from __future__ import annotations

import numpy as np


def fibonacci_sphere(n: int) -> np.ndarray:
    """Reparto cuasi uniforme de ``n`` puntos sobre la esfera unidad."""
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack(
        [np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)],
        axis=1,
    )


def _tangent(vectors: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Parte tangencial de ``vectors`` en los puntos ``anchors`` (esfera unidad)."""
    radial = np.sum(vectors * anchors, axis=-1, keepdims=True)
    return vectors - radial * anchors


def _apply(force: np.ndarray, index: np.ndarray, value: np.ndarray) -> None:
    """Suma ``value`` en ``force[index]`` admitiendo índices repetidos."""
    order = np.argsort(index, kind="stable")
    idx = index[order]
    vals = value[order]
    boundaries = np.flatnonzero(np.diff(idx)) + 1
    force[idx[np.r_[0, boundaries]]] += np.add.reduceat(vals, np.r_[0, boundaries], axis=0)


def spherical_layout(
    n: int,
    edges: np.ndarray,
    weights: np.ndarray | None = None,
    iterations: int | None = None,
    seed: int = 7,
    repulsion: float = 0.6,
    attraction: float = 2.0,
    rest_factor: float = 0.55,
) -> np.ndarray:
    """Devuelve ``n`` posiciones unitarias agrupadas por relación."""
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if n == 1:
        return np.array([[0.0, 0.0, 1.0]])

    if iterations is None:
        iterations = int(np.clip(900 * (123.0 / n) ** 0.35, 260, 900))

    rng = np.random.default_rng(seed)
    pos = fibonacci_sphere(n) + rng.normal(0.0, 0.22, (n, 3))
    pos /= np.linalg.norm(pos, axis=1, keepdims=True)

    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if weights is None or len(weights) == 0:
        weights = np.ones(len(edges))
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / max(weights.mean(), 1e-9)

    # Distancia de reposo: la que deja a cada nodo su parcelita de esfera.
    rest = float(np.sqrt(4.0 * np.pi / n)) * rest_factor
    step_cap = np.sqrt(4.0 * np.pi / n) * 3.0

    # En bóvedas grandes cada nodo sólo "siente" una muestra de los demás.
    sample = None if n <= 420 else min(360, n - 1)

    vel = np.zeros_like(pos)
    for step in range(iterations):
        t = step / max(1, iterations - 1)
        lr = 0.30 * (1.0 - t) ** 1.2 + 0.0015

        force = np.zeros_like(pos)
        if sample is None:
            diff = pos[:, None, :] - pos[None, :, :]
            dist = np.linalg.norm(diff, axis=2) + 1e-6
            strength = repulsion / (dist ** 2 + 0.02)
            np.fill_diagonal(strength, 0.0)
            tang = _tangent(diff, pos[:, None, :])
            tnorm = np.linalg.norm(tang, axis=2) + 1e-6
            force = np.sum(tang / tnorm[..., None] * strength[..., None], axis=1)
        else:
            partners = rng.integers(0, n, size=(n, sample))
            clash = partners == np.arange(n)[:, None]
            partners[clash] = (partners[clash] + 1) % n
            diff = pos[:, None, :] - pos[partners]
            dist = np.linalg.norm(diff, axis=2) + 1e-6
            tang = _tangent(diff, pos[:, None, :])
            tnorm = np.linalg.norm(tang, axis=2) + 1e-6
            strength = repulsion / (dist ** 2 + 0.02) * (n / sample)
            force = np.sum(tang / tnorm[..., None] * strength[..., None], axis=1)

        # Atracción por enlaces (muelle hacia la distancia de reposo).
        if len(edges):
            a, b = edges[:, 0], edges[:, 1]
            delta = pos[b] - pos[a]
            gap = np.linalg.norm(delta, axis=1) + 1e-6
            tangent = _tangent(delta, pos[a])
            tnorm = np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-6
            pull = attraction * (gap - rest)[:, None] * weights[:, None] * tangent / tnorm
            _apply(force, np.concatenate([a, b]), np.vstack([pull, -pull]))

        magnitude = np.linalg.norm(force, axis=1, keepdims=True) + 1e-9
        force *= np.minimum(1.0, step_cap / magnitude)
        vel = vel * 0.6 + force * lr
        pos = pos + vel
        pos /= np.linalg.norm(pos, axis=1, keepdims=True)

    return pos


def layout_stats(pos: np.ndarray, edges: np.ndarray) -> str:
    """Resumen textual útil para depurar la calidad de la distribución."""
    if len(pos) < 2:
        return "pocos nodos"
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(axis=1)
    random_mean = dist[np.isfinite(dist)].mean()
    edge_mean = (np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=1).mean()
                 if len(edges) else float("nan"))
    return (f"vecino medio={nearest.mean():.3f} min={nearest.min():.3f} "
            f"arista media={edge_mean:.3f} (aleatorio {random_mean:.3f})")
