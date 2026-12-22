"""Shared plotting helpers with optional seaborn support."""

from __future__ import annotations

import matplotlib.pyplot as plt

try:
    import seaborn as sns  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    sns = None


def apply_plot_theme() -> None:
    """Apply a consistent theme, preferring seaborn when available."""
    if sns is not None:
        sns.set_theme(style="whitegrid", context="notebook")
    else:
        plt.style.use("default")


def color_sequence(name: str, n: int) -> list[tuple[float, float, float]]:
    """Return a color sequence from seaborn when available."""
    if sns is not None:
        return sns.color_palette(name, n)
    cmap = plt.get_cmap("tab10")
    return [cmap(i % max(n, 1))[:3] for i in range(n)]


def continuous_cmap(name: str):
    """Return a continuous colormap compatible with matplotlib artists."""
    if sns is not None:
        return sns.color_palette(name, as_cmap=True)
    return plt.get_cmap("viridis")
