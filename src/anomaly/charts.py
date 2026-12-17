"""The README chart: the same model scored on a hold-out that leaks and on one that does not."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
SEEN, CLEAN, INK, MUTED = "#d1432b", "#b9c3cc", "#16202a", "#5b6670"


def leak_chart(path, seen, leaky_auc, unseen, clean_auc):
    """One dot per fake user in each hold-out, filled when the model had already trained on it."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"wspace": 0.12})
    panels = [(axes[0], seen, leaky_auc, "Hold-out drawn after training"),
              (axes[1], unseen, clean_auc, "A batch the model never saw")]
    for ax, dots, auc, title in panels:
        dots = np.sort(np.asarray(dots))[::-1]
        x, y = np.arange(len(dots)) % 20, -(np.arange(len(dots)) // 20)
        ax.scatter(x, y, s=88, c=np.where(dots, SEEN, CLEAN))
        ax.text(-0.5, 5.1, title, fontsize=12.5, color=INK, weight="bold")
        ax.text(-0.5, 1.7, f"{auc:.2f}", fontsize=40, color=SEEN if dots.any() else INK, weight="bold")
        ax.text(6.7, 1.95, "macro AUC\n(0.5 is guessing)", fontsize=10, color=MUTED, linespacing=1.4)
        ax.text(-0.5, -6.1, f"{dots.sum()} of {len(dots)} fake users were training examples", fontsize=11, color=INK)
        ax.set(xlim=(-1, 20), ylim=(-6.6, 6), aspect="equal")
        ax.axis("off")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
