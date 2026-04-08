import os
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt

def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_curves(
    curves: Dict[str, List[float]],
    xlabel: str = "Epoch",
    ylabel: str = "Value",
    title: Optional[str] = None,
    savepath: Optional[str] = None,
    show: bool = False,
):
    plt.figure()
    for label, series in curves.items():
        plt.plot(range(1, len(series) + 1), series, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    plt.legend()
    plt.tight_layout()
    if savepath:
        _ensure_dir(savepath)
        plt.savefig(savepath, dpi=200)
    if show:
        plt.show()
    plt.close()

def plot_with_std(
    means: Dict[str, List[float]],
    stds: Dict[str, List[float]],
    xlabel: str = "Epoch",
    ylabel: str = "Value",
    title: Optional[str] = None,
    savepath: Optional[str] = None,
    show: bool = False,
):

    plt.figure()
    for label, mean_series in means.items():
        x = range(1, len(mean_series) + 1)
        std_series = stds.get(label, [0.0] * len(mean_series))
        plt.plot(x, mean_series, label=label)
        upper = [m + s for m, s in zip(mean_series, std_series)]
        lower = [m - s for m, s in zip(mean_series, std_series)]
        plt.fill_between(x, lower, upper, alpha=0.2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    plt.legend()
    plt.tight_layout()
    if savepath:
        _ensure_dir(savepath)
        plt.savefig(savepath, dpi=200)
    if show:
        plt.show()
    plt.close()

def bar_compare(
    values: Dict[str, float],
    ylabel: str = "Score",
    title: Optional[str] = None,
    savepath: Optional[str] = None,
    show: bool = False,
):
    """
    values: {"adam": 0.974, "adamw": 0.981}
    """
    labels = list(values.keys())
    scores = [values[k] for k in labels]
    plt.figure()
    plt.bar(labels, scores)
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    plt.tight_layout()
    if savepath:
        _ensure_dir(savepath)
        plt.savefig(savepath, dpi=200)
    if show:
        plt.show()
    plt.close()
