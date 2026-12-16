"""Publication-style figures for the E2E-VarNet-style U-Net size sweep."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_figures(df, pv, histories, split, differences, specs, folder):
    assert len(df) == 4 and set(df.family) == {"fastmri"}
    g = df.sort_values("parameters")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    blue = "#176B91"
    size_colors = plt.cm.Blues(np.linspace(.4, .95, 4))

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=190, bbox_inches="tight")
        fig.savefig(folder / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    def capacity_axis(ax):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 5, 10, 20], labels=["1", "5", "10", "20"])
        ax.set_xlabel("Actual trainable parameters (millions)")
        ax.grid(alpha=.2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, metric, title in zip(axes, ["nmse", "ssim"],
                               ["Test NMSE (lower is better)", "Test SSIM (higher is better)"]):
        ax.plot(g.parameters / 1e6, g[f"test_{metric}"], "o-", color=blue, ms=6)
        ax.set_title(title)
        capacity_axis(ax)
    save(fig, "capacity_curves")

    fig, ax = plt.subplots(figsize=(9, 3.4), constrained_layout=True)
    for (_, row), color in zip(g.iterrows(), size_colors):
        h = histories[row.label].dropna(subset=["val_nmse"])
        h = h[h.step > 0]
        ax.plot(h.step / 1000, h.val_nmse, color=color, label=f"~{row.budget_m:g}M", lw=1.5)
        ax.scatter(row.checkpoint_step / 1000, row.best_val_nmse, color=color,
                   edgecolor="white", zorder=4, s=50)
    ax.set(xlabel="Training updates (thousands)", ylabel="Validation mean-volume NMSE")
    ax.grid(alpha=.2)
    ax.legend(ncol=4, fontsize=9)
    save(fig, "validation_trajectories")

    fig, ax = plt.subplots(figsize=(9, 3.3), constrained_layout=True)
    for group, marker, style, color in [("train", "o", ":", "#176B91"),
                                        ("val", "s", "--", "#CC6C27"),
                                        ("test", "^", "-", "#4C956C")]:
        ax.plot(g.parameters / 1e6, g[f"{group}_nmse"], marker=marker, ls=style,
                label=group, color=color, lw=1.5)
    ax.set_ylabel("Mean-volume NMSE at selected checkpoint")
    capacity_axis(ax)
    ax.legend(ncol=3, fontsize=9)
    save(fig, "fixed_checkpoint_fit")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    volumes = sorted(split["test"])
    volume_colors = ["#277DA8", "#F0A33A", "#4C956C", "#A46C91"]
    for ax, metric, xlabel in zip(axes, ["nmse", "ssim"],
        ["NMSE reduction x 1,000 (positive favors larger)",
         "SSIM increase x 1,000 (positive favors larger)"]):
        for index, (title, _, _) in enumerate(specs):
            d = pd.DataFrame(differences).query("comparison == @title").set_index("volume")
            values = d[f"{metric}_difference"].reindex(volumes).to_numpy() * 1000 * (-1 if metric == "nmse" else 1)
            ax.hlines(index, values.min(), values.max(), color="#AAB4BD", lw=2)
            for j, (value, color) in enumerate(zip(values, volume_colors)):
                ax.scatter(value, index + (j - 1.5) * .06, color=color, s=32, zorder=4,
                           label=f"V{j+1}" if index == 0 else None)
            ax.scatter(values.mean(), index, marker="D", color="#142C3D", s=35, zorder=5)
        ax.axvline(0, color="#7E8A91", ls="--", lw=1)
        ax.set_yticks(range(len(specs)), [s[0] for s in specs], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", alpha=.2)
    axes[1].legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.17))
    save(fig, "paired_test_differences")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), constrained_layout=True)
    for ax, field, title in zip(axes,
        ["training_validation_minutes", "median_logged_step_seconds", "peak_allocated_gpu_gib"],
        ["Training + validation (minutes)", "Median logged update (seconds)", "Peak allocated GPU memory (GiB)"]):
        ax.plot(g.parameters / 1e6, g[field], "o-", color=blue)
        ax.set_title(title, fontsize=9)
        capacity_axis(ax)
        ax.set_xlabel("Parameters (millions)", fontsize=9)
    save(fig, "compute_costs")
