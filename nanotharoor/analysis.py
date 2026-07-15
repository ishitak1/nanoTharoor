import os
import json
import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Optional, Tuple
import torch


PALETTE = {
    "bg":         "#0D0D0D",
    "bg_panel":   "#141414",
    "grid":       "#1E1E1E",
    "text":       "#E8E8E8",
    "text_dim":   "#666666",
    "indigo":     "#5B6EF5",   # epoch 1
    "violet":     "#9B6EF5",   # epoch 2
    "rose":       "#F56E9B",   # epoch 3
    "gold":       "#F5C26E",   # epoch 4 / final
    "crimson":    "#E03A3A",   # Fisher overlap accent
    "emerald":    "#3AE08A",   # positive finding accent
    "white":      "#FFFFFF",
}

EPOCH_COLORS = [PALETTE["indigo"], PALETTE["violet"], PALETTE["rose"], PALETTE["gold"]]

# Custom colormap: indigo → gold (for training progression)
TRAINING_CMAP = LinearSegmentedColormap.from_list(
    "training",
    [PALETTE["indigo"], PALETTE["violet"], PALETTE["rose"], PALETTE["gold"]],
)

# Custom colormap: dark blue → crimson (for Fisher importance)
FISHER_CMAP = LinearSegmentedColormap.from_list(
    "fisher",
    ["#0D1B4D", "#1E3A8A", "#7C3AED", PALETTE["crimson"]],
)


def apply_style() -> None:
    """Apply the nanoTharoor visual style to all matplotlib figures."""
    plt.rcParams.update({
        "figure.facecolor":     PALETTE["bg"],
        "axes.facecolor":       PALETTE["bg_panel"],
        "axes.edgecolor":       PALETTE["grid"],
        "axes.labelcolor":      PALETTE["text"],
        "axes.titlecolor":      PALETTE["text"],
        "axes.grid":            True,
        "grid.color":           PALETTE["grid"],
        "grid.linewidth":       0.5,
        "xtick.color":          PALETTE["text_dim"],
        "ytick.color":          PALETTE["text_dim"],
        "text.color":           PALETTE["text"],
        "figure.dpi":           150,
        "font.family":          "monospace",
        "font.size":            9,
        "axes.titlesize":       11,
        "axes.labelsize":       9,
        "legend.facecolor":     PALETTE["bg_panel"],
        "legend.edgecolor":     PALETTE["grid"],
        "legend.labelcolor":    PALETTE["text"],
        "savefig.facecolor":    PALETTE["bg"],
        "savefig.bbox":         "tight",
        "savefig.dpi":          200,
    })



def plot_svd_evolution(
    checkpoint_dir: str,
    output_path: str,
    n_layers_to_show: int = 6,
) -> plt.Figure:
    """
    Plot how singular values of delta_W evolve across training epochs.

    Each subplot = one LoRA layer (we pick a representative sample).
    Each line = one epoch, coloured indigo → gold.
    X-axis = singular value index (1 to r).
    Y-axis = singular value magnitude.

    The "elbow" that forms shows the model concentrating style information
    into a low-dimensional subspace.

    Args:
        checkpoint_dir:   directory containing epoch_01/, epoch_02/, etc.
        output_path:      where to save the figure
        n_layers_to_show: how many layers to show (pick every Nth layer)
    """
    apply_style()

    # Load SVD snapshots from each checkpoint
    epochs = sorted([
        d for d in os.listdir(checkpoint_dir)
        if d.startswith("epoch_") and os.path.isdir(os.path.join(checkpoint_dir, d))
    ])

    if not epochs:
        print(f"No epoch checkpoints found in {checkpoint_dir}")
        return None

    snapshots = {}
    for epoch_dir in epochs:
        path = os.path.join(checkpoint_dir, epoch_dir, "svd_snapshot.json")
        if os.path.exists(path):
            with open(path) as f:
                snapshots[epoch_dir] = json.load(f)

    if not snapshots:
        print("No SVD snapshots found")
        return None

    # Pick representative layers to display
    all_layers = list(list(snapshots.values())[0].keys())
    # Sample every N-th layer to get a spread across depth
    step = max(1, len(all_layers) // n_layers_to_show)
    selected_layers = all_layers[::step][:n_layers_to_show]

    # Layout: 2 rows x 3 cols (for 6 layers)
    n_cols = 3
    n_rows = math.ceil(len(selected_layers) / n_cols)

    fig = plt.figure(figsize=(14, 4 * n_rows))
    fig.suptitle(
        "Singular Value Evolution Across Training\n"
        "Style information concentrating into fewer dimensions",
        fontsize=13, color=PALETTE["text"], y=1.01, fontweight="bold"
    )

    colors = EPOCH_COLORS[:len(epochs)]
    if len(epochs) > len(EPOCH_COLORS):
        colors = [TRAINING_CMAP(i / (len(epochs) - 1)) for i in range(len(epochs))]

    for plot_idx, layer_name in enumerate(selected_layers):
        ax = fig.add_subplot(n_rows, n_cols, plot_idx + 1)

        # Short display name for the layer
        parts = layer_name.split(".")
        display_name = ".".join(parts[-3:]) if len(parts) >= 3 else layer_name

        max_sv = 0.0

        for epoch_idx, (epoch_dir, snapshot) in enumerate(snapshots.items()):
            if layer_name not in snapshot:
                continue

            sv = np.array(snapshot[layer_name])
            sv = sv[sv > 1e-8]  # drop near-zero

            x = np.arange(1, len(sv) + 1)
            color = colors[epoch_idx]
            epoch_num = epoch_dir.replace("epoch_", "")

            ax.plot(
                x, sv,
                color=color,
                linewidth=1.8,
                label=f"Epoch {epoch_num}",
                marker="o",
                markersize=3,
                alpha=0.9,
            )
            max_sv = max(max_sv, sv.max())

        # Shade the "elbow region" — first 3 singular values
        ax.axvspan(0.5, 3.5, alpha=0.06, color=PALETTE["gold"], zorder=0)
        ax.text(
            2, max_sv * 0.05, "dominant\ndimensions",
            color=PALETTE["gold"], fontsize=6, ha="center", alpha=0.7
        )

        ax.set_title(display_name, fontsize=8, pad=6)
        ax.set_xlabel("Singular value index", fontsize=7)
        ax.set_ylabel("σ magnitude", fontsize=7)
        ax.set_xlim(0.5, len(sv) + 0.5)

        if plot_idx == 0:
            ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path)
    print(f"SVD evolution plot saved to {output_path}")
    return fig



def plot_effective_rank_heatmap(
    checkpoint_dir: str,
    output_path: str,
) -> plt.Figure:
    """
    Heatmap showing effective rank of each LoRA layer at each epoch.

    Rows = transformer layers (depth).
    Columns = epochs.
    Colour = effective rank (1 = collapsed to 1D, r=16 = fully spread).

    This reveals which transformer layers are learning concentrated
    style representations vs spread-out ones.

    Args:
        checkpoint_dir: directory with epoch checkpoints
        output_path:    where to save the figure
    """
    apply_style()

    epochs = sorted([
        d for d in os.listdir(checkpoint_dir)
        if d.startswith("epoch_") and os.path.isdir(os.path.join(checkpoint_dir, d))
    ])

    erank_data = {}  # layer_name -> list of eranks across epochs
    layer_names = None

    for epoch_dir in epochs:
        path = os.path.join(checkpoint_dir, epoch_dir, "effective_ranks.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            eranks = json.load(f)

        if layer_names is None:
            layer_names = list(eranks.keys())

        for name in layer_names:
            erank_data.setdefault(name, []).append(eranks.get(name, 0.0))

    if not layer_names:
        print("No effective rank data found")
        return None

    # Build matrix: rows=layers, cols=epochs
    matrix = np.array([erank_data[name] for name in layer_names])

    # Compress layer names for display
    def short_name(n):
        parts = n.split(".")
        # e.g. model.layers.5.self_attn.q_proj -> L5.q
        layer_num = next((p for p in parts if p.isdigit()), "?")
        proj = parts[-1].replace("_proj", "")
        return f"L{layer_num}.{proj}"

    short_names = [short_name(n) for n in layer_names]
    epoch_labels = [e.replace("epoch_", "E") for e in epochs]

    fig, ax = plt.subplots(figsize=(max(6, len(epochs) * 1.2), max(8, len(layer_names) * 0.25)))

    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap=FISHER_CMAP,
        vmin=1.0,
        vmax=16.0,
        interpolation="nearest",
    )

    # Axes
    ax.set_xticks(range(len(epoch_labels)))
    ax.set_xticklabels(epoch_labels, fontsize=8)
    ax.set_yticks(range(len(short_names)))
    ax.set_yticklabels(short_names, fontsize=6)
    ax.set_xlabel("Training Epoch", fontsize=9)
    ax.set_ylabel("LoRA Layer", fontsize=9)
    ax.set_title(
        "Effective Rank of Δ W = BA per Layer per Epoch\n"
        "Low = style concentrated in few dimensions   High = spread across rank budget",
        fontsize=10, pad=10
    )

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Effective Rank (max=16)", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text_dim"])

    # Horizontal line between every 4 layers (separates attention matrix types)
    for i in range(4, len(layer_names), 4):
        ax.axhline(i - 0.5, color=PALETTE["grid"], linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Effective rank heatmap saved to {output_path}")
    return fig



def plot_fisher_lora_overlap(
    overlap_results: Dict,
    output_path: str,
) -> plt.Figure:
    """
    Visualise the overlap between Fisher importance and LoRA update magnitude.

    Two panels:
        Left:  scatter plot — Fisher importance vs LoRA update magnitude,
               one point per layer, coloured by layer depth.
               Pearson r annotated.

        Right: bar chart — "energy in high-Fisher regions" per layer,
               showing what fraction of the LoRA update lands on
               Fisher-important parameters.

    Args:
        overlap_results: output of lora.compute_lora_fisher_overlap()
        output_path:     where to save the figure
    """
    apply_style()

    if not overlap_results:
        print("No overlap results to plot")
        return None

    layer_names = list(overlap_results.keys())
    pearson_r   = [overlap_results[n]["pearson_r"] for n in layer_names]
    energy_high = [overlap_results[n]["energy_in_high_fisher"] for n in layer_names]
    eranks      = [overlap_results[n]["effective_rank"] for n in layer_names]

    # Assign depth index from layer name
    def get_depth(name):
        parts = name.split(".")
        for p in parts:
            if p.isdigit():
                return int(p)
        return 0

    depths = [get_depth(n) for n in layer_names]
    max_depth = max(depths) if depths else 1
    depth_colours = [TRAINING_CMAP(d / max_depth) for d in depths]

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(
        "Fisher Information ↔ LoRA Update Overlap\n"
        "Does LoRA modify parameters the base model relies on?",
        fontsize=13, fontweight="bold", color=PALETTE["text"]
    )

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ---- Panel 1: Pearson r per layer ----
    ax1 = fig.add_subplot(gs[0])
    sorted_idx = np.argsort(pearson_r)
    sorted_r   = [pearson_r[i] for i in sorted_idx]
    sorted_c   = [depth_colours[i] for i in sorted_idx]

    bars = ax1.barh(
        range(len(sorted_r)), sorted_r,
        color=sorted_c, edgecolor="none", height=0.7
    )
    ax1.axvline(0, color=PALETTE["text_dim"], linewidth=0.8, linestyle="--")
    ax1.set_xlabel("Pearson r (Fisher × LoRA magnitude)", fontsize=8)
    ax1.set_title("Correlation per Layer", fontsize=10)
    ax1.set_yticks([])

    # Annotate mean
    mean_r = np.mean(pearson_r)
    ax1.axvline(mean_r, color=PALETTE["crimson"], linewidth=1.5, alpha=0.8)
    ax1.text(
        mean_r, len(sorted_r) * 0.95,
        f"mean r={mean_r:.3f}",
        color=PALETTE["crimson"], fontsize=8, ha="center"
    )

    # Colour bar for depth
    sm = plt.cm.ScalarMappable(cmap=TRAINING_CMAP, norm=plt.Normalize(0, max_depth))
    sm.set_array([])
    cbar1 = plt.colorbar(sm, ax=ax1, shrink=0.5, pad=0.02)
    cbar1.set_label("Layer depth", fontsize=7)

    # ---- Panel 2: Energy in high-Fisher regions ----
    ax2 = fig.add_subplot(gs[1])
    x = np.arange(len(layer_names))

    # Sort by energy for visual clarity
    sorted_energy_idx = np.argsort(energy_high)[::-1]
    sorted_energy     = [energy_high[i] for i in sorted_energy_idx]
    sorted_ec         = [depth_colours[i] for i in sorted_energy_idx]

    ax2.bar(
        range(len(sorted_energy)), sorted_energy,
        color=sorted_ec, edgecolor="none", width=0.8
    )
    ax2.axhline(0.1, color=PALETTE["text_dim"], linewidth=0.8,
                linestyle="--", label="10% (random baseline)")
    ax2.set_xlabel("Layer (sorted by energy)", fontsize=8)
    ax2.set_ylabel("Fraction of ΔW energy", fontsize=8)
    ax2.set_title("LoRA Energy in\nHigh-Fisher Regions (top 10%)", fontsize=10)
    ax2.legend(fontsize=7)
    ax2.set_ylim(0, min(1.0, max(sorted_energy) * 1.2))
    ax2.set_xticks([])

    mean_energy = np.mean(energy_high)
    ax2.axhline(mean_energy, color=PALETTE["crimson"], linewidth=1.5, alpha=0.8)
    ax2.text(
        len(sorted_energy) * 0.5, mean_energy * 1.05,
        f"mean={mean_energy:.3f}",
        color=PALETTE["crimson"], fontsize=8, ha="center"
    )

    # ---- Panel 3: Effective rank vs Pearson r ----
    ax3 = fig.add_subplot(gs[2])
    sc = ax3.scatter(
        pearson_r, eranks,
        c=depths, cmap=TRAINING_CMAP,
        s=60, alpha=0.8, edgecolors="none",
        vmin=0, vmax=max_depth,
    )

    # Fit a trend line
    if len(pearson_r) > 3:
        z = np.polyfit(pearson_r, eranks, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(pearson_r), max(pearson_r), 100)
        ax3.plot(x_line, p(x_line), color=PALETTE["crimson"],
                 linewidth=1.2, alpha=0.7, linestyle="--")

    ax3.set_xlabel("Pearson r (Fisher × LoRA)", fontsize=8)
    ax3.set_ylabel("Effective rank of ΔW", fontsize=8)
    ax3.set_title("Does Higher Overlap\nCorrelate with Lower Rank?", fontsize=10)

    # Quadrant labels
    mid_r = np.median(pearson_r)
    mid_e = np.median(eranks)
    ax3.axvline(mid_r, color=PALETTE["grid"], linewidth=0.5, alpha=0.5)
    ax3.axhline(mid_e, color=PALETTE["grid"], linewidth=0.5, alpha=0.5)
    ax3.text(max(pearson_r) * 0.95, max(eranks) * 0.95,
             "high overlap\nhigh rank", color=PALETTE["text_dim"],
             fontsize=6, ha="right", va="top")
    ax3.text(min(pearson_r) * 0.95, min(eranks) * 1.05,
             "low overlap\nlow rank", color=PALETTE["text_dim"],
             fontsize=6, ha="left", va="bottom")

    plt.colorbar(sc, ax=ax3, shrink=0.5).set_label("Layer depth", fontsize=7)

    # ---- Interpretation text ----
    interpretation = (
        f"mean Pearson r = {mean_r:.3f}  |  "
        f"mean energy in top-10% Fisher params = {mean_energy:.1%}"
    )
    if mean_r < 0.1:
        finding = "LoRA updates are largely orthogonal to Fisher-important directions → implicit forgetting protection"
        finding_color = PALETTE["emerald"]
    elif mean_r < 0.3:
        finding = "Moderate overlap — LoRA partially modifies important parameters, some forgetting likely"
        finding_color = PALETTE["gold"]
    else:
        finding = "High overlap — LoRA significantly modifies Fisher-important parameters, forgetting risk"
        finding_color = PALETTE["crimson"]

    fig.text(
        0.5, -0.02, f"{interpretation}\n{finding}",
        ha="center", fontsize=9, color=finding_color, style="italic"
    )

    plt.savefig(output_path, bbox_inches="tight")
    print(f"Fisher-LoRA overlap plot saved to {output_path}")
    return fig



def plot_loss_landscape(
    model,
    eval_loader,
    device: torch.device,
    dtype: torch.dtype,
    output_path: str,
    grid_size: int = 25,
    alpha_range: float = 0.8,
    label: str = "nanoTharoor",
) -> plt.Figure:
    """
    Render the 3D loss landscape around the trained model's weights.

    Uses filter-normalised random directions (Li et al., 2018).
    Evaluates loss at grid_size x grid_size points around the current weights.

    Args:
        model:        trained model (LoRAModel or merged base model)
        eval_loader:  DataLoader for evaluation data
        device:       torch device
        dtype:        torch dtype
        output_path:  where to save the figure
        grid_size:    resolution of the grid (higher = slower, prettier)
        alpha_range:  how far to perturb weights (fraction of weight norm)
        label:        model name for the plot title

    Returns:
        matplotlib Figure
    """
    apply_style()
    print(f"Computing loss landscape ({grid_size}x{grid_size} grid)...")

    # Get current parameters as a flat vector
    params = [p for p in model.parameters() if p.requires_grad]
    shapes = [p.shape for p in params]

    def get_flat_params():
        return torch.cat([p.data.flatten() for p in params])

    def set_flat_params(flat):
        offset = 0
        for p, shape in zip(params, shapes):
            numel = p.numel()
            p.data.copy_(flat[offset:offset + numel].reshape(shape))
            offset += numel

    # Save original weights
    original_flat = get_flat_params().clone()

    # Generate two random filter-normalised directions
    def random_direction():
        """Random direction with filter normalisation."""
        direction = []
        for p in params:
            d = torch.randn_like(p.data)
            # Filter normalisation: scale each filter to match weight norm
            if d.dim() >= 2:
                # Normalise each row (output neuron) separately
                for i in range(d.shape[0]):
                    d[i] = d[i] / (d[i].norm() + 1e-8) * (p.data[i].norm() + 1e-8)
            else:
                d = d / (d.norm() + 1e-8) * (p.data.norm() + 1e-8)
            direction.append(d.flatten())
        return torch.cat(direction)

    dir1 = random_direction()
    dir2 = random_direction()

    # Orthogonalise dir2 against dir1 (Gram-Schmidt)
    dir2 = dir2 - (dir2 @ dir1 / (dir1 @ dir1 + 1e-8)) * dir1

    # Evaluation function
    @torch.no_grad()
    def compute_loss_at(flat_params):
        set_flat_params(flat_params)
        model.eval()
        total_loss = 0.0
        n_batches = 0
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            total_loss += outputs.loss.item()
            n_batches += 1
            if n_batches >= 5:   # use first 5 batches for speed
                break
        return total_loss / max(1, n_batches)

    # Grid evaluation
    alphas = np.linspace(-alpha_range, alpha_range, grid_size)
    betas  = np.linspace(-alpha_range, alpha_range, grid_size)
    Z = np.zeros((grid_size, grid_size))

    for i, alpha in enumerate(alphas):
        for j, beta in enumerate(betas):
            perturbed = original_flat + alpha * dir1 + beta * dir2
            Z[i, j] = compute_loss_at(perturbed)

        if (i + 1) % 5 == 0:
            print(f"  Grid: {i+1}/{grid_size} rows done")

    # Restore original weights
    set_flat_params(original_flat)

    # ---- Plot ----
    X, Y = np.meshgrid(alphas, betas, indexing="ij")

    fig = plt.figure(figsize=(12, 9))
    fig.suptitle(
        f"Loss Landscape — {label}\n"
        f"Two random filter-normalised directions around trained weights",
        fontsize=12, fontweight="bold", color=PALETTE["text"]
    )

    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(PALETTE["bg"])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(PALETTE["grid"])
    ax.yaxis.pane.set_edgecolor(PALETTE["grid"])
    ax.zaxis.pane.set_edgecolor(PALETTE["grid"])

    # Clip extreme values for visual clarity
    Z_clipped = np.clip(Z, np.percentile(Z, 5), np.percentile(Z, 95))

    surf = ax.plot_surface(
        X, Y, Z_clipped,
        cmap=FISHER_CMAP,
        alpha=0.85,
        linewidth=0,
        antialiased=True,
        rcount=grid_size,
        ccount=grid_size,
    )

    # Mark the minimum (trained weights)
    min_idx = np.unravel_index(np.argmin(Z_clipped), Z_clipped.shape)
    ax.scatter(
        [X[min_idx]], [Y[min_idx]], [Z_clipped[min_idx]],
        color=PALETTE["gold"], s=80, zorder=5, label="Trained weights"
    )

    ax.set_xlabel("Direction 1", fontsize=8, color=PALETTE["text_dim"])
    ax.set_ylabel("Direction 2", fontsize=8, color=PALETTE["text_dim"])
    ax.set_zlabel("Loss", fontsize=8, color=PALETTE["text_dim"])
    ax.tick_params(colors=PALETTE["text_dim"], labelsize=7)
    ax.legend(fontsize=8)

    fig.colorbar(surf, ax=ax, shrink=0.4, pad=0.1).set_label("Loss", fontsize=8)

    plt.savefig(output_path, bbox_inches="tight")
    print(f"Loss landscape saved to {output_path}")
    return fig



def plot_loss_curves(
    checkpoint_dir: str,
    output_path: str,
) -> plt.Figure:
    """
    Plot train and eval loss across epochs.

    Simple but important: this is the first thing you look at to
    diagnose whether training went well or overfit.
    """
    apply_style()

    curves_path = os.path.join(checkpoint_dir, "loss_curves.json")
    if not os.path.exists(curves_path):
        print(f"No loss_curves.json found in {checkpoint_dir}")
        return None

    with open(curves_path) as f:
        data = json.load(f)

    train_loss = data["train"]
    eval_loss  = data["eval"]
    epochs = list(range(1, len(train_loss) + 1))

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(epochs, train_loss, color=PALETTE["indigo"], linewidth=2.5,
            marker="o", markersize=7, label="Train loss")
    ax.plot(epochs, eval_loss,  color=PALETTE["gold"],   linewidth=2.5,
            marker="s", markersize=7, label="Eval loss", linestyle="--")

    # Shade the gap between train and eval (overfitting indicator)
    ax.fill_between(epochs, train_loss, eval_loss,
                    alpha=0.1, color=PALETTE["crimson"],
                    label="Train-eval gap")

    # Annotate final values
    ax.annotate(
        f"{train_loss[-1]:.4f}",
        xy=(epochs[-1], train_loss[-1]),
        xytext=(epochs[-1] - 0.3, train_loss[-1] - 0.05),
        color=PALETTE["indigo"], fontsize=9,
    )
    ax.annotate(
        f"{eval_loss[-1]:.4f}",
        xy=(epochs[-1], eval_loss[-1]),
        xytext=(epochs[-1] - 0.3, eval_loss[-1] + 0.03),
        color=PALETTE["gold"], fontsize=9,
    )

    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Cross-entropy loss", fontsize=10)
    ax.set_title("nanoTharoor Training Dynamics", fontsize=12, fontweight="bold")
    ax.set_xticks(epochs)
    ax.legend(fontsize=9)

    # Diagnosis text
    final_gap = eval_loss[-1] - train_loss[-1]
    if final_gap > 0.5:
        diagnosis = "⚠  Large train-eval gap — consider fewer epochs or more data"
        color = PALETTE["crimson"]
    elif final_gap > 0.2:
        diagnosis = "◆  Moderate gap — training looks reasonable"
        color = PALETTE["gold"]
    else:
        diagnosis = "✓  Small gap — good generalisation"
        color = PALETTE["emerald"]

    fig.text(0.5, -0.04, diagnosis, ha="center", fontsize=9,
             color=color, style="italic")

    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Loss curves saved to {output_path}")
    return fig



def plot_vocabulary_fingerprint(
    eval_results_path: str,
    output_path: str,
) -> plt.Figure:
    """
    Visualise which Tharoor-signature words appear most in model outputs.

    Radar/spider chart of vocabulary category frequencies.
    Compares base model vs nanoTharoor.

    Args:
        eval_results_path: path to eval_results.json from evaluate.py
        output_path:       where to save the figure
    """
    apply_style()

    if not os.path.exists(eval_results_path):
        print(f"No eval results found at {eval_results_path}")
        return None

    with open(eval_results_path) as f:
        data = json.load(f)

    VOCAB_CATEGORIES = {
        "Hedging":       ["merely", "simply", "precisely", "exactly"],
        "Civilisational":["civilisational", "constitutional", "democratic", "republic"],
        "Paradox":       ["paradox", "irony", "contradiction", "tension"],
        "Consequential": ["consequential", "significant", "important", "crucial"],
        "Formidable":    ["formidable", "extraordinary", "remarkable", "exceptional"],
        "Historical":    ["nehru", "ambedkar", "gandhi", "churchill", "annan"],
    }

    categories = list(VOCAB_CATEGORIES.keys())
    N = len(categories)

    # Count frequencies across all responses
    counts = {cat: 0 for cat in categories}
    total_words = 0

    for result in data.get("results", []):
        text = result.get("response", "").lower()
        total_words += len(text.split())
        for cat, words in VOCAB_CATEGORIES.items():
            counts[cat] += sum(text.count(w) for w in words)

    # Normalise per 1000 words
    freq = [1000 * counts[cat] / max(1, total_words) for cat in categories]

    # Radar chart
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    freq_plot = freq + [freq[0]]  # close the loop
    angles_plot = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    ax.set_facecolor(PALETTE["bg_panel"])
    fig.patch.set_facecolor(PALETTE["bg"])

    ax.plot(angles_plot, freq_plot, color=PALETTE["gold"],
            linewidth=2.5, alpha=0.9)
    ax.fill(angles_plot, freq_plot, color=PALETTE["gold"], alpha=0.2)

    ax.set_xticks(angles)
    ax.set_xticklabels(categories, color=PALETTE["text"], fontsize=10)
    ax.set_yticklabels([])
    ax.grid(color=PALETTE["grid"], linewidth=0.5)
    ax.spines["polar"].set_color(PALETTE["grid"])

    ax.set_title(
        "nanoTharoor Vocabulary Fingerprint\n(frequency per 1,000 words)",
        fontsize=12, fontweight="bold", color=PALETTE["text"], pad=20
    )

    plt.savefig(output_path, bbox_inches="tight")
    print(f"Vocabulary fingerprint saved to {output_path}")
    return fig



def run_all_analyses(
    checkpoint_dir: str = "checkpoints",
    output_dir: str = "plots",
    overlap_results: Optional[Dict] = None,
    model=None,
    eval_loader=None,
    device=None,
    dtype=None,
    eval_results_path: str = "eval_results.json",
) -> None:
    """
    Run all analyses and save all plots to output_dir.

    Args:
        checkpoint_dir:   directory with epoch checkpoints from train.py
        output_dir:       where to save all plots
        overlap_results:  output of compute_lora_fisher_overlap() (optional)
        model:            trained model for loss landscape (optional)
        eval_loader:      DataLoader for loss landscape (optional)
        device:           torch device
        dtype:            torch dtype
        eval_results_path: path to eval_results.json for vocab fingerprint
    """
    os.makedirs(output_dir, exist_ok=True)
    apply_style()

    print("="*60)
    print("Running nanoTharoor Analysis Suite")
    print("="*60)

    # 1. Loss curves
    print("\n[1/5] Loss curves...")
    plot_loss_curves(
        checkpoint_dir=checkpoint_dir,
        output_path=os.path.join(output_dir, "loss_curves.png"),
    )

    # 2. SVD evolution
    print("\n[2/5] SVD evolution...")
    plot_svd_evolution(
        checkpoint_dir=checkpoint_dir,
        output_path=os.path.join(output_dir, "svd_evolution.png"),
    )

    # 3. Effective rank heatmap
    print("\n[3/5] Effective rank heatmap...")
    plot_effective_rank_heatmap(
        checkpoint_dir=checkpoint_dir,
        output_path=os.path.join(output_dir, "effective_rank_heatmap.png"),
    )

    # 4. Fisher-LoRA overlap
    if overlap_results:
        print("\n[4/5] Fisher-LoRA overlap...")
        plot_fisher_lora_overlap(
            overlap_results=overlap_results,
            output_path=os.path.join(output_dir, "fisher_lora_overlap.png"),
        )
    else:
        print("\n[4/5] Skipping Fisher-LoRA overlap (no overlap_results provided)")

    # 5. Loss landscape
    if model is not None and eval_loader is not None:
        print("\n[5/5] Loss landscape (this will take a few minutes)...")
        plot_loss_landscape(
            model=model,
            eval_loader=eval_loader,
            device=device,
            dtype=dtype,
            output_path=os.path.join(output_dir, "loss_landscape.png"),
        )
    else:
        print("\n[5/5] Skipping loss landscape (no model provided)")

    # 6. Vocabulary fingerprint
    if os.path.exists(eval_results_path):
        print("\n[6/6] Vocabulary fingerprint...")
        plot_vocabulary_fingerprint(
            eval_results_path=eval_results_path,
            output_path=os.path.join(output_dir, "vocab_fingerprint.png"),
        )

    print(f"\nAll plots saved to {output_dir}/")
    print("Files:")
    for f in sorted(os.listdir(output_dir)):
        if f.endswith(".png"):
            size = os.path.getsize(os.path.join(output_dir, f)) / 1024
            print(f"  {f} ({size:.0f} KB)")
