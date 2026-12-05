"""Render the paper's quantitative figures from current experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .io import write_csv

BLUE, ORANGE, GRAY, GREEN = "#0072B2", "#D55E00", "#6B7280", "#00815E"
GEOMETRY_LAYERS = (8, 16, 23)
FIGURE_5_SIZE = (2.65, 2.05)


def save(fig, output: Path, name: str, *, tight: bool = True) -> None:
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight" if tight else None, pad_inches=0.04)
    plt.close(fig)


def lineplot(ax, data, group, x, y, labels) -> None:
    for (key, label), color in zip(labels.items(), (BLUE, ORANGE, GRAY)):
        rows = data[data[group].eq(key)].sort_values(x)
        ax.plot(rows[x], rows[y], color=color, marker="o", markersize=3, label=label)
    ax.axhline(0, color=GRAY, linewidth=0.6)
    ax.set_xlabel("Layer")
    ax.legend(frameon=False, fontsize=7)


def draw_geometry(data: Path, output: Path) -> None:
    colors = {"relation-following": BLUE, "overrepair": ORANGE, "other structural errors": GRAY}
    labels = {"relation-following": "Correct structural", "overrepair": "Overrepair failures",
              "other structural errors": "Other structural errors"}
    points = pd.read_csv(data / "figA_map_magnet_geometry_points.csv")
    centers = pd.read_csv(data / "figA_map_magnet_geometry_centroids.csv")
    write_csv(output / "fig5_geometry_points.csv", points)
    write_csv(output / "fig5_geometry_centroids.csv", centers)
    panels = zip(GEOMETRY_LAYERS, "abc", ("retrieval", "binding", "expression"))
    coordinates = pd.concat([points[["cos_bind", "cos_attr"]], centers[["cos_bind", "cos_attr"]]])
    limit = max(0.45, float(coordinates.abs().max().max()) + 0.03)
    bounds = [-limit, limit]
    for panel, (layer, letter, phase) in enumerate(panels):
        fig, ax = plt.subplots(figsize=FIGURE_5_SIZE)
        fig.subplots_adjust(left=0.195, right=0.978, bottom=0.19, top=0.86)
        ax.fill_between(bounds, bounds, limit, color="#FFF3E6", zorder=0)
        ax.fill_between(bounds, -limit, bounds, color="#EDF5FA", zorder=0)
        ax.plot(bounds, bounds, linestyle="--", color="#9AA4B2", linewidth=0.75)
        ax.text(0.04, 0.96, "Magnet side", transform=ax.transAxes, va="top", fontsize=6.2, color="#84523C")
        ax.text(0.96, 0.04, "Map side", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.2, color="#486477")
        ax.grid(color="#D8DCE2", linestyle=":", linewidth=0.55)
        ax.set_axisbelow(True)
        for state, color in colors.items():
            sample = points[points["layer"].eq(layer) & points["plot_group"].eq(state)]
            center = centers[centers["layer"].eq(layer) & centers["plot_group"].eq(state)].iloc[0]
            ax.scatter(sample["cos_bind"], sample["cos_attr"], s=11, color=color, alpha=0.35,
                       linewidth=0, zorder=2)
            if panel:
                previous_layer = GEOMETRY_LAYERS[panel - 1]
                previous = centers[centers["layer"].eq(previous_layer) & centers["plot_group"].eq(state)].iloc[0]
                ax.annotate("", (center["cos_bind"], center["cos_attr"]), (previous["cos_bind"], previous["cos_attr"]),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2}, zorder=3)
                ax.scatter(previous["cos_bind"], previous["cos_attr"], s=18, marker="D",
                           facecolors="white", edgecolors=color, linewidth=0.65, zorder=3)
                if state == "overrepair":
                    x, y = center[["cos_bind", "cos_attr"]]
                    ax.vlines(x, x, y, color=ORANGE, linewidth=1.15, zorder=3.2)
                    cap = 0.012 * limit
                    ax.hlines(x, x - cap, x + cap, color=ORANGE, linewidth=1.15, zorder=3.2)
                    ax.annotate(f"{y - x:+.2f}", (x, (x + y) / 2), xytext=(-4.5, 0),
                                textcoords="offset points", ha="right", va="center",
                                color=ORANGE, fontsize=7.8, fontweight="bold", zorder=5,
                                bbox={"facecolor": "#FFF3E6", "edgecolor": "none", "pad": 0.8})
            ax.scatter(center["cos_bind"], center["cos_attr"], s=42, marker="D", color=color,
                       edgecolors="white", linewidth=0.55, label=labels[state], zorder=4)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="Cosine to map", ylabel="Cosine to magnet")
        ax.set_title(f"{phase.capitalize()} · L{layer}", fontsize=9, fontweight="bold")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.tick_params(labelsize=7.1, length=2.5, pad=2)
        if panel == 1:
            ax.legend(frameon=False, loc="upper right", fontsize=5.8, labelspacing=0.3, markerscale=0.66,
                      borderaxespad=0.65, handlelength=0.8, handletextpad=0.35)
        save(fig, output, f"fig5{letter}_geom_{phase}", tight=False)


def draw_expression(patch: pd.DataFrame, dla: pd.DataFrame, output: Path) -> None:
    fig = plt.figure(figsize=(6.2, 2.85))
    heat_ax = fig.add_axes((0.21, 0.20, 0.35, 0.68))
    color_ax = fig.add_axes((0.575, 0.20, 0.018, 0.68))
    dla_ax = fig.add_axes((0.69, 0.20, 0.29, 0.68))

    patch = patch.set_index("token_group")
    token_labels = {
        "subject": "Subject",
        "first_hop_relation": "1st-hop rel.",
        "second_hop_relation": "2nd-hop rel.",
        "answer_prefix": "Answer prefix",
        "prompt_instruction": "Prompt context",
    }
    limit = np.nanmax(np.abs(patch.to_numpy()))
    heatmap = heat_ax.imshow(patch.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    heat_ax.set_xticks(range(len(patch.columns)), patch.columns)
    heat_ax.set_yticks(range(len(patch.index)), patch.index.map(token_labels))
    heat_ax.set_xlabel("Layer", labelpad=2)
    heat_ax.set_title("(i) Token patching", loc="left", fontsize=10, fontweight="bold", pad=6)
    heat_ax.set_xticks(np.arange(len(patch.columns) + 1) - 0.5, minor=True)
    heat_ax.set_yticks(np.arange(len(patch.index) + 1) - 0.5, minor=True)
    heat_ax.grid(which="minor", color="#CBD5E1", linewidth=0.45, alpha=0.35)
    heat_ax.tick_params(which="minor", length=0)
    heat_ax.axvline(patch.columns.get_loc("20") - 0.5, color="#64748B", linewidth=0.75)
    cbar = fig.colorbar(heatmap, cax=color_ax, ticks=MaxNLocator(nbins=5, symmetric=True))
    color_ax.set_title("Rest.", fontsize=7.5, fontweight="bold", pad=2)
    cbar.ax.tick_params(labelsize=7, length=2, pad=2)

    for state, label, color, marker in (
        ("correct_structural", "Correct structural", BLUE, "o"),
        ("overrepair_failure", "Overrepair", ORANGE, "s"),
    ):
        points = dla[dla["state"].eq(state)].sort_values("layer")
        dla_ax.plot(points["layer"], points["gold_minus_attr_dla"], color=color, marker=marker,
                    markeredgecolor="white", markeredgewidth=0.35, markersize=4.5, linewidth=1.8, label=label)
    dla_ax.axhline(0, color=GRAY, linewidth=0.8)
    dla_ax.set_xticks([16, 20, 23, 27])
    dla_ax.set_xlabel("Layer", labelpad=2)
    dla_ax.set_title("(ii) Expression DLA", loc="left", fontsize=10, fontweight="bold", pad=6)
    dla_ax.grid(color="#CBD5E1", linewidth=0.55, alpha=0.35)
    dla_ax.set_axisbelow(True)
    for spine in ("left", "bottom"):
        dla_ax.spines[spine].set_color("#CBD5E1")
    dla_ax.legend(loc="lower left", frameon=False, fontsize=7, handlelength=1.15)
    save(fig, output, "fig4c_expression")


def draw_control_boundary(boundary: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.62, 2.56))
    green, gold = "#009E73", "#E69F00"
    ax.axhspan(-1.2, 0.35, color="#E8F2EE", alpha=0.48, zorder=0)
    ax.axhline(0, color=green, linewidth=0.95, linestyle="--", alpha=0.88, zorder=2)

    story_points = {
        "Full RSD": ("RSD", green, "*", 230, (7, 14)),
        "Always suppress": (r"Always suppress $a^\star$", ORANGE, "o", 88, (7, 3)),
        "Random gate same rate": ("Random same-rate", ORANGE, "o", 82, (7, 2)),
    }
    near_zero = {
        "Gate only": ("Gate only", "s", -0.08, 0.22),
        "Wrong-relation gate": ("Wrong-rel. gate", "o", 0.12, 0.0),
        "Suppress random answer": ("Rand. answer", "^", 0.32, -0.22),
    }
    for row in boundary.to_dict("records"):
        name = row["Variant"]
        x = 100 * row["Overrepair reduction"]
        y = 100 * row["Added Damage"]
        if name in story_points:
            label, color, marker, size, offset = story_points[name]
            is_rsd = name == "Full RSD"
            ax.scatter(x, y, color=color, marker=marker, s=size, edgecolor="white", linewidth=0.85, zorder=5)
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                        fontsize=7.4, va="center", color=green if is_rsd else "#1F2937",
                        fontweight="bold" if is_rsd else "normal", zorder=6)
        elif name in near_zero:
            _, marker, dx, dy = near_zero[name]
            ax.scatter(x + dx, y + dy, color=GRAY, marker=marker, s=50,
                       edgecolor="white", linewidth=0.7, zorder=4)
        elif name == "Residual steering":
            off_scale = not (-0.75 <= x <= 22.2 and -1.2 <= y <= 21.2)
            point = (float(np.clip(x, 0, 21)), float(np.clip(y, 0, 19))) if off_scale else (x, y)
            label = f"Residual steering\noff-scale ({x:.1f}, {y:.1f})" if off_scale else "Residual steering"
            offset = (-92, -1) if point[0] > 11 else (7, 8)
            ax.scatter(*point, color=gold, marker="X", s=92, edgecolor="white", linewidth=0.85, zorder=5)
            ax.annotate(label, point, xytext=offset, textcoords="offset points", fontsize=6.7, va="center",
                        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.82),
                        arrowprops=dict(arrowstyle="->", lw=0.72, color=gold, shrinkA=2, shrinkB=3), zorder=6)

    controls = [
        plt.Line2D([], [], linestyle="none", marker=marker, markerfacecolor=GRAY,
                   markeredgecolor="white", markersize=5, label=label)
        for label, marker, _, _ in near_zero.values()
    ]
    legend = ax.legend(handles=controls, title="Near-zero controls", loc="upper left",
                       bbox_to_anchor=(0.025, 0.66), fontsize=5.7, title_fontsize=5.9, borderaxespad=0,
                       borderpad=0.32, handletextpad=0.42, labelspacing=0.24, framealpha=0.94)
    legend.get_frame().set_edgecolor("#CBD5E1")
    legend.get_frame().set_linewidth(0.55)

    ax.set(xlim=(-0.75, 22.2), ylim=(-1.2, 21.2), xticks=[0, 5, 10, 15, 20], yticks=[0, 5, 10, 15, 20])
    ax.set_xlabel("Overrepair reduction (pp)", fontsize=9.4, labelpad=2)
    ax.set_ylabel("Added damage (pp)", fontsize=9.4, labelpad=2)
    ax.grid(axis="y", linestyle="--", linewidth=0.62, color="#D8DCE2")
    ax.set_axisbelow(True)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#4B5563")
    fig.subplots_adjust(left=0.17, right=0.98, top=0.98, bottom=0.2)
    save(fig, output, "fig6_control_boundary_pareto")


def draw_phase_patching(phase: pd.DataFrame, output: Path) -> None:
    phases = ["Early\nRetrieval", "Middle\nBinding", "Late\nExpression"]
    fig, ax = plt.subplots(figsize=FIGURE_5_SIZE)
    fig.subplots_adjust(left=0.19, right=0.978, bottom=0.20, top=0.86)
    centers = np.arange(len(phases))
    width = 0.23
    values_by_group = phase.pivot(index="Phase", columns="Token group", values="restoration_score").reindex(phases)
    groups = (("Relation", BLUE, -1.6), ("Expression", ORANGE, 1.6), ("Context", "#E69F00", 0))
    for offset, (group, color, label_offset) in zip((-1, 0, 1), groups):
        values = values_by_group[group]
        bars = ax.bar(centers + offset * width, values, width=width, color=color,
                      edgecolor="white", linewidth=0.45, label=group)
        for bar, value in zip(bars, values):
            if value >= 0.12:
                ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(label_offset, 2.6), textcoords="offset points", ha="center",
                            va="bottom", color=color, fontsize=8.0, fontweight="bold")
    ax.set_xticks(centers, phases)
    ax.set_xlim(-0.50, centers[-1] + 0.55)
    ax.set_ylabel("Positive restoration score", labelpad=2.5, fontsize=8.4)
    ax.set_ylim(0, 1.19 * values_by_group.max().max())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.grid(color="#D8DCE2", linewidth=0.55, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#4B5563")
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.025),
              borderaxespad=0, borderpad=0, handlelength=1.2, handletextpad=0.4,
              columnspacing=0.65, fontsize=7.4)
    save(fig, output, "fig5d_phase_token_patching", tight=False)


def draw_mechanism(data: Path, output: Path) -> None:
    promptaug_only = output / "promptaug_only"
    promptaug_only.mkdir(parents=True, exist_ok=True)
    read = lambda name: pd.read_csv(data / f"{name}.csv")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    labels = {"correct_structural": "Correct structural", "overrepair_failure": "Overrepair failures"}

    probes = read("linear_probe_layer_accuracy")
    probe = probes[probes["layer"].eq(8)]
    probe_labels = {
        "attractor_entity": "Repaired-answer\nentity",
        "bridge_or_gold_entity": "First-hop gold\nentity",
        "final_answer_entity": "Final-answer\nentity",
        "relation_chain": "Relation chain",
    }
    probe = probe.set_index("task").reindex(probe_labels).reset_index()
    fig, ax = plt.subplots(figsize=(2.62, 2.14))
    ax.barh(probe["task"].map(probe_labels), probe["accuracy"], color=BLUE)
    for i, (accuracy, chance) in enumerate(zip(probe["accuracy"], probe["chance"])):
        ax.text(accuracy, i, f" {accuracy:.3f}", va="center")
        ax.plot([chance, chance], [i - 0.35, i + 0.35], color="white", linewidth=1.1)
    ax.set(xlim=(0, 1.14), xticks=[0, 0.5, 1], xlabel="Probe accuracy")
    ax.set_title("Retrieval, layer 8", fontsize=9, fontweight="bold")
    save(fig, promptaug_only, "fig4a_probes")

    fig, ax = plt.subplots(figsize=(2.7, 2.0))
    binding = read("fig4b_binding_competition_data")
    lineplot(ax, binding, "state_group", "layer", "mean_delta", labels)
    margins = binding.pivot(index="layer", columns="state_group", values="mean_delta")
    ax.fill_between(margins.index, margins["overrepair_failure"], margins["correct_structural"],
                    where=margins.index >= 16, color="#CEE0EC", alpha=0.65, zorder=0)
    ax.set_title("Binding margin", fontsize=9, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=6.6)
    ax.set_ylabel("Mean map − magnet margin")
    ax.set_xticks(sorted(binding["layer"].unique()))
    for layer, label in zip(ax.get_xticks(), ax.get_xticklabels()):
        if layer in GEOMETRY_LAYERS:
            label.set_fontweight("bold")
    save(fig, promptaug_only, "fig4b_binding")

    draw_expression(read("fig4c_token_patch_heatmap_data"), read("fig4c_expression_dla_data"), promptaug_only)

    draw_geometry(data, promptaug_only)
    draw_phase_patching(read("figB_phase_token_patching_data"), promptaug_only)

    draw_direction_construction(output)
    held = read("figA2_heldout_direction_auc_data")
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for i, (metric, color) in enumerate(zip(["Map", "Magnet", "Margin", "Overrepair"], [BLUE, ORANGE, GREEN, GRAY])):
        ax.bar(np.arange(len(held)) + (i - 1.5) * 0.2, held[metric], width=0.2, color=color, label=metric)
    ax.set_xticks(range(len(held)), held["s"].replace({"Entity": "Anchor\ncluster"}))
    ax.axhline(0.5, color=GRAY, linestyle=":", linewidth=0.6)
    ax.set(ylabel="ROC AUC", ylim=(0, 1.08))
    ax.legend(ncol=2, frameon=False, fontsize=6)
    save(fig, output, "figA2_heldout_directions")

    null = read("figA3_null_direction_controls_data")
    fig, ax = plt.subplots(figsize=(3.4, 2))
    null_labels = {
        "true": "Map–\nMagnet",
        "shuffled_labels": "Shuffled",
        "wrong_chain_direction": "Chain\nonly",
        "same_answer_direction": "Preserv.\ncontrast",
        "language_only_direction": "Lang.\nonly",
        "random_direction_20x_mean": "Random",
    }
    ax.bar(range(len(null)), null["Delta_AUC"], color=[GREEN] + [GRAY] * (len(null) - 1))
    ax.set_xticks(range(len(null)), null["control"].map(null_labels), fontsize=7)
    ax.axhline(0.5, color=GRAY, linestyle=":", linewidth=0.6)
    ax.set(ylabel="Margin AUC", ylim=(0, 1))
    save(fig, output, "figA3_null_controls")


def draw_direction_construction(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 1.4))
    ax.set_axis_off()
    for y, label, contrast, color in (
        (0.72, "Map", "Correct structural − failed structural", BLUE),
        (0.25, "Magnet", "Overrepair − correct structural\nand preservation", ORANGE),
    ):
        ax.text(0.02, y, label, color=color, va="center", weight="bold")
        ax.text(0.27, y, contrast, va="center")
    save(fig, output, "figA1_direction_construction")


def draw_case(read, output: Path) -> None:
    trajectory = read("figA4a_case_map_magnet_trajectory")
    fig, ax = plt.subplots(figsize=(2.65, 2.4))
    styles = {
        "case query": (ORANGE, "Case query", [(2, 4), (-15, -9), (3, 4)]),
        "relation-following reference": (BLUE, "Correct reference", [(8, 0), (2, 3), (4, 4)]),
    }
    for role, rows in trajectory.groupby("role", sort=False):
        color, label, offsets = styles[role]
        rows = rows.sort_values("layer")
        points = list(zip(rows["cos_bind"], rows["cos_attr"]))
        for start, stop in zip(points, points[1:]):
            ax.annotate("", stop, xytext=start,
                        arrowprops=dict(arrowstyle="->", lw=1.5, color=color, shrinkA=1, shrinkB=1))
        ax.scatter(rows["cos_bind"], rows["cos_attr"], s=29, facecolor=color, edgecolor="white",
                   linewidth=0.5, zorder=3, label=label)
        for layer, point, offset in zip(rows["layer"], points, offsets):
            ax.annotate(str(layer), point, xytext=offset, textcoords="offset points", fontsize=7,
                        color=color, fontweight="bold", zorder=4)

    extent = trajectory[["cos_bind", "cos_attr"]].to_numpy()
    lo, hi = extent.min() - 0.055, extent.max() + 0.055
    ax.plot([lo, hi], [lo, hi], color="#9CA4B2", linestyle="--", linewidth=0.9)
    ax.text(lo + 0.015, lo + 0.06, "map = magnet", fontsize=6.5, color=GRAY, rotation=40)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=r"$\cos(h_\ell, v_{\mathrm{map}})$",
           ylabel=r"$\cos(h_\ell, v_{\mathrm{mag}})$")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#D8DCE2", linewidth=0.5, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=6, handlelength=1)
    save(fig, output, "figA4a_case_trajectory")

    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    expressions = read("figA4b_case_expression_dla_data")
    lineplot(ax, expressions, "state", "layer", "gold_minus_attr_dla",
             {"correct_structural": "Correct structural", "overrepair_failure": "Overrepair failures"})
    ax.set_xticks(sorted(expressions["layer"].unique()))
    ax.set_ylabel("Gold − repaired DLA")
    save(fig, output, "figA4b_case_expression")


def draw_parser(parser: pd.DataFrame, output: Path) -> None:
    conditions = {
        "canonical": "Canonical",
        "unseen_wording": "New wording",
        "unicode_spacing": "Unicode / spacing",
        "entity_token_deleted": "Missing entity",
        "relation_token_deleted": "Missing relation",
    }
    positive = parser[parser["condition"].isin(conditions)].pivot(index="condition", columns="parser", values="recall")
    positive = positive.reindex(conditions)
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    y = np.arange(len(positive))
    ax.barh(y - 0.16, 100 * positive["exact_template"], 0.29, color=GRAY, label="Exact template")
    ax.barh(y + 0.16, 100 * positive["conservative_surface"], 0.29, color=BLUE, label="Surface parser")
    ax.set(yticks=y, yticklabels=list(conditions.values()), xlim=(0, 105), xlabel="Trigger recall (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=False, fontsize=6.5)
    save(fig, output, "figA5_surface_parser")
