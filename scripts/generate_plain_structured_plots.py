"""Generate plain-vs-structured utility comparison plots.

This script reads:
  - results/utility_results_gemma3_12b_plain.csv
  - results/utility_results_gemma3_12b_structured.csv

and writes a full comparison plot set into a target directory
(default: plots/).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath


MODE_ORDER = ["plain", "structured"]
MODE_COLORS = {
    "plain": "#2a9d8f",
    "structured": "#e76f51",
}
MODE_MARKERS = {
    "plain": "o",
    "structured": "s",
}
PREFIX_COLORS = {
    "anil": "#264653",
    "bilgehan": "#2a9d8f",
    "bugra": "#e9c46a",
    "erkam": "#f4a261",
    "perhat": "#e76f51",
}
METRICS = ["u_embed", "u_bert", "u_rouge", "u_judge", "u_final"]
SUMMARY_METRICS = METRICS + ["UPR"]


def normalize_prefix(value: str) -> str:
    return "perhat" if value == "new" else value


def prefix_from_case_id(case_id: str) -> str:
    return normalize_prefix(str(case_id).split("-")[0])


def load_mode_df(path: Path, mode: str, tau: float) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    numeric_cols = METRICS + ["raw_answer_chars", "san_answer_chars"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["mode"] = mode
    df["prefix"] = df["case_id"].map(prefix_from_case_id)
    df["preserved_at_tau"] = df["u_final"] >= tau
    df["compression_ratio"] = df["san_answer_chars"] / df["raw_answer_chars"]
    return df


def load_privacy_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["case_id"] = df["input_id"].astype(str)
    numeric_cols = [
        "semantic_distance",
        "d_anchor",
        "anchor_overshoot",
        "keyphrase_perplexity",
        "d_norm",
        "ppl_norm",
        "privacy_score_geometric",
        "privacy_score_harmonic",
        "privacy_score",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["prefix"] = df["case_id"].map(prefix_from_case_id)
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("mode")
        .agg(
            mean_u_embed=("u_embed", "mean"),
            mean_u_bert=("u_bert", "mean"),
            mean_u_rouge=("u_rouge", "mean"),
            mean_u_judge=("u_judge", "mean"),
            mean_u_final=("u_final", "mean"),
            UPR=("preserved_at_tau", "mean"),
        )
        .reset_index()
    )
    grouped["mode"] = pd.Categorical(grouped["mode"], MODE_ORDER, ordered=True)
    return grouped.sort_values("mode").reset_index(drop=True)


def build_prefix_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["prefix", "mode"])
        .agg(
            mean_u_embed=("u_embed", "mean"),
            mean_u_bert=("u_bert", "mean"),
            mean_u_rouge=("u_rouge", "mean"),
            mean_u_judge=("u_judge", "mean"),
            mean_u_final=("u_final", "mean"),
            UPR=("preserved_at_tau", "mean"),
        )
        .reset_index()
    )
    grouped["mode"] = pd.Categorical(grouped["mode"], MODE_ORDER, ordered=True)
    return grouped.sort_values(["prefix", "mode"]).reset_index(drop=True)


def build_merged(plain_df: pd.DataFrame, structured_df: pd.DataFrame, tau: float) -> pd.DataFrame:
    plain = plain_df.drop(columns=["mode", "preserved_at_tau"]).copy()
    structured = structured_df.drop(columns=["mode", "preserved_at_tau"]).copy()
    merged = plain.merge(structured, on="case_id", suffixes=("_plain", "_structured"))
    merged["prefix"] = merged["case_id"].map(prefix_from_case_id)
    merged["plain_pass"] = merged["u_final_plain"] >= tau
    merged["structured_pass"] = merged["u_final_structured"] >= tau
    merged["delta_u_final"] = merged["u_final_plain"] - merged["u_final_structured"]
    return merged.sort_values("case_id").reset_index(drop=True)


def build_privacy_mode_summary(df_priv: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df_priv.groupby("mode")
        .agg(
            mean_privacy_score=("privacy_score", "mean"),
            mean_privacy_score_geometric=("privacy_score_geometric", "mean"),
            mean_privacy_score_harmonic=("privacy_score_harmonic", "mean"),
            mean_semantic_distance=("semantic_distance", "mean"),
            mean_d_anchor=("d_anchor", "mean"),
            mean_keyphrase_perplexity=("keyphrase_perplexity", "mean"),
            corr_privacy_u_final=("privacy_score", lambda s: s.corr(df_priv.loc[s.index, "u_final"])),
            corr_privacy_u_judge=("privacy_score", lambda s: s.corr(df_priv.loc[s.index, "u_judge"])),
            corr_semantic_distance_u_final=("semantic_distance", lambda s: s.corr(df_priv.loc[s.index, "u_final"])),
            corr_d_anchor_u_final=("d_anchor", lambda s: s.corr(df_priv.loc[s.index, "u_final"])),
            corr_perplexity_u_final=("keyphrase_perplexity", lambda s: s.corr(df_priv.loc[s.index, "u_final"])),
        )
        .reset_index()
    )
    grouped["mode"] = pd.Categorical(grouped["mode"], MODE_ORDER, ordered=True)
    return grouped.sort_values("mode").reset_index(drop=True)


def save_figure(fig: plt.Figure, out: Path) -> None:
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_metric_means(summary: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["U_embed", "U_bert", "U_rouge", "U_judge", "U_final", "UPR"]
    cols = [
        "mean_u_embed",
        "mean_u_bert",
        "mean_u_rouge",
        "mean_u_judge",
        "mean_u_final",
        "UPR",
    ]
    x = np.arange(len(cols))
    width = 0.35
    for idx, mode in enumerate(MODE_ORDER):
        row = summary[summary["mode"] == mode].iloc[0]
        ax.bar(
            x + (idx - 0.5) * width,
            [row[c] for c in cols],
            width=width,
            label=mode,
            color=MODE_COLORS[mode],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Mean Utility Metrics: Plain vs Structured")
    ax.legend()
    save_figure(fig, out)


def plot_ufinal_distribution(df: pd.DataFrame, tau: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bins = np.linspace(0, 1, 21)
    for mode in MODE_ORDER:
        sub = df[df["mode"] == mode]
        ax.hist(
            sub["u_final"],
            bins=bins,
            alpha=0.55,
            label=mode,
            color=MODE_COLORS[mode],
            edgecolor="white",
        )
    ax.axvline(tau, color="black", linestyle="--", linewidth=1.2, label=f"tau={tau}")
    ax.set_xlabel("U_final")
    ax.set_ylabel("cases")
    ax.set_title("U_final Distribution: Plain vs Structured")
    ax.legend()
    save_figure(fig, out)


def plot_case_scatter(merged: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for prefix, sub in merged.groupby("prefix"):
        ax.scatter(
            sub["u_final_structured"],
            sub["u_final_plain"],
            label=prefix,
            alpha=0.8,
            s=28,
            color=PREFIX_COLORS.get(prefix),
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("U_final (structured)")
    ax.set_ylabel("U_final (plain)")
    ax.set_title("Case-Level U_final: Plain vs Structured")
    ax.legend(title="prefix", fontsize=8)
    save_figure(fig, out)


def plot_prefix_grouped(prefix_summary: pd.DataFrame, col: str, title: str, ylabel: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    prefixes = sorted(prefix_summary["prefix"].unique())
    x = np.arange(len(prefixes))
    width = 0.35
    for idx, mode in enumerate(MODE_ORDER):
        sub = (
            prefix_summary[prefix_summary["mode"] == mode]
            .set_index("prefix")
            .reindex(prefixes)
        )
        ax.bar(
            x + (idx - 0.5) * width,
            sub[col],
            width=width,
            label=mode,
            color=MODE_COLORS[mode],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(prefixes)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    save_figure(fig, out)


def plot_prefix_heatmap(prefix_summary: pd.DataFrame, out: Path) -> None:
    ordered = prefix_summary.copy()
    ordered["row_label"] = ordered["mode"].astype(str) + ":" + ordered["prefix"]
    ordered = ordered.sort_values(["prefix", "mode"])
    cols = [
        "mean_u_embed",
        "mean_u_bert",
        "mean_u_rouge",
        "mean_u_judge",
        "mean_u_final",
        "UPR",
    ]
    mat = ordered[cols].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5.6))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels(ordered["row_label"])
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(["U_embed", "U_bert", "U_rouge", "U_judge", "U_final", "UPR"])
    ax.set_title("Per-Prefix Metric Heatmap")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, out)


def plot_transition_matrix(merged: pd.DataFrame, out: Path) -> None:
    counts = np.array([
        [
            int((merged["plain_pass"] & merged["structured_pass"]).sum()),
            int((merged["plain_pass"] & ~merged["structured_pass"]).sum()),
        ],
        [
            int((~merged["plain_pass"] & merged["structured_pass"]).sum()),
            int((~merged["plain_pass"] & ~merged["structured_pass"]).sum()),
        ],
    ])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(counts, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Structured pass", "Structured fail"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Plain pass", "Plain fail"])
    ax.set_title("Pass/Fail Transition Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, out)


def _add_flow(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0_top: float,
    y0_bottom: float,
    y1_top: float,
    y1_bottom: float,
    color: str,
) -> None:
    xm0 = x0 + 0.18
    xm1 = x1 - 0.18
    verts = [
        (x0, y0_top),
        (xm0, y0_top),
        (xm1, y1_top),
        (x1, y1_top),
        (x1, y1_bottom),
        (xm1, y1_bottom),
        (xm0, y0_bottom),
        (x0, y0_bottom),
        (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.45)
    ax.add_patch(patch)


def plot_transition_sankey(merged: pd.DataFrame, out: Path) -> None:
    tt = int((merged["plain_pass"] & merged["structured_pass"]).sum())
    tf = int((merged["plain_pass"] & ~merged["structured_pass"]).sum())
    ft = int((~merged["plain_pass"] & merged["structured_pass"]).sum())
    ff = int((~merged["plain_pass"] & ~merged["structured_pass"]).sum())
    total = len(merged)
    gap = 0.08
    usable = 1.0 - gap
    scale = usable / total

    left_pass = (tt + tf) * scale
    left_fail = (ft + ff) * scale
    right_pass = (tt + ft) * scale
    right_fail = (tf + ff) * scale

    left_pass_top = 1.0
    left_pass_bottom = left_pass_top - left_pass
    left_fail_top = left_pass_bottom - gap
    left_fail_bottom = left_fail_top - left_fail

    right_pass_top = 1.0
    right_pass_bottom = right_pass_top - right_pass
    right_fail_top = right_pass_bottom - gap
    right_fail_bottom = right_fail_top - right_fail

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    left_x0, left_x1 = 0.08, 0.18
    right_x0, right_x1 = 0.82, 0.92

    ax.add_patch(Rectangle((left_x0, left_pass_bottom), left_x1 - left_x0, left_pass, color="#66c2a5"))
    ax.add_patch(Rectangle((left_x0, left_fail_bottom), left_x1 - left_x0, left_fail, color="#fc8d62"))
    ax.add_patch(Rectangle((right_x0, right_pass_bottom), right_x1 - right_x0, right_pass, color="#66c2a5"))
    ax.add_patch(Rectangle((right_x0, right_fail_bottom), right_x1 - right_x0, right_fail, color="#fc8d62"))

    left_pass_cursor = left_pass_top
    left_fail_cursor = left_fail_top
    right_pass_cursor = right_pass_top
    right_fail_cursor = right_fail_top

    flows = [
        ("pass→pass", tt, "#4daf4a", "plain_pass", "structured_pass"),
        ("pass→fail", tf, "#e41a1c", "plain_pass", "structured_fail"),
        ("fail→pass", ft, "#377eb8", "plain_fail", "structured_pass"),
        ("fail→fail", ff, "#984ea3", "plain_fail", "structured_fail"),
    ]

    for _, count, color, src, dst in flows:
        height = count * scale
        if count == 0:
            continue
        if src == "plain_pass":
            y0_top = left_pass_cursor
            y0_bottom = y0_top - height
            left_pass_cursor = y0_bottom
        else:
            y0_top = left_fail_cursor
            y0_bottom = y0_top - height
            left_fail_cursor = y0_bottom

        if dst == "structured_pass":
            y1_top = right_pass_cursor
            y1_bottom = y1_top - height
            right_pass_cursor = y1_bottom
        else:
            y1_top = right_fail_cursor
            y1_bottom = y1_top - height
            right_fail_cursor = y1_bottom

        _add_flow(ax, left_x1, right_x0, y0_top, y0_bottom, y1_top, y1_bottom, color)

    ax.text(left_x0 - 0.02, (left_pass_top + left_pass_bottom) / 2, f"Plain pass\n{tt + tf}", ha="right", va="center")
    ax.text(left_x0 - 0.02, (left_fail_top + left_fail_bottom) / 2, f"Plain fail\n{ft + ff}", ha="right", va="center")
    ax.text(right_x1 + 0.02, (right_pass_top + right_pass_bottom) / 2, f"Structured pass\n{tt + ft}", ha="left", va="center")
    ax.text(right_x1 + 0.02, (right_fail_top + right_fail_bottom) / 2, f"Structured fail\n{tf + ff}", ha="left", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.axis("off")
    ax.set_title("Pass/Fail Sankey: Plain vs Structured")
    save_figure(fig, out)


def plot_dumbbell(merged: pd.DataFrame, out: Path) -> None:
    ordered = merged.sort_values("delta_u_final").reset_index(drop=True)
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(8.5, 14))
    for idx, row in ordered.iterrows():
        ax.plot(
            [row["u_final_structured"], row["u_final_plain"]],
            [idx, idx],
            color="#b0b0b0",
            linewidth=0.8,
            zorder=1,
        )
    ax.scatter(ordered["u_final_structured"], y, color=MODE_COLORS["structured"], s=10, label="structured", zorder=2)
    ax.scatter(ordered["u_final_plain"], y, color=MODE_COLORS["plain"], s=10, label="plain", zorder=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("U_final")
    ax.set_ylabel("cases (sorted by plain - structured)")
    ax.set_title("Per-Case U_final Dumbbell Plot")
    ax.legend(loc="lower right")
    save_figure(fig, out)


def plot_tau_sensitivity(plain_df: pd.DataFrame, structured_df: pd.DataFrame, tau: float, out: Path) -> None:
    taus = np.arange(0.50, 0.91, 0.05)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for df, mode in [(plain_df, "plain"), (structured_df, "structured")]:
        uprs = [(df["u_final"] >= t).mean() * 100 for t in taus]
        ax.plot(
            taus,
            uprs,
            marker="o",
            linewidth=2,
            color=MODE_COLORS[mode],
            label=mode,
        )
    ax.axvline(tau, color="black", linestyle="--", linewidth=1.1, label=f"tau={tau}")
    ax.set_ylim(0, 105)
    ax.set_xlabel("tau")
    ax.set_ylabel("UPR (%)")
    ax.set_title("Tau Sensitivity: Plain vs Structured")
    ax.set_xticks(taus)
    ax.legend()
    save_figure(fig, out)


def plot_metric_scatter(df: pd.DataFrame, x_col: str, y_col: str, title: str, x_label: str, y_label: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=False, sharey=False)
    for ax, mode in zip(axes, MODE_ORDER):
        sub = df[df["mode"] == mode]
        ax.scatter(sub[x_col], sub[y_col], alpha=0.7, s=22, color=MODE_COLORS[mode])
        ax.set_title(mode)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
    fig.suptitle(title)
    save_figure(fig, out)


def plot_boxplot_by_prefix(df: pd.DataFrame, out: Path) -> None:
    prefixes = sorted(df["prefix"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.32
    positions_plain = np.arange(len(prefixes)) - width / 2
    positions_struct = np.arange(len(prefixes)) + width / 2

    plain_data = [df[(df["prefix"] == prefix) & (df["mode"] == "plain")]["u_final"] for prefix in prefixes]
    struct_data = [df[(df["prefix"] == prefix) & (df["mode"] == "structured")]["u_final"] for prefix in prefixes]

    bp_plain = ax.boxplot(plain_data, positions=positions_plain, widths=0.28, patch_artist=True)
    bp_struct = ax.boxplot(struct_data, positions=positions_struct, widths=0.28, patch_artist=True)

    for patch in bp_plain["boxes"]:
        patch.set_facecolor(MODE_COLORS["plain"])
        patch.set_alpha(0.7)
    for patch in bp_struct["boxes"]:
        patch.set_facecolor(MODE_COLORS["structured"])
        patch.set_alpha(0.7)

    ax.set_xticks(np.arange(len(prefixes)))
    ax.set_xticklabels(prefixes)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("U_final")
    ax.set_title("U_final Boxplot by Prefix")
    ax.legend(
        handles=[
            Line2D([0], [0], color=MODE_COLORS["plain"], lw=6, label="plain"),
            Line2D([0], [0], color=MODE_COLORS["structured"], lw=6, label="structured"),
        ],
        loc="lower right",
    )
    save_figure(fig, out)


def plot_violin_by_prefix(df: pd.DataFrame, out: Path) -> None:
    prefixes = sorted(df["prefix"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.32
    positions_plain = np.arange(len(prefixes)) - width / 2
    positions_struct = np.arange(len(prefixes)) + width / 2

    plain_data = [df[(df["prefix"] == prefix) & (df["mode"] == "plain")]["u_final"] for prefix in prefixes]
    struct_data = [df[(df["prefix"] == prefix) & (df["mode"] == "structured")]["u_final"] for prefix in prefixes]

    vp_plain = ax.violinplot(plain_data, positions=positions_plain, widths=0.28, showmeans=True, showextrema=False)
    vp_struct = ax.violinplot(struct_data, positions=positions_struct, widths=0.28, showmeans=True, showextrema=False)

    for body in vp_plain["bodies"]:
        body.set_facecolor(MODE_COLORS["plain"])
        body.set_alpha(0.6)
    for body in vp_struct["bodies"]:
        body.set_facecolor(MODE_COLORS["structured"])
        body.set_alpha(0.6)
    vp_plain["cmeans"].set_color(MODE_COLORS["plain"])
    vp_struct["cmeans"].set_color(MODE_COLORS["structured"])

    ax.set_xticks(np.arange(len(prefixes)))
    ax.set_xticklabels(prefixes)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("U_final")
    ax.set_title("U_final Violin Plot by Prefix")
    ax.legend(
        handles=[
            Line2D([0], [0], color=MODE_COLORS["plain"], lw=6, label="plain"),
            Line2D([0], [0], color=MODE_COLORS["structured"], lw=6, label="structured"),
        ],
        loc="lower right",
    )
    save_figure(fig, out)


def plot_radar(summary: pd.DataFrame, out: Path) -> None:
    cols = [
        "mean_u_embed",
        "mean_u_bert",
        "mean_u_rouge",
        "mean_u_judge",
        "mean_u_final",
        "UPR",
    ]
    labels = ["U_embed", "U_bert", "U_rouge", "U_judge", "U_final", "UPR"]
    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(6.8, 6.8))
    ax = fig.add_subplot(111, polar=True)
    for mode in MODE_ORDER:
        row = summary[summary["mode"] == mode].iloc[0]
        values = [row[c] for c in cols]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=mode, color=MODE_COLORS[mode])
        ax.fill(angles, values, alpha=0.15, color=MODE_COLORS[mode])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_title("Radar Chart of Mean Metrics")
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    save_figure(fig, out)


def plot_privacy_vs_metric(df_priv: pd.DataFrame, y_col: str, title: str, y_label: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=False)
    for ax, mode in zip(axes, MODE_ORDER):
        sub = df_priv[df_priv["mode"] == mode]
        ax.scatter(
            sub["privacy_score"],
            sub[y_col],
            alpha=0.72,
            s=22,
            color=MODE_COLORS[mode],
        )
        corr = sub["privacy_score"].corr(sub[y_col])
        fit = np.polyfit(sub["privacy_score"], sub[y_col], 1)
        xs = np.linspace(sub["privacy_score"].min(), sub["privacy_score"].max(), 100)
        ys = fit[0] * xs + fit[1]
        ax.plot(xs, ys, color="black", linewidth=1.4, linestyle="--")
        ax.set_title(f"{mode} (r={corr:.2f})")
        ax.set_xlabel("privacy_score")
        ax.set_ylabel(y_label)
    fig.suptitle(title)
    save_figure(fig, out)


def plot_privacy_component_vs_metric(
    df_priv: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
    out: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=False, sharey=False)
    for ax, mode in zip(axes, MODE_ORDER):
        sub = df_priv[df_priv["mode"] == mode]
        ax.scatter(sub[x_col], sub[y_col], alpha=0.72, s=22, color=MODE_COLORS[mode])
        corr = sub[x_col].corr(sub[y_col])
        ax.set_title(f"{mode} (r={corr:.2f})")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
    fig.suptitle(title)
    save_figure(fig, out)


def plot_prefix_privacy_utility_tradeoff(df_priv: pd.DataFrame, out: Path) -> None:
    grouped = (
        df_priv.groupby(["prefix", "mode"])
        .agg(
            mean_privacy_score=("privacy_score", "mean"),
            mean_u_final=("u_final", "mean"),
        )
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for mode in MODE_ORDER:
        sub = grouped[grouped["mode"] == mode]
        ax.scatter(
            sub["mean_privacy_score"],
            sub["mean_u_final"],
            s=80,
            color=MODE_COLORS[mode],
            marker=MODE_MARKERS[mode],
            label=mode,
            alpha=0.9,
        )
        for _, row in sub.iterrows():
            ax.text(
                row["mean_privacy_score"] + 0.4,
                row["mean_u_final"] + 0.004,
                row["prefix"],
                fontsize=8,
            )
    ax.set_xlabel("mean privacy_score")
    ax.set_ylabel("mean U_final")
    ax.set_title("Per-Prefix Privacy–Utility Tradeoff")
    ax.legend()
    save_figure(fig, out)


def plot_privacy_vs_delta_u_final(merged: pd.DataFrame, privacy_df: pd.DataFrame, out: Path) -> None:
    sub = merged.merge(
        privacy_df[["case_id", "privacy_score"]],
        on="case_id",
        how="inner",
    )
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    for prefix, group in sub.groupby("prefix"):
        ax.scatter(
            group["privacy_score"],
            group["delta_u_final"],
            alpha=0.78,
            s=26,
            label=prefix,
            color=PREFIX_COLORS.get(prefix),
        )
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("privacy_score")
    ax.set_ylabel("plain - structured U_final")
    ax.set_title("Privacy vs U_final Gap Between Modes")
    ax.legend(title="prefix", fontsize=8)
    save_figure(fig, out)


def plot_privacy_by_preserved_status(df_priv: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    for ax, mode in zip(axes, MODE_ORDER):
        sub = df_priv[df_priv["mode"] == mode].copy()
        labels = ["failed", "preserved"]
        data = [
            sub.loc[~sub["preserved_at_tau"], "privacy_score"],
            sub.loc[sub["preserved_at_tau"], "privacy_score"],
        ]
        bp = ax.boxplot(data, patch_artist=True, tick_labels=labels)
        for patch, color in zip(bp["boxes"], ["#bdbdbd", MODE_COLORS[mode]]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(mode)
        ax.set_ylabel("privacy_score")
    fig.suptitle("Privacy Score by Utility Preservation Status")
    save_figure(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", default="results/utility_results_gemma3_12b_plain.csv")
    ap.add_argument("--structured", default="results/utility_results_gemma3_12b_structured.csv")
    ap.add_argument("--privacy", default="results/results_privacy_all_sanitized_20260427_010409.csv")
    ap.add_argument("--out-dir", default="plots")
    ap.add_argument("--tau", type=float, default=0.70)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plain_df = load_mode_df(Path(args.plain), "plain", args.tau)
    structured_df = load_mode_df(Path(args.structured), "structured", args.tau)
    df = pd.concat([plain_df, structured_df], ignore_index=True)
    privacy_df = load_privacy_df(Path(args.privacy))
    df_priv = df.merge(
        privacy_df[
            [
                "case_id",
                "semantic_distance",
                "d_anchor",
                "anchor_overshoot",
                "keyphrase_perplexity",
                "d_norm",
                "ppl_norm",
                "privacy_score_geometric",
                "privacy_score_harmonic",
                "privacy_score",
            ]
        ],
        on="case_id",
        how="inner",
    )
    summary = build_summary(df)
    prefix_summary = build_prefix_summary(df)
    privacy_mode_summary = build_privacy_mode_summary(df_priv)
    merged = build_merged(plain_df, structured_df, args.tau)

    plot_grouped_metric_means(summary, out_dir / "01_grouped_metric_means.png")
    plot_ufinal_distribution(df, args.tau, out_dir / "02_ufinal_distribution.png")
    plot_case_scatter(merged, out_dir / "03_case_scatter_u_final_plain_vs_structured.png")
    plot_prefix_grouped(
        prefix_summary,
        "mean_u_final",
        "Mean U_final by Prefix",
        "mean U_final",
        out_dir / "04_prefix_mean_u_final.png",
    )
    plot_prefix_grouped(
        prefix_summary,
        "UPR",
        "UPR by Prefix",
        "UPR",
        out_dir / "05_prefix_upr.png",
    )
    plot_prefix_heatmap(prefix_summary, out_dir / "06_prefix_metric_heatmap.png")
    plot_transition_matrix(merged, out_dir / "07_preserved_transition_matrix.png")
    plot_transition_sankey(merged, out_dir / "08_preserved_transition_sankey.png")
    plot_dumbbell(merged, out_dir / "09_u_final_dumbbell.png")
    plot_tau_sensitivity(plain_df, structured_df, args.tau, out_dir / "10_tau_sensitivity.png")

    plot_metric_scatter(
        df,
        "u_judge",
        "u_final",
        "U_judge vs U_final",
        "u_judge",
        "u_final",
        out_dir / "11_scatter_u_judge_vs_u_final.png",
    )
    plot_metric_scatter(
        df,
        "u_embed",
        "u_final",
        "U_embed vs U_final",
        "u_embed",
        "u_final",
        out_dir / "12_scatter_u_embed_vs_u_final.png",
    )
    plot_metric_scatter(
        df,
        "u_bert",
        "u_final",
        "U_bert vs U_final",
        "u_bert",
        "u_final",
        out_dir / "13_scatter_u_bert_vs_u_final.png",
    )
    plot_metric_scatter(
        df,
        "u_rouge",
        "u_final",
        "U_rouge vs U_final",
        "u_rouge",
        "u_final",
        out_dir / "14_scatter_u_rouge_vs_u_final.png",
    )
    plot_metric_scatter(
        df,
        "san_answer_chars",
        "u_final",
        "Sanitized Answer Length vs U_final",
        "san_answer_chars",
        "u_final",
        out_dir / "15_scatter_san_answer_chars_vs_u_final.png",
    )
    plot_metric_scatter(
        df,
        "raw_answer_chars",
        "u_final",
        "Raw Answer Length vs U_final",
        "raw_answer_chars",
        "u_final",
        out_dir / "16_scatter_raw_answer_chars_vs_u_final.png",
    )
    plot_metric_scatter(
        df,
        "compression_ratio",
        "u_judge",
        "Compression Ratio vs U_judge",
        "san/raw char ratio",
        "u_judge",
        out_dir / "17_scatter_compression_ratio_vs_u_judge.png",
    )
    plot_metric_scatter(
        df,
        "compression_ratio",
        "u_rouge",
        "Compression Ratio vs U_rouge",
        "san/raw char ratio",
        "u_rouge",
        out_dir / "18_scatter_compression_ratio_vs_u_rouge.png",
    )
    plot_boxplot_by_prefix(df, out_dir / "19_boxplot_u_final_by_prefix.png")
    plot_violin_by_prefix(df, out_dir / "20_violin_u_final_by_prefix.png")
    plot_radar(summary, out_dir / "21_radar_mean_metrics.png")
    plot_privacy_vs_metric(
        df_priv,
        "u_final",
        "Privacy Score vs U_final",
        "u_final",
        out_dir / "22_scatter_privacy_vs_u_final.png",
    )
    plot_privacy_vs_metric(
        df_priv,
        "u_judge",
        "Privacy Score vs U_judge",
        "u_judge",
        out_dir / "23_scatter_privacy_vs_u_judge.png",
    )
    plot_prefix_privacy_utility_tradeoff(df_priv, out_dir / "24_prefix_privacy_utility_tradeoff.png")
    plot_privacy_vs_delta_u_final(merged, privacy_df, out_dir / "25_scatter_privacy_vs_delta_u_final.png")
    plot_privacy_component_vs_metric(
        df_priv,
        "semantic_distance",
        "u_final",
        "Semantic Distance vs U_final",
        "semantic_distance",
        "u_final",
        out_dir / "26_scatter_semantic_distance_vs_u_final.png",
    )
    plot_privacy_component_vs_metric(
        df_priv,
        "d_anchor",
        "u_final",
        "Anchor Distance vs U_final",
        "d_anchor",
        "u_final",
        out_dir / "27_scatter_d_anchor_vs_u_final.png",
    )
    plot_privacy_component_vs_metric(
        df_priv,
        "keyphrase_perplexity",
        "u_final",
        "Keyphrase Perplexity vs U_final",
        "keyphrase_perplexity",
        "u_final",
        out_dir / "28_scatter_keyphrase_perplexity_vs_u_final.png",
    )
    plot_privacy_by_preserved_status(df_priv, out_dir / "29_boxplot_privacy_by_preserved_status.png")

    summary.to_csv(out_dir / "summary_by_mode.csv", index=False)
    prefix_summary.to_csv(out_dir / "summary_by_prefix.csv", index=False)
    privacy_mode_summary.to_csv(out_dir / "summary_privacy_utility_by_mode.csv", index=False)
    df_priv.to_csv(out_dir / "merged_privacy_utility_by_case.csv", index=False)
    print(f"[ok] wrote plots to {out_dir}/")


if __name__ == "__main__":
    main()
