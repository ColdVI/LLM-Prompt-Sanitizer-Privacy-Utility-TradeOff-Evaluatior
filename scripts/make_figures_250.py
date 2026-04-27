"""Generate the report figures for the 250-case evaluation.

Reads the three CSVs in `results/` and `data/` and produces six PNGs
in `results/figs_250/` (also copied to `report/`):

1. fig_component_means_250.png      bar chart of mean per metric (free-form)
2. fig_ufinal_hist_250.png          U_final histogram with tau line (free-form)
3. fig_privacy_hist_250.png         privacy_score histogram with band lines
4. fig_tradeoff_scatter_250.png     privacy vs U_final scatter (250 dots)
5. fig_ablation_bars_250.png        free-form vs structured grouped bars
6. fig_tau_sensitivity_250.png      UPR vs tau curve, both modes overlaid

All UPR sweeps are computed from the cached u_final values — no pipeline
rerun is needed.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COMPONENTS = ["u_embed", "u_bert", "u_rouge", "u_judge", "u_final"]
COMPONENT_LABELS = [
    r"$U_{\mathrm{embed}}$",
    r"$U_{\mathrm{bert}}$",
    r"$U_{\mathrm{rouge}}$",
    r"$U_{\mathrm{judge}}$",
    r"$U_{\mathrm{final}}$",
]


def load_utility(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_privacy(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                out[r["input_id"]] = float(r["privacy_score"])
            except (KeyError, ValueError):
                continue
    return out


def col_stats(rows: list[dict], col: str) -> tuple[float, float]:
    values = [float(r[col]) for r in rows]
    return statistics.mean(values), statistics.pstdev(values)


# ---- Figure 1: component means with error bars ----------------------

def plot_component_means(rows: list[dict], out: Path, title: str) -> None:
    means, stds = zip(*(col_stats(rows, c) for c in COMPONENTS))
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(COMPONENTS))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#222222"]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors,
                  edgecolor="black", linewidth=0.6, alpha=0.85)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025,
                f"{m:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(COMPONENT_LABELS)
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.set_ylim(0, 1.10)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---- Figure 2: U_final histogram with tau line ----------------------

def plot_ufinal_hist(rows: list[dict], tau: float, out: Path,
                     title: str = "Distribution of $U_\\mathrm{final}$ (free-form)") -> None:
    finals = [float(r["u_final"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.hist(finals, bins=25, range=(0.0, 1.0), color="#4C72B0",
            edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axvline(tau, color="#C44E52", linestyle="--", linewidth=1.5,
               label=fr"$\tau = {tau}$")
    n_above = sum(1 for v in finals if v >= tau)
    ax.text(tau + 0.01, ax.get_ylim()[1] * 0.92,
            f"UPR = {n_above/len(finals)*100:.1f}%  ({n_above}/{len(finals)})",
            color="#C44E52", fontsize=10)
    ax.set_xlabel(r"$U_{\mathrm{final}}$")
    ax.set_ylabel("# cases")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---- Figure 3: privacy histogram with band lines --------------------

def plot_privacy_hist(privacy: dict[str, float], out: Path) -> None:
    scores = list(privacy.values())
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.hist(scores, bins=25, range=(0, 100), color="#55A868",
            edgecolor="black", linewidth=0.5, alpha=0.85)
    for v, lab, color in [(50, "weak", "#C44E52"),
                          (60, "moderate", "#DD8452"),
                          (80, "strong", "#2E7D32")]:
        ax.axvline(v, color=color, linestyle="--", linewidth=1.2, alpha=0.7,
                   label=f"{lab} ($\\geq {v}$)")
    n_strong = sum(1 for s in scores if s >= 80)
    n_mod = sum(1 for s in scores if 60 <= s < 80)
    n_weak = sum(1 for s in scores if s < 50)
    n_total = len(scores)
    ax.set_xlabel(r"$\mathrm{Privacy}_{\mathrm{final}}$ (0--100)")
    ax.set_ylabel("# cases")
    ax.set_title(f"Privacy score distribution ($N={n_total}$, "
                 f"$\\bar x={statistics.mean(scores):.1f}$, "
                 f"$\\sigma={statistics.pstdev(scores):.1f}$)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.text(0.99, 0.01,
             f"$\\geq 80$: {n_strong}    $\\in[60,80)$: {n_mod}    "
             f"$<50$: {n_weak}",
             ha="right", va="bottom", fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---- Figure 4: privacy vs utility scatter ---------------------------

def plot_tradeoff_scatter(rows: list[dict], privacy: dict[str, float],
                          tau: float, out: Path) -> None:
    xs, ys = [], []
    for r in rows:
        cid = r["case_id"]
        if cid in privacy:
            xs.append(privacy[cid])
            ys.append(float(r["u_final"]))
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(xs, ys, c="#4C72B0", alpha=0.55, edgecolor="black",
               linewidth=0.3, s=28)
    ax.axhline(tau, color="#C44E52", linestyle="--", linewidth=1.2,
               label=fr"$\tau = {tau}$")
    ax.axvline(60, color="#DD8452", linestyle="--", linewidth=1.2,
               label="privacy = 60")
    ax.set_xlabel(r"$\mathrm{Privacy}_{\mathrm{final}}$ (higher = more IP protection)")
    ax.set_ylabel(r"$U_{\mathrm{final}}$ (higher = utility preserved)")
    ax.set_title(f"Privacy--utility join, $N = {len(xs)}$ cases")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower right")
    ax.grid(linestyle=":", alpha=0.5)
    # Annotate the four quadrants
    annotations = [
        (15, 0.95, "low priv. / high util.\n(weak rewrite)"),
        (90, 0.95, "high priv. / high util.\n(Pareto sweet spot)"),
        (15, 0.43, "low priv. / low util.\n(rare)"),
        (90, 0.55, "high priv. / low util.\n(over-rewritten)"),
    ]
    for x, y, label in annotations:
        ax.annotate(label, (x, y), ha="center", va="center", fontsize=8,
                    color="dimgray", alpha=0.7)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---- Figure 5: ablation grouped bars --------------------------------

def plot_ablation_bars(plain_rows: list[dict], struct_rows: list[dict],
                       out: Path) -> None:
    plain_means = [col_stats(plain_rows, c)[0] for c in COMPONENTS]
    struct_means = [col_stats(struct_rows, c)[0] for c in COMPONENTS]
    x = np.arange(len(COMPONENTS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    b1 = ax.bar(x - w/2, plain_means, w, label="Free-form",
                color="#4C72B0", edgecolor="black", linewidth=0.6, alpha=0.9)
    b2 = ax.bar(x + w/2, struct_means, w, label="Structured",
                color="#DD8452", edgecolor="black", linewidth=0.6, alpha=0.9)
    for bars, vals in [(b1, plain_means), (b2, struct_means)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(COMPONENT_LABELS)
    ax.set_ylabel("mean score")
    ax.set_title("Free-form vs. structured target output (same 250 cases)")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---- Figure 6: tau sensitivity (both modes) -------------------------

def plot_tau_sensitivity(plain_rows: list[dict], struct_rows: list[dict],
                         out: Path) -> None:
    taus = np.arange(0.50, 0.96, 0.025)

    def upr(rows: list[dict], t: float) -> float:
        finals = [float(r["u_final"]) for r in rows]
        return sum(1 for v in finals if v >= t) / len(finals) * 100

    plain_upr = [upr(plain_rows, t) for t in taus]
    struct_upr = [upr(struct_rows, t) for t in taus]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(taus, plain_upr, color="#4C72B0", marker="o", markersize=4,
            linewidth=2, label="Free-form")
    ax.plot(taus, struct_upr, color="#DD8452", marker="s", markersize=4,
            linewidth=2, label="Structured")
    ax.axvline(0.70, color="black", linestyle="--", linewidth=1.0, alpha=0.7,
               label=r"$\tau = 0.70$ (chosen)")
    ax.set_xlabel(r"Threshold $\tau$")
    ax.set_ylabel("UPR (%)")
    ax.set_title("UPR vs. threshold (free-form vs. structured)")
    ax.set_xlim(0.50, 0.95)
    ax.set_ylim(-2, 102)
    ax.legend(loc="upper right")
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---- main -----------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain",
                    default="results/utility_results_gemma3_12b_plain.csv")
    ap.add_argument("--structured",
                    default="results/utility_results_gemma3_12b_structured.csv")
    ap.add_argument("--privacy",
                    default="results/results_privacy_all_sanitized_20260427_010409.csv")
    ap.add_argument("--out-dir", default="results/figs_250")
    ap.add_argument("--report-dir", default="report")
    ap.add_argument("--tau", type=float, default=0.70)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir)

    plain_rows = load_utility(Path(args.plain))
    struct_rows = load_utility(Path(args.structured))
    privacy = load_privacy(Path(args.privacy))
    print(f"loaded: plain={len(plain_rows)}  structured={len(struct_rows)}  "
          f"privacy={len(privacy)}")

    figures = [
        ("fig_component_means_250.png",
         lambda p: plot_component_means(plain_rows, p,
            "Component means, free-form ($N=250$)")),
        ("fig_ufinal_hist_250.png",
         lambda p: plot_ufinal_hist(plain_rows, args.tau, p)),
        ("fig_privacy_hist_250.png",
         lambda p: plot_privacy_hist(privacy, p)),
        ("fig_tradeoff_scatter_250.png",
         lambda p: plot_tradeoff_scatter(plain_rows, privacy, args.tau, p)),
        ("fig_ablation_bars_250.png",
         lambda p: plot_ablation_bars(plain_rows, struct_rows, p)),
        ("fig_tau_sensitivity_250.png",
         lambda p: plot_tau_sensitivity(plain_rows, struct_rows, p)),
    ]

    for name, fn in figures:
        out_path = out_dir / name
        fn(out_path)
        # Copy to report/ for LaTeX include
        if report_dir.exists():
            (report_dir / name).write_bytes(out_path.read_bytes())
        print(f"  [ok] {name}")

    print(f"\n[done] figures in {out_dir}/ and {report_dir}/")


if __name__ == "__main__":
    main()
