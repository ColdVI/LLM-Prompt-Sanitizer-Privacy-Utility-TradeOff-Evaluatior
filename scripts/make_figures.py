"""Generate report figures from utility (and optionally privacy) CSVs.

Produces:
  results/fig_component_means.png      per-metric mean bar chart per sanitizer
  results/fig_upr_by_sanitizer.png     UPR bar chart per sanitizer
  results/fig_ufinal_hist.png          U_final distribution overlay
  results/fig_tau_sensitivity.png      UPR vs tau line chart per sanitizer
  results/fig_tradeoff_scatter.png     privacy_final vs u_final scatter
                                       (only if privacy CSV provided)
  results/summary.csv                  aggregated per-sanitizer stats
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_SANITIZERS = ["identity", "garbage", "realistic", "local_llm", "manual_curated"]


def load_utility_csvs(results_dir: Path, sanitizers: list[str]) -> pd.DataFrame:
    frames = []
    for s in sanitizers:
        path = results_dir / f"utility_results_{s}.csv"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        df = pd.read_csv(path)
        df["sanitizer"] = s
        frames.append(df)
    if not frames:
        raise SystemExit(f"No utility CSVs found in {results_dir}")
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    df = df.copy()
    df["preserved_at_tau"] = df["u_final"] >= tau
    grouped = df.groupby("sanitizer").agg(
        N=("case_id", "count"),
        mean_u_embed=("u_embed", "mean"),
        mean_u_bert=("u_bert", "mean"),
        mean_u_rouge=("u_rouge", "mean"),
        mean_u_final=("u_final", "mean"),
        std_u_final=("u_final", "std"),
        UPR=("preserved_at_tau", "mean"),
    ).round(4)
    grouped["tau"] = tau
    return grouped.reset_index()


def plot_component_means(summary: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    metrics = ["mean_u_embed", "mean_u_bert", "mean_u_rouge", "mean_u_final"]
    labels = ["U_embed", "U_bert", "U_rouge", "U_final"]
    x = range(len(summary))
    width = 0.2
    for i, (m, lab) in enumerate(zip(metrics, labels)):
        ax.bar([xi + i * width for xi in x], summary[m], width=width, label=lab)
    ax.set_xticks([xi + 1.5 * width for xi in x])
    ax.set_xticklabels(summary["sanitizer"])
    ax.set_ylabel("score (0-1)")
    ax.set_title("Utility component means by sanitizer")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_upr(summary: pd.DataFrame, tau: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(summary["sanitizer"], summary["UPR"] * 100)
    ax.set_ylabel(f"UPR (%) — fraction with U_final ≥ {tau}")
    ax.set_title("Utility Preservation Rate by sanitizer")
    ax.set_ylim(0, 105)
    for i, v in enumerate(summary["UPR"]):
        ax.text(i, v * 100 + 2, f"{v*100:.0f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_ufinal_hist(df: pd.DataFrame, tau: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, sub in df.groupby("sanitizer"):
        ax.hist(sub["u_final"], bins=20, alpha=0.5, label=s, range=(0, 1))
    ax.axvline(tau, color="black", linestyle="--", label=f"tau={tau}")
    ax.set_xlabel("U_final")
    ax.set_ylabel("cases")
    ax.set_title("U_final distribution across sanitizers")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_tau_sensitivity(df: pd.DataFrame, out: Path) -> None:
    """Line chart: UPR vs tau for each sanitizer, excluding garbage (always 0)."""
    taus = [round(t, 2) for t in [i / 100 for i in range(50, 96, 5)]]
    sanitizers = [s for s in df["sanitizer"].unique() if s != "garbage"]
    colors = {
        "identity": "tab:green",
        "realistic": "tab:blue",
        "local_llm": "tab:orange",
        "manual_curated": "tab:red",
    }
    markers = {
        "identity": "o",
        "realistic": "s",
        "local_llm": "^",
        "manual_curated": "D",
    }

    fig, ax = plt.subplots(figsize=(7, 4))
    for san in sanitizers:
        sub = df[df["sanitizer"] == san]
        uprs = [(sub["u_final"] >= t).mean() * 100 for t in taus]
        ax.plot(taus, uprs,
                label=san,
                color=colors.get(san, None),
                marker=markers.get(san, "o"),
                linewidth=2, markersize=5)

    ax.axvline(0.80, color="black", linestyle="--", linewidth=1, label=r"$\tau=0.80$ (chosen)")
    ax.set_xlabel(r"Threshold $\tau$")
    ax.set_ylabel("UPR (%)")
    ax.set_title(r"Utility Preservation Rate vs. threshold $\tau$")
    ax.set_ylim(-5, 105)
    ax.set_xticks(taus)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_tradeoff(util_df: pd.DataFrame, privacy_csv: Path, out: Path) -> None:
    priv = pd.read_csv(privacy_csv)
    if "privacy_final" not in priv.columns or "case_id" not in priv.columns:
        raise SystemExit("Privacy CSV must have columns: case_id, privacy_final")
    merged = util_df.merge(priv, on="case_id", how="inner")
    fig, ax = plt.subplots(figsize=(6, 5))
    for s, sub in merged.groupby("sanitizer"):
        ax.scatter(sub["privacy_final"], sub["u_final"], label=s, alpha=0.7)
    ax.set_xlabel("privacy_final (higher = more IP protection)")
    ax.set_ylabel("U_final (higher = utility preserved)")
    ax.set_title("Privacy–Utility trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results",
                    help="Directory containing utility_results_*.csv")
    ap.add_argument("--sanitizers", nargs="+", default=DEFAULT_SANITIZERS)
    ap.add_argument("--tau", type=float, default=0.80)
    ap.add_argument("--privacy-csv", default=None,
                    help="Optional CSV from Bugra's module (case_id, privacy_final)")
    args = ap.parse_args()

    rd = Path(args.results_dir)
    rd.mkdir(parents=True, exist_ok=True)

    df = load_utility_csvs(rd, args.sanitizers)
    summary = summarize(df, tau=args.tau)
    summary.to_csv(rd / "summary.csv", index=False)
    print(summary.to_string(index=False))

    plot_component_means(summary, rd / "fig_component_means.png")
    plot_upr(summary, args.tau, rd / "fig_upr_by_sanitizer.png")
    plot_ufinal_hist(df, args.tau, rd / "fig_ufinal_hist.png")
    plot_tau_sensitivity(df, rd / "fig_tau_sensitivity.png")

    if args.privacy_csv and os.path.exists(args.privacy_csv):
        plot_tradeoff(df, Path(args.privacy_csv), rd / "fig_tradeoff_scatter.png")
        print(f"[ok] tradeoff scatter written (using {args.privacy_csv})")
    else:
        print("[info] no privacy CSV provided — skipping tradeoff scatter")

    print(f"[ok] figures and summary written to {rd}/")


if __name__ == "__main__":
    main()
