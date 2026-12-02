"""Fit every synthetic dataset with funfit and compare with the true parameters."""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"  # one thread per process; parallelism is across datasets

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from funfit import fit_stretched_exponential

DATA = Path(r"C:\Users\abdel\Desktop\funfit_trial\data\raw_data")
OUT = Path(r"C:\Users\abdel\Desktop\funfit_trial\data\results")
PER_PAGE = 12      # 3 x 4 panels
PLOT_SAMPLE = None   # datasets drawn on the per-dataset pages (None = all)


def true_curve(t, g):
    """Noise-free curve actually used to generate the data."""
    return (g.amplitude * ((1 - g.w2) * np.exp(-(t / g.timescale) ** g.stretching)
                           + g.w2 * np.exp(-(t / g.tau2) ** g.beta2))
            + g.artifact * g.amplitude * np.exp(-t / (5 * g.t_min)) + g.baseline)


def fit_one(t, y):
    try:
        res = fit_stretched_exponential(t, y)
        return (res.parameter_values["timescale"], res.parameter_values["stretching"],
                np.asarray(res.predicted, dtype=float))
    except Exception as exc:
        print(f"  fit failed: {exc}")
        return np.nan, np.nan, np.full_like(y, np.nan)


def load_and_fit(file):
    d = pd.read_csv(DATA / file)
    t, y = d["time"].to_numpy(), d["correlation"].to_numpy()
    return (t, y, *fit_one(t, y))


def run_fits(truth):
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(load_and_fit, truth["file"], chunksize=8))
    rows, curves = [], {}
    for r, (t, y, tau, beta, pred) in zip(truth.itertuples(), out):
        curves[r.file] = (t, y, pred)
        rows.append(dict(
            file=r.file, case=r.case,
            tau_true=r.timescale, tau_fit=tau, tau_err_pct=100 * (tau / r.timescale - 1),
            beta_true=r.stretching, beta_fit=beta, beta_diff=beta - r.stretching,
        ))
    return pd.DataFrame(rows), curves


def param_table(r):
    return (f"{'':5}{'true':>10}{'fit':>10}{'diff':>9}\n"
            f"{'tau':5}{r.tau_true:10.3e}{r.tau_fit:10.3e}{r.tau_err_pct:+8.1f}%\n"
            f"{'beta':5}{r.beta_true:10.3f}{r.beta_fit:10.3f}{r.beta_diff:+9.3f}")


def plot_pages(truth, res, curves):
    t_by = truth.set_index("file")
    if PLOT_SAMPLE and len(res) > PLOT_SAMPLE:
        res = res.sample(PLOT_SAMPLE, random_state=0).sort_index()
    for p, start in enumerate(range(0, len(res), PER_PAGE)):
        fig, axes = plt.subplots(3, 4, figsize=(22, 13))
        for ax, r in zip(axes.flat, res.iloc[start:start + PER_PAGE].itertuples()):
            t, y, pred = curves[r.file]
            ax.semilogx(t[::3], y[::3], ".", ms=2, color="0.65", label="data")
            ax.semilogx(t, true_curve(t, t_by.loc[r.file]), "k-", lw=1.5, label="true")
            ax.semilogx(t, pred, "r--", lw=1.5, label="fit")
            ax.axhline(0, color="b", lw=0.5, alpha=0.5)
            ax.set_title(f"{r.file[:-4]}  (N={len(t)})", fontsize=9)
            ax.text(0.02, 0.03, param_table(r), transform=ax.transAxes, fontsize=7,
                    family="monospace", va="bottom",
                    bbox=dict(fc="white", ec="0.7", alpha=0.85))
        axes.flat[0].legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(OUT / f"fits_page_{p + 1:02d}.png", dpi=100)
        plt.close(fig)


def case_summary(res):
    g = res.groupby("case", sort=False)
    return pd.DataFrame({
        "n": g.size(),
        "failed": g["tau_fit"].apply(lambda s: s.isna().sum()),
        "tau_med_abs_err_%": g["tau_err_pct"].apply(lambda s: s.abs().median()),
        "tau_p90_abs_err_%": g["tau_err_pct"].apply(lambda s: s.abs().quantile(0.9)),
        "beta_med_abs_diff": g["beta_diff"].apply(lambda s: s.abs().median()),
        "beta_p90_abs_diff": g["beta_diff"].apply(lambda s: s.abs().quantile(0.9)),
        "beta_bias": g["beta_diff"].mean(),
    }).round(3)


def plot_summary(res, summary):
    ok = res.dropna(subset=["tau_fit"])
    cases = list(res["case"].unique())
    colors = dict(zip(cases, plt.cm.tab20(np.linspace(0, 1, len(cases)))))

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for case, d in ok.groupby("case"):
        axes[0, 0].loglog(d.tau_true, d.tau_fit, "o", color=colors[case], label=case)
        axes[0, 1].plot(d.beta_true, d.beta_fit, "o", color=colors[case])
    lo, hi = ok.tau_true.min(), ok.tau_true.max()
    axes[0, 0].plot([lo, hi], [lo, hi], "k--", lw=1)
    axes[0, 0].set(xlabel="tau true", ylabel="tau fit", title="Timescale")
    axes[0, 1].plot([0, 2.1], [0, 2.1], "k--", lw=1)
    axes[0, 1].set(xlabel="beta true", ylabel="beta fit", title="Stretching")
    axes[0, 0].legend(fontsize=8)

    for ax, col, title in ((axes[1, 0], "tau_err_pct", "tau error (%)"),
                           (axes[1, 1], "beta_diff", "beta fit - true")):
        ax.boxplot([ok.loc[ok.case == c, col] for c in cases])
        ax.set_xticks(range(1, len(cases) + 1), cases)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=40)
    axes[1, 0].set_yscale("symlog", linthresh=10)
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 0.5 * len(summary) + 1.5))
    ax.axis("off")
    tab = ax.table(cellText=summary.reset_index().values,
                   colLabels=["case", *summary.columns], loc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.5)
    fig.savefig(OUT / "summary_table.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    truth = pd.read_csv(DATA / "truth.csv")
    res, curves = run_fits(truth)
    res.to_csv(OUT / "comparison.csv", index=False)
    summary = case_summary(res)
    summary.to_csv(OUT / "summary_by_case.csv")
    plot_pages(truth, res, curves)
    plot_summary(res, summary)
    print(summary.to_string())


if __name__ == "__main__":
    main()
