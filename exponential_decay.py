"""
Exponential Decay Model — with curve fitting
=============================================
Models the decay of a quantity over time using:

    N(t) = N0 * exp(-lambda_ * t)

Supports:
  - Fitting N0 and lambda_ from observed (t, y) data via least squares
  - Predicting N(t) for any future time
  - Plotting fitted curve overlaid on data points
  - Summary statistics (R², RMSE, half-life, milestone table)
"""

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.optimize import curve_fit
from scipy.stats import pearsonr


# ── Dataset ───────────────────────────────────────────────────────────────────

DATA_T = np.array([0, 1, 2, 3, 4], dtype=float)
DATA_Y = np.array([100, 90.48, 81.87, 74.08, 67.03], dtype=float)


# ── Core model ────────────────────────────────────────────────────────────────

def decay(t, N0: float, lambda_: float) -> np.ndarray:
    """Return N(t) = N0 * exp(-lambda_ * t)."""
    t = np.asarray(t, dtype=float)
    if lambda_ <= 0:
        raise ValueError("lambda_ must be positive.")
    return N0 * np.exp(-lambda_ * t)


def half_life(lambda_: float) -> float:
    """Return T½ = ln(2) / lambda_."""
    return math.log(2) / lambda_


def time_to_fraction(fraction: float, lambda_: float) -> float:
    """Return the time at which N(t)/N0 == fraction."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1).")
    return -math.log(fraction) / lambda_


# ── Curve fitting ─────────────────────────────────────────────────────────────

def fit(t_data: np.ndarray, y_data: np.ndarray) -> dict:
    """Fit N0 and lambda_ to observed data using nonlinear least squares.

    Returns a dict with keys:
        N0, lambda_, half_life, r_squared, rmse, covariance
    """
    popt, pcov = curve_fit(
        decay,
        t_data,
        y_data,
        p0=[y_data[0], 0.1],        # initial guesses
        bounds=([0, 1e-9], [np.inf, np.inf]),
    )
    N0_fit, lambda_fit = popt

    y_pred = decay(t_data, N0_fit, lambda_fit)
    residuals = y_data - y_pred
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
    r2 = 1 - ss_res / ss_tot
    rmse = math.sqrt(np.mean(residuals ** 2))

    return {
        "N0": N0_fit,
        "lambda_": lambda_fit,
        "half_life": half_life(lambda_fit),
        "r_squared": r2,
        "rmse": rmse,
        "covariance": pcov,
    }


def predict(t, params: dict) -> np.ndarray:
    """Predict N(t) using fitted parameters."""
    return decay(t, params["N0"], params["lambda_"])


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_fit(
    t_data: np.ndarray,
    y_data: np.ndarray,
    params: dict,
    t_max: float = None,
    unit: str = "y",
    time_unit: str = "t",
) -> None:
    """Plot observed data points + fitted decay curve."""

    if t_max is None:
        t_max = t_data[-1] * 2.5

    t_curve = np.linspace(0, t_max, 600)
    y_curve = predict(t_curve, params)

    T_half   = params["half_life"]
    N0       = params["N0"]
    lambda_  = params["lambda_"]
    r2       = params["r_squared"]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0f0f14")
    ax.set_facecolor("#0f0f14")

    # Fitted curve + fill
    ax.plot(t_curve, y_curve, color="#a78bfa", linewidth=2.5,
            label=rf"Fitted: $N_0={N0:.2f},\ \lambda={lambda_:.4f}$  ($R^2={r2:.5f}$)")
    ax.fill_between(t_curve, y_curve, alpha=0.10, color="#a78bfa")

    # Observed data
    ax.scatter(t_data, y_data, color="#f9a8d4", s=60, zorder=6,
               label="Observed data", edgecolors="#be185d", linewidths=0.8)

    # Residual stems
    for ti, yi in zip(t_data, y_data):
        y_hat = predict(ti, params)
        ax.plot([ti, ti], [yi, y_hat], color="#f9a8d4", linewidth=1,
                linestyle=":", alpha=0.6)

    # Half-life markers
    n_lines = int(t_max / T_half)
    for k in range(1, n_lines + 1):
        t_k = k * T_half
        N_k = N0 / (2 ** k)
        if t_k <= t_max:
            ax.axvline(t_k, color="#6ee7b7", linewidth=0.8, linestyle="--", alpha=0.45)
            ax.axhline(N_k, color="#6ee7b7", linewidth=0.8, linestyle="--", alpha=0.45)
            ax.plot(t_k, N_k, "o", color="#6ee7b7", markersize=5, zorder=5)
            ax.annotate(f"T½×{k}", xy=(t_k, N_k),
                        xytext=(t_k + t_max * 0.015, N_k + N0 * 0.025),
                        fontsize=8, color="#6ee7b7", alpha=0.85)

    # Style
    ax.set_xlabel(f"Time ({time_unit})", color="#c4b5fd", fontsize=12)
    ax.set_ylabel(f"Value ({unit})", color="#c4b5fd", fontsize=12)
    ax.set_title(
        rf"Exponential Decay Fit   $T_{{1/2}}={T_half:.4f}$ {time_unit}   RMSE={params['rmse']:.4f}",
        color="#ede9fe", fontsize=13, pad=14,
    )
    ax.tick_params(colors="#7c6f9e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#3b3553")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.2f}"))
    ax.legend(facecolor="#1a1a2e", edgecolor="#3b3553", labelcolor="#c4b5fd", fontsize=10)

    plt.tight_layout()
    plt.savefig("exponential_decay_plot.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved → exponential_decay_plot.png")


# ── Summary ───────────────────────────────────────────────────────────────────

def summary(
    t_data: np.ndarray,
    y_data: np.ndarray,
    params: dict,
) -> None:
    N0      = params["N0"]
    lambda_ = params["lambda_"]
    T_half  = params["half_life"]

    print(f"\n{'─'*48}")
    print(f"  Fitted Parameters")
    print(f"{'─'*48}")
    print(f"  N0          : {N0:.6f}")
    print(f"  λ           : {lambda_:.6f}")
    print(f"  Half-life   : {T_half:.6f}")
    print(f"  R²          : {params['r_squared']:.8f}")
    print(f"  RMSE        : {params['rmse']:.6f}")

    print(f"\n  {'t':>6}  {'y_obs':>10}  {'y_pred':>10}  {'residual':>10}")
    print(f"  {'─'*42}")
    for ti, yi in zip(t_data, y_data):
        yp = predict(ti, params)
        print(f"  {ti:>6.1f}  {yi:>10.4f}  {yp:>10.4f}  {yi-yp:>+10.6f}")

    print(f"\n  Milestone predictions:")
    print(f"  {'Fraction':>10}  {'Time':>10}  {'N(t)':>10}")
    print(f"  {'─'*34}")
    for f in [0.75, 0.5, 0.25, 0.10]:
        t_f = time_to_fraction(f, lambda_)
        print(f"  {f*100:>9.0f}%  {t_f:>10.4f}  {N0*f:>10.4f}")
    print(f"{'─'*48}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Fit the model to data
    params = fit(DATA_T, DATA_Y)

    # 2. Print summary
    summary(DATA_T, DATA_Y, params)

    # 3. Predict a new value
    t_new = 10.0
    print(f"  Prediction at t={t_new}: {predict(t_new, params):.4f}\n")

    # 4. Plot
    plot_fit(DATA_T, DATA_Y, params, t_max=25, unit="y", time_unit="t")
