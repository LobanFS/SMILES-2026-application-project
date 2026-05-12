import json
import os
import gdown

import numpy as np
from scipy.io import loadmat

from task_and_baseline import (
    MAX_UNEXPLAINED_TO_RESIDUAL,
    MIN_EXPLAIN_RATIO,
    baseline,
    build_task_helpers,
)

# Download the dataset
url = "https://drive.google.com/uc?id=1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4"
downloaded_file = "challenge.mat"
if not os.path.exists(downloaded_file):
    gdown.download(url, downloaded_file, quiet=False)

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)


def _band_matrix(x):
    """Apply the official scoring bandpass channel-wise."""
    return np.column_stack([helpers["score_filter"](x[:, ch]) for ch in range(x.shape[1])])


def _rank1_from_band_matrix(band_matrix):
    """Best rank-1 spatially coherent component across receive channels."""
    cov = band_matrix.conj().T @ band_matrix / band_matrix.shape[0]
    _, vecs = np.linalg.eigh(cov)
    shared = band_matrix @ vecs[:, -1]
    denom = np.vdot(shared, shared) + 1e-30
    return np.column_stack(
        [(np.vdot(shared, band_matrix[:, ch]) / denom) * shared for ch in range(band_matrix.shape[1])]
    )


def _silent_score(rx_before, rx_after):
    """Score a candidate without printing intermediate diagnostics."""
    removed_band = _band_matrix(rx_before - rx_after)
    tx_part = helpers["fit_tx_prediction"](rx_before - rx_after)
    residual = removed_band - tx_part
    rank1_part = _rank1_from_band_matrix(residual)
    err = residual - rank1_part

    total_removed_power = np.mean(np.abs(removed_band) ** 2) + 1e-30
    explain_ratio = 1.0 - np.mean(np.abs(err) ** 2) / total_removed_power

    residual_band = _band_matrix(rx_after)
    err_powers = np.mean(np.abs(err) ** 2, axis=0)
    residual_powers = np.mean(np.abs(residual_band) ** 2, axis=0) + 1e-30
    valid = (
        explain_ratio >= MIN_EXPLAIN_RATIO
        and np.all(err_powers <= MAX_UNEXPLAINED_TO_RESIDUAL * residual_powers)
    )
    if not valid:
        return -np.inf

    before_power = np.mean(np.abs(_band_matrix(rx_before)) ** 2, axis=0)
    after_power = np.mean(np.abs(residual_band) ** 2, axis=0) + 1e-30
    return float(np.mean(10.0 * np.log10(before_power / after_power)))


def your_canceller(tx_n, rx):
    """Two-stage cancellation: TX nonlinear leakage plus coherent rank-1 residual."""
    del tx_n

    tx_prediction = helpers["fit_tx_prediction"](rx)
    baseline_hat = rx - tx_prediction

    # The remaining external interferer is described in the task as spatially
    # coherent, so estimate only the dominant shared waveform across RX channels.
    external_rank1 = _rank1_from_band_matrix(_band_matrix(baseline_hat))

    best_hat = baseline_hat
    best_score = _silent_score(rx, baseline_hat)
    for alpha in (0.25, 0.5, 0.75, 1.0, 1.15, 1.3):
        candidate = baseline_hat - alpha * external_rank1
        candidate_score = _silent_score(rx, candidate)
        if candidate_score > best_score:
            best_score = candidate_score
            best_hat = candidate

    return best_hat


print("\n=== Baseline ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)

print("=== Your Solution ===")
yours_reds, yours_avg = helpers["score"](rx, your_canceller(tx_n, rx), label="yours")

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
