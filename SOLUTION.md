# SMILES-2026 Signal Interference Cancellation Solution

## Reproducibility

The solution is implemented in `applicant_solution.py`. From a clean checkout, run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python applicant_solution.py
```

The script downloads `challenge.mat` on the first run, computes the provided baseline, runs the final canceller, and writes `results.json`.

The result produced in my run was:

```json
{
  "baseline": {
    "per_channel_db": [
      3.9773294290777956,
      4.863418319586817,
      3.485512067382908,
      3.7449751197082164
    ],
    "average_db": 4.017808733938934
  },
  "yours": {
    "per_channel_db": [
      7.555583692854025,
      6.722881665001053,
      8.200501718862022,
      5.560495650700215
    ],
    "average_db": 7.009865681854329
  }
}
```

Small numerical differences can occur across BLAS/SciPy versions, but the pipeline is deterministic.

## Final Approach

The final method uses a two-stage interference model aligned with the official scoring logic.

First, I reuse the official TX-driven nonlinear regression through `helpers["fit_tx_prediction"]`. This stage estimates the structured self-interference that can be explained by nonlinear products of the transmitted channels and short lags. Keeping this stage close to the scorer's own model reduces the risk that the removed component fails the explainability check.

Second, I estimate the external interference that remains after TX cancellation. The task statement says this component is spatially coherent across the four receive channels, so I filter the TX-cancelled residual in the scoring band and extract its dominant rank-1 component. This gives one shared complex waveform with per-channel complex gains.

The final candidate is:

```text
rx_hat = rx - tx_prediction - alpha * external_rank1
```

The code evaluates a small deterministic set of conservative `alpha` values and keeps the best candidate that passes a silent copy of the official validity logic. If the rank-1 stage ever becomes invalid or worsens the metric, the method falls back to the TX-only baseline.

## What Helped Most

The largest improvement came from modelling the non-TX external interferer as a rank-1 spatial component. The baseline removes only the TX-driven leakage and reaches about `4.02 dB`. Adding the coherent residual stage raises the average reduction to about `7.01 dB` while preserving validity.

## Experiments And Failed Attempts

I considered three project options before implementing this one:

- `SMILES-2026-ZO-Limited-Resnet`: reproducible, but the validation cycle is slower and strong results require fragile hyperparameter tuning under a small black-box optimization budget.
- `SMILES-2026-Hallucination-Detection`: interesting and topical, but depends on running a 0.5B language model and has a small labelled set, making the result more sensitive to environment and split choices.
- `SMILES-2026-Signal`: selected because it has a clear deterministic entry point, a transparent metric, and a solution path that can be matched directly to the scorer's assumptions.

Within the Signal task, I avoided generic denoising or subtracting arbitrary residual energy. Those approaches could lower band power locally but would not necessarily be explainable as TX leakage plus one rank-1 external component, causing the official scorer to mark the solution invalid.

I also kept the rank-1 subtraction conservative. Larger subtraction factors can reduce residual power on some channels but may violate the unexplained-to-residual guard used by the scorer. The implemented alpha search chooses only among candidates that remain valid.
