#!/usr/bin/env bash
# Regenerates every number and figure cited in the reports, in dependency order.
set -euo pipefail
cd "$(dirname "$0")"

python model_pipeline/eda_report.py    # the EDA: every test and figure
python model_pipeline/bakeoff.py       # 47 candidates, ranked by repeated 5x5 CV
python model_pipeline/intervals.py     # the interval rule the error shape allows
python model_pipeline/final_model.py   # fit, evaluate, calibrate the band, ship
python model_pipeline/explain.py       # coefficients, permutation, SHAP
python model_pipeline/errors.py        # the error budget and failure modes
