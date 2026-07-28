"""The bake-off. Every candidate is scored the same way, or not at all — blind.

Candidates live in `model_pipeline/candidates/*.py`. Each module exposes:

    DESIGN     = "hinge"        # one of features.DESIGNS
    CANDIDATES = {"name": estimator, ...}   # sklearn API, already tuned

Scoring uses only the shipped file, two ways:

  repeated CV on the training split (usable rows, incidents dropped — see
      `data.split`) — the ranking. Repeated 5-fold (5×5) so the order is not
      hostage to a single fold assignment, with the featurizer refit inside
      every fold out of habit-forming hygiene (it holds no fitted statistics
      now that nothing is imputed, but refitting keeps that a property of the
      code rather than a promise).
  the held-out test split — the classic held-out number, touched once at the end.

Both are compared against a ceiling *estimated from the data* (the recovered
noise law, `data.blind_ceiling`), never against an external truth. Ranking is by
trimmed CV MAE: errors beyond the incident bound are a separate, unpredictable
population (EDA §7), so leaving them in would grade every model on noise no model
can fit.

    python model_pipeline/bakeoff.py
"""

import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import TARGET, TRIM, blind, blind_ceiling, split  # noqa: E402
from features import Featurizer  # noqa: E402

N_FOLDS = 5
N_REPEATS = 5
CV_SEED = 11


def metrics(y_true, y_pred, tag=""):
    err = np.asarray(y_pred, float) - np.asarray(y_true, float)
    keep = np.abs(err) <= TRIM
    ss = ((y_true - y_true.mean()) ** 2).sum()
    out = {
        f"{tag}mae": float(np.abs(err).mean()),
        f"{tag}rmse": float(np.sqrt((err ** 2).mean())),
        f"{tag}r2": float(1 - (err ** 2).sum() / ss),
        f"{tag}p90": float(np.percentile(np.abs(err), 90)),
    }
    if keep.any():
        yt = np.asarray(y_true, float)[keep]
        out[f"{tag}mae_trim"] = float(np.abs(err[keep]).mean())
        out[f"{tag}r2_trim"] = float(
            1 - (err[keep] ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    return out


def cv_score(est, design, train):
    """Repeated out-of-fold scoring. The featurizer is refit inside every fold
    — it holds no fitted statistics now that nothing is imputed, but refitting
    keeps fold isolation structural rather than assumed. Averaging over
    repeats stabilises the ranking against a lucky fold split."""
    y = train[TARGET].to_numpy(float)
    rkf = RepeatedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=CV_SEED)
    per_rep = []
    oof = np.zeros(len(train))
    counts = np.zeros(len(train))
    for i, (tr_i, va_i) in enumerate(rkf.split(train)):
        a, b = train.iloc[tr_i], train.iloc[va_i]
        f = Featurizer(design).fit(a)
        model = _clone(est)
        model.fit(f.transform(a), f.encode_target(a))
        pred = f.decode_prediction(model.predict(f.transform(b)), b)
        oof[va_i] += pred
        counts[va_i] += 1
        if (i + 1) % N_FOLDS == 0:                    # one full pass = one repeat
            per_rep.append(metrics(y, oof / np.maximum(counts, 1), "cv_"))
            oof[:] = 0
            counts[:] = 0
    agg = {k: float(np.mean([r[k] for r in per_rep])) for k in per_rep[0]}
    agg["cv_mae_trim_sd"] = float(np.std([r["cv_mae_trim"] for r in per_rep]))
    return agg


def _clone(est):
    try:
        from sklearn.base import clone
        return clone(est)
    except Exception:
        import copy
        return copy.deepcopy(est)


def load_candidates():
    """Collect every candidate, and report which modules could not be loaded.

    The boosting families need optional third-party packages. If one is absent
    the run is still useful, but it is no longer the same study — so the caller
    is told, and the results file is not allowed to masquerade as a full one.
    """
    found, skipped = {}, []
    cdir = HERE / "candidates"
    if not cdir.exists():
        return found, skipped
    for path in sorted(cdir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            design = getattr(mod, "DESIGN", "hinge")
            for name, est in getattr(mod, "CANDIDATES", {}).items():
                found[name] = (design, est, path.name)
        except Exception as exc:
            skipped.append((path.name, f"{type(exc).__name__}: {exc}"))
            print(f"  !! {path.name} failed to import")
            traceback.print_exc(limit=2)
    return found, skipped


def main():
    df = blind()
    train, test = split(df)
    cands, skipped = load_candidates()
    print(f"\n{len(cands)} candidates from "
          f"{len(set(v[2] for v in cands.values()))} modules\n")

    ceil = blind_ceiling(train)
    rows = []
    for name, (design, est, src) in cands.items():
        try:
            cv = cv_score(est, design, train)
            f = Featurizer(design).fit(train)
            model = _clone(est)
            model.fit(f.transform(train), f.encode_target(train))
            te = metrics(test[TARGET].to_numpy(float),
                         f.decode_prediction(model.predict(f.transform(test)), test),
                         "test_")
            rows.append({"model": name, "design": design, "src": src, **cv, **te})
            print(f"  {name:34s} cv_mae_trim {cv['cv_mae_trim']:6.3f} "
                  f"±{cv['cv_mae_trim_sd']:.3f}   test_mae_trim "
                  f"{te['test_mae_trim']:6.3f}")
        except Exception as exc:
            # Counts as a partial run for the same reason an import failure
            # does: the published ranking claims to compare every candidate.
            skipped.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  {name:34s} FAILED: {type(exc).__name__}: {exc}")

    if not rows:
        print("\nno candidates scored.")
        return

    res = pd.DataFrame(rows).sort_values("cv_mae_trim").reset_index(drop=True)
    res["over_floor"] = res["cv_mae_trim"] - ceil["mae_floor"]
    res["pct_of_floor"] = 100 * ceil["mae_floor"] / res["cv_mae_trim"]

    # The ceiling depends only on the training data — not on any candidate — so
    # it is refreshed even when optional model families are missing.
    (HERE / "ceiling.json").write_text(json.dumps(ceil, indent=2))
    # A partial run must not overwrite a complete one: the published ranking
    # claims to compare every family, and a file missing the boosted trees
    # would still look like the real thing.
    if skipped:
        out = HERE / "bakeoff_results_partial.csv"
        res.to_csv(out, index=False)
        print(f"\n{'!'*84}")
        print(f"PARTIAL RUN — {len(skipped)} candidate module(s) could not be "
              f"imported, so this\nis not the full bake-off. Wrote {out.name} "
              f"and left bakeoff_results.csv untouched.")
        for name, err in skipped:
            print(f"   skipped {name:24s} {err}")
        print("Install the optional dependencies (lightgbm, xgboost, catboost) "
              "to reproduce\nthe published ranking.")
        print(f"{'!'*84}")
    else:
        res.to_csv(HERE / "bakeoff_results.csv", index=False)

    print(f"\n{'='*84}\nranked by trimmed CV MAE on the {len(train)}-row "
          f"training split (5×5 repeated folds)\n{'='*84}")
    show = ["model", "design", "cv_mae_trim", "cv_mae_trim_sd", "test_mae_trim",
            "over_floor", "pct_of_floor", "cv_r2_trim"]
    print(res[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nblind ceiling (from the training split's noise law): "
          f"MAE floor {ceil['mae_floor']:.4f}, R² {ceil['r2_ceiling']:.4f}")
    best = res.iloc[0]
    print(f"best: {best['model']} — {best['cv_mae_trim']:.4f} CV MAE, "
          f"{best['over_floor']:+.4f} min above the estimated floor "
          f"({best['pct_of_floor']:.2f}% of it)")


if __name__ == "__main__":
    main()
