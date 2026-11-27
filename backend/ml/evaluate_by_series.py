"""
Hold-one-series-out evaluation for the dialogue classifier.

Each fold trains on every series except one and tests on the held-out series,
which measures generalisation to unseen webtoons. Nothing is saved except the
optional --out JSON report.

Usage:
    python -m backend.ml.evaluate_by_series backend/ml/ml_data/combined/combined.csv \
        --model random_forest --out report.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut

from backend.ml.combine_ml_data import series_of
from backend.ml.train_model import build_models

logger = logging.getLogger(__name__)

VALID_LABELS = {"dialogue", "background"}


def load_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Build X, y exactly as prepare_dataset does (dialogue=1, background=0)."""
    labeled = df[df["label"].notna()]
    labeled = labeled[labeled["label"].isin(VALID_LABELS)].copy()
    feature_cols = sorted(c for c in labeled.columns if c.startswith("feature_"))
    if not feature_cols:
        raise ValueError("No feature columns found (expected 'feature_*' columns)")
    X = labeled[feature_cols].copy().fillna(0.0)
    y = (labeled["label"] == "dialogue").astype(int)
    return X, y


def _metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def evaluate_logo(
    df: pd.DataFrame, model_name: str = "random_forest", threshold: float = 0.5
) -> Dict[str, Any]:
    """Leave-one-series-out evaluation; returns per-series, mean and pooled metrics.

    A line is predicted dialogue when P(dialogue) >= threshold. Pooled
    out-of-fold probabilities, labels and series are kept under "oof" for
    sweep_thresholds (strip before serialising).
    """
    if "source_file" not in df.columns:
        raise ValueError("CSV has no 'source_file' column (run combine_ml_data first)")
    if model_name not in build_models():
        raise ValueError(f"Unknown model: {model_name}")

    labeled = df[df["label"].notna() & df["label"].isin(VALID_LABELS)]
    X, y = load_xy(df)
    groups = labeled["source_file"].map(lambda f: series_of(Path(str(f)))).to_numpy()
    if len(set(groups)) < 2:
        raise ValueError("Need at least 2 series for hold-one-series-out evaluation")

    per_series: Dict[str, Any] = {}
    all_true, all_pred, all_prob, all_series, all_index = [], [], [], [], []
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        series = str(groups[test_idx[0]])
        model = build_models()[model_name]
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_true = y.iloc[test_idx]
        prob = model.predict_proba(X.iloc[test_idx])[:, 1]
        y_pred = (prob >= threshold).astype(int)
        n_dialogue = int(y_true.sum())
        per_series[series] = {
            "n": int(len(test_idx)),
            "n_dialogue": n_dialogue,
            "n_background": int(len(test_idx) - n_dialogue),
            **_metrics(y_true, y_pred),
        }
        all_true.append(y_true.to_numpy())
        all_pred.append(np.asarray(y_pred))
        all_prob.append(np.asarray(prob))
        all_series.append(np.full(len(test_idx), series, dtype=object))
        all_index.append(np.asarray(labeled.index[test_idx], dtype=object))
        logger.info(f"Held out {series}: F1={per_series[series]['f1']:.3f}")

    keys = ("accuracy", "precision", "recall", "f1")
    return {
        "model": model_name,
        "threshold": float(threshold),
        "per_series": per_series,
        "mean": {k: float(np.mean([s[k] for s in per_series.values()])) for k in keys},
        "pooled": _metrics(np.concatenate(all_true), np.concatenate(all_pred)),
        "oof": {
            "prob": np.concatenate(all_prob),
            "y_true": np.concatenate(all_true),
            "series": np.concatenate(all_series),
            "index": np.concatenate(all_index),
        },
    }


MISTAKE_EXTRA_COLS = ("text", "sample_id", "source_file", "panel_id", "word_count_raw")


def collect_mistakes(
    df: pd.DataFrame, result_or_oof: Dict[str, Any], threshold: float
) -> pd.DataFrame:
    """Out-of-fold misclassifications at threshold, most confidently wrong first.

    error is "FP" (predicted dialogue, labeled background) or "FN" (the reverse).
    """
    oof = result_or_oof.get("oof", result_or_oof)
    prob = np.asarray(oof["prob"], dtype=float)
    y_true = np.asarray(oof["y_true"])
    series = np.asarray(oof["series"])
    index = np.asarray(oof["index"], dtype=object)
    pred = (prob >= threshold).astype(int)
    wrong = pred != y_true
    out = pd.DataFrame(
        {
            "series": series[wrong],
            "error": np.where(pred[wrong] == 1, "FP", "FN"),
            "prob": prob[wrong],
            "label": np.where(y_true[wrong] == 1, "dialogue", "background"),
        }
    )
    rows = df.loc[list(index[wrong])]
    for col in MISTAKE_EXTRA_COLS:
        if col in df.columns:
            out[col] = rows[col].to_numpy()
    # FP: prob desc; FN: prob asc (sort key is confidence of wrongness)
    out["_wrongness"] = np.where(out["error"] == "FP", -out["prob"], out["prob"])
    out = out.sort_values(["series", "error", "_wrongness"], kind="stable")
    return out.drop(columns="_wrongness").reset_index(drop=True)


def sweep_thresholds(
    result_or_oof: Dict[str, Any], thresholds: Sequence[float]
) -> List[Dict[str, Any]]:
    """Pooled and worst-series metrics at each threshold using out-of-fold probs."""
    oof = result_or_oof.get("oof", result_or_oof)
    prob = np.asarray(oof["prob"])
    y_true = np.asarray(oof["y_true"])
    series = np.asarray(oof["series"])
    rows: List[Dict[str, Any]] = []
    for t in thresholds:
        pred = (prob >= t).astype(int)
        row: Dict[str, Any] = {"threshold": float(t), **_metrics(y_true, pred)}
        row["n_false_pos"] = int(((pred == 1) & (y_true == 0)).sum())
        row["n_false_neg"] = int(((pred == 0) & (y_true == 1)).sum())
        recs, precs = {}, {}
        for name in dict.fromkeys(series.tolist()):
            m = series == name
            recs[name] = float(recall_score(y_true[m], pred[m], zero_division=0))
            precs[name] = float(precision_score(y_true[m], pred[m], zero_division=0))
        r_name = min(recs, key=recs.get)
        p_name = min(precs, key=precs.get)
        row["min_recall"] = recs[r_name]
        row["min_recall_series"] = r_name
        row["min_precision"] = precs[p_name]
        row["min_precision_series"] = p_name
        rows.append(row)
    return rows


def _print_sweep(rows: List[Dict[str, Any]]) -> None:
    print("\nThreshold sweep (pooled out-of-fold)")
    print(
        f"{'thr':>6}{'prec':>8}{'rec':>8}{'f1':>8}{'acc':>8}{'FP':>7}{'FN':>7}"
        f"{'minRec':>8}  {'(series)':<24}{'minPrec':>8}  (series)"
    )
    for r in rows:
        print(
            f"{r['threshold']:>6.2f}{r['precision']:>8.3f}{r['recall']:>8.3f}"
            f"{r['f1']:>8.3f}{r['accuracy']:>8.3f}{r['n_false_pos']:>7}{r['n_false_neg']:>7}"
            f"{r['min_recall']:>8.3f}  {r['min_recall_series'][:22]:<24}"
            f"{r['min_precision']:>8.3f}  {r['min_precision_series'][:22]}"
        )


def _default_threshold() -> float:
    try:
        from backend.config import settings

        return float(settings.ML_THRESHOLD)
    except Exception:
        return 0.4


def _print_table(result: Dict[str, Any]) -> None:
    print(f"Model: {result['model']}")
    print(f"{'series':<40}{'n':>6}{'dlg':>6}{'bg':>6}{'acc':>8}{'prec':>8}{'rec':>8}{'f1':>8}")
    for name, s in result["per_series"].items():
        print(
            f"{name[:39]:<40}{s['n']:>6}{s['n_dialogue']:>6}{s['n_background']:>6}"
            f"{s['accuracy']:>8.3f}{s['precision']:>8.3f}{s['recall']:>8.3f}{s['f1']:>8.3f}"
        )
    for label in ("mean", "pooled"):
        m = result[label]
        print(
            f"{label:<40}{'':>18}"
            f"{m['accuracy']:>8.3f}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}"
        )


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Hold-one-series-out evaluation")
    parser.add_argument("csv", type=Path, help="Combined CSV with a source_file column")
    parser.add_argument(
        "--model", default="random_forest",
        choices=["random_forest", "gradient_boosting", "logistic_regression"],
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Dialogue probability cutoff (default: settings.ML_THRESHOLD, else 0.4)",
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Sweep thresholds 0.20-0.70 (step 0.05) over pooled out-of-fold probabilities",
    )
    parser.add_argument("--out", type=Path, default=None, help="Write JSON report here")
    parser.add_argument(
        "--mistakes", type=Path, default=None,
        help="Write out-of-fold misclassifications CSV here (contains text; do not commit)",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    threshold = args.threshold if args.threshold is not None else _default_threshold()
    df = pd.read_csv(args.csv)
    result = evaluate_logo(df, args.model, threshold)
    oof = result.pop("oof")
    print(f"Threshold: {threshold:.2f}")
    _print_table(result)
    if args.sweep:
        thresholds = [round(0.20 + 0.05 * i, 2) for i in range(11)]
        result["sweep"] = sweep_thresholds(oof, thresholds)
        _print_sweep(result["sweep"])
    if args.mistakes:
        mistakes = collect_mistakes(df, oof, threshold)
        args.mistakes.parent.mkdir(parents=True, exist_ok=True)
        mistakes.to_csv(args.mistakes, index=False)
        print(f"\nMistakes written to {args.mistakes} ({len(mistakes)} rows)")
        print(f"{'series':<40}{'FP':>7}{'FN':>7}")
        counts = mistakes.groupby(["series", "error"]).size().unstack(fill_value=0)
        for name, r in counts.iterrows():
            print(f"{str(name)[:39]:<40}{int(r.get('FP', 0)):>7}{int(r.get('FN', 0)):>7}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
