"""Unit tests for hold-one-series-out evaluation (synthetic data only)."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from backend.ml import evaluate_by_series as ebs
from backend.ml.evaluate_by_series import evaluate_logo, load_xy
from backend.ml.train_model import build_models

pytestmark = pytest.mark.unit

FILES = [
    "collected_a_ep1.csv",
    "collected_a_ep2.csv",
    "collected_b_ep1.csv",
    "collected_c_ep1.csv",
]


def make_df(per_file=20, seed=0, extras=True):
    rng = np.random.default_rng(seed)
    rows = []
    for f in FILES:
        for i in range(per_file):
            dlg = i % 2 == 0
            rows.append({
                "source_file": f,
                "label": "dialogue" if dlg else "background",
                "feature_z": rng.normal(3 if dlg else -3, 0.5),
                "feature_a": rng.normal(2 if dlg else -2, 0.5),
                "feature_noise": rng.normal(),
            })
    df = pd.DataFrame(rows)
    if extras:
        df.loc[0, "feature_noise"] = np.nan
        extra = pd.DataFrame([
            {"source_file": FILES[0], "label": "other", "feature_z": 1, "feature_a": 1, "feature_noise": 1},
            {"source_file": FILES[2], "label": None, "feature_z": 1, "feature_a": 1, "feature_noise": 1},
            {"source_file": FILES[3], "label": np.nan, "feature_z": 1, "feature_a": 1, "feature_noise": 1},
        ])
        df = pd.concat([df, extra], ignore_index=True)
    return df


def test_one_fold_per_series():
    res = evaluate_logo(make_df())
    assert set(res["per_series"]) == {"collected_a", "collected_b", "collected_c"}
    assert res["per_series"]["collected_a"]["n"] == 40  # ep1 + ep2 grouped
    assert res["per_series"]["collected_b"]["n"] == 20


def test_features_match_prepare_dataset():
    X, y = load_xy(make_df())
    assert list(X.columns) == ["feature_a", "feature_noise", "feature_z"]
    assert not X.isna().any().any()
    assert X.iloc[0]["feature_noise"] == 0.0
    df = make_df()
    valid = df[df["label"].isin(["dialogue", "background"])]
    assert list(y) == [1 if lbl == "dialogue" else 0 for lbl in valid["label"]]


def test_invalid_labels_dropped():
    res = evaluate_logo(make_df())
    total = sum(s["n"] for s in res["per_series"].values())
    assert total == 80
    for s in res["per_series"].values():
        assert s["n"] == s["n_dialogue"] + s["n_background"]


def test_requires_two_series():
    df = make_df()
    df = df[df["source_file"].isin(FILES[:2])]  # both series "a"
    with pytest.raises(ValueError, match="at least 2 series"):
        evaluate_logo(df)


def test_missing_source_file():
    with pytest.raises(ValueError, match="source_file"):
        evaluate_logo(make_df().drop(columns=["source_file"]))


def test_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        evaluate_logo(make_df(), "nope")


def test_no_feature_columns():
    df = pd.DataFrame({"label": ["dialogue"], "source_file": ["collected_a_ep1.csv"]})
    with pytest.raises(ValueError, match="feature"):
        load_xy(df)


def test_mean_and_pooled_present():
    res = evaluate_logo(make_df())
    for key in ("mean", "pooled"):
        assert set(res[key]) == {"accuracy", "precision", "recall", "f1"}
        assert all(0.0 <= v <= 1.0 for v in res[key].values())
    assert res["model"] == "random_forest"
    assert res["pooled"]["accuracy"] > 0.9  # learnable signal


def test_cli_writes_only_out(tmp_path, monkeypatch, capsys):
    csv = tmp_path / "combined.csv"
    make_df().to_csv(csv, index=False)
    out = tmp_path / "sub" / "report.json"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    before = models_dir.stat().st_mtime_ns
    monkeypatch.setattr(
        sys, "argv",
        ["evaluate_by_series", str(csv), "--model", "logistic_regression", "--out", str(out)],
    )
    ebs.main()
    data = json.loads(out.read_text())
    assert data["model"] == "logistic_regression"
    assert set(data["per_series"]) == {"collected_a", "collected_b", "collected_c"}
    assert models_dir.stat().st_mtime_ns == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["combined.csv", "models", "sub"]
    assert "pooled" in capsys.readouterr().out


def test_build_models_fresh_instances():
    m1, m2 = build_models(), build_models()
    expected = {"random_forest", "gradient_boosting", "logistic_regression"}
    assert set(m1) == expected == set(m2)
    for k in expected:
        assert m1[k] is not m2[k]


# ---- threshold sweep ----

def make_oof():
    # series s1: probs for 4 dialogue, 2 background; s2: 2 dialogue, 4 background
    return {
        "prob": np.array([0.9, 0.7, 0.5, 0.3, 0.6, 0.1,
                          0.8, 0.3, 0.7, 0.5, 0.2, 0.1]),
        "y_true": np.array([1, 1, 1, 1, 0, 0,
                            1, 1, 0, 0, 0, 0]),
        "series": np.array(["s1"] * 6 + ["s2"] * 6, dtype=object),
    }


def test_sweep_exact_counts():
    rows = {r["threshold"]: r for r in ebs.sweep_thresholds(make_oof(), [0.3, 0.5, 0.7])}
    # t=0.3: pred=1 for all probs >= 0.3
    assert (rows[0.3]["n_false_pos"], rows[0.3]["n_false_neg"]) == (3, 0)
    assert rows[0.3]["recall"] == 1.0
    assert rows[0.3]["precision"] == pytest.approx(6 / 9)
    # t=0.5
    assert (rows[0.5]["n_false_pos"], rows[0.5]["n_false_neg"]) == (3, 2)
    assert rows[0.5]["recall"] == pytest.approx(4 / 6)
    # t=0.7
    assert (rows[0.7]["n_false_pos"], rows[0.7]["n_false_neg"]) == (1, 3)
    assert rows[0.7]["precision"] == pytest.approx(3 / 4)
    assert rows[0.7]["accuracy"] == pytest.approx(8 / 12)


def test_sweep_recall_non_increasing():
    ts = [round(0.1 * i, 1) for i in range(0, 12)]
    recalls = [r["recall"] for r in ebs.sweep_thresholds(make_oof(), ts)]
    assert all(a >= b for a, b in zip(recalls, recalls[1:]))


def test_sweep_boundary_is_inclusive():
    oof = {"prob": np.array([0.5, 0.5]), "y_true": np.array([1, 0]),
           "series": np.array(["s1", "s1"], dtype=object)}
    row = ebs.sweep_thresholds(oof, [0.5])[0]
    assert row["recall"] == 1.0
    assert row["n_false_pos"] == 1 and row["n_false_neg"] == 0
    assert ebs.sweep_thresholds(oof, [0.51])[0]["recall"] == 0.0


def test_sweep_min_recall_series():
    rows = {r["threshold"]: r for r in ebs.sweep_thresholds(make_oof(), [0.5, 0.7])}
    # t=0.5: s1 recall 3/4, s2 recall 1/2 -> s2
    assert rows[0.5]["min_recall_series"] == "s2"
    assert rows[0.5]["min_recall"] == pytest.approx(0.5)
    # t=0.7: s1 recall 2/4, s2 recall 1/2 tie; min picks first (s1) with 0.5
    assert rows[0.7]["min_recall"] == pytest.approx(0.5)
    # t=0.5: s1 precision 3/4, s2 precision 1/3 -> s2
    assert rows[0.5]["min_precision_series"] == "s2"


def test_sweep_accepts_full_result_dict():
    rows = ebs.sweep_thresholds({"oof": make_oof()}, [0.5])
    assert rows[0]["n_false_pos"] == 3


def test_evaluate_logo_threshold_zero_all_positive():
    res = evaluate_logo(make_df(), "logistic_regression", threshold=0.0)
    assert res["threshold"] == 0.0
    assert res["pooled"]["recall"] == 1.0
    assert all(s["recall"] == 1.0 for s in res["per_series"].values())


def test_evaluate_logo_threshold_above_one_no_positives():
    res = evaluate_logo(make_df(), "logistic_regression", threshold=1.5)
    assert res["pooled"]["recall"] == 0.0
    assert res["pooled"]["precision"] == 0.0
    assert res["pooled"]["f1"] == 0.0
    assert len(res["oof"]["prob"]) == len(res["oof"]["y_true"]) == len(res["oof"]["series"]) == 80


def test_cli_sweep_json(tmp_path, monkeypatch, capsys):
    csv = tmp_path / "combined.csv"
    make_df().to_csv(csv, index=False)
    out = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv",
        ["evaluate_by_series", str(csv), "--model", "logistic_regression",
         "--threshold", "0.35", "--sweep", "--out", str(out)],
    )
    ebs.main()
    data = json.loads(out.read_text())
    assert "oof" not in data
    assert data["threshold"] == pytest.approx(0.35)
    assert len(data["sweep"]) == 11
    assert data["sweep"][0]["threshold"] == pytest.approx(0.20)
    assert data["sweep"][-1]["threshold"] == pytest.approx(0.70)
    assert "Threshold sweep" in capsys.readouterr().out


def test_cli_without_sweep_has_no_sweep_key(tmp_path, monkeypatch):
    csv = tmp_path / "combined.csv"
    make_df().to_csv(csv, index=False)
    out = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv",
        ["evaluate_by_series", str(csv), "--model", "logistic_regression", "--out", str(out)],
    )
    monkeypatch.setattr(ebs, "_default_threshold", lambda: 0.4)
    ebs.main()
    data = json.loads(out.read_text())
    assert "sweep" not in data and "oof" not in data
    assert data["threshold"] == pytest.approx(0.4)


def test_default_threshold_fallback_on_import_error(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def bad_import(name, *a, **k):
        if name == "backend.config":
            raise ImportError("boom")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", bad_import)
    assert ebs._default_threshold() == 0.4


# ---- mistakes export ----

def make_noisy_df(seed=1):
    """Synthetic df with flipped labels (forced mistakes), text, and a non-Range index."""
    df = make_df(seed=seed, extras=False)
    flip = np.arange(len(df)) % 7 == 3
    df.loc[flip, "label"] = df.loc[flip, "label"].map(
        {"dialogue": "background", "background": "dialogue"}
    )
    df["text"] = [f"line {i}" for i in range(len(df))]
    df["sample_id"] = [f"s{i}" for i in range(len(df))]
    df.index = [5000 - 3 * i for i in range(len(df))]  # non-positional, descending
    return df


@pytest.fixture(scope="module")
def noisy():
    df = make_noisy_df()
    return df, evaluate_logo(df, "logistic_regression", threshold=0.5)


def test_mistakes_counts_match_confusion(noisy):
    df, res = noisy
    m = ebs.collect_mistakes(df, res, 0.5)
    oof = res["oof"]
    pred = (oof["prob"] >= 0.5).astype(int)
    assert len(m) > 0
    for s in set(oof["series"]):
        sel = oof["series"] == s
        fp = int(((pred == 1) & (oof["y_true"] == 0) & sel).sum())
        fn = int(((pred == 0) & (oof["y_true"] == 1) & sel).sum())
        sub = m[m["series"] == s]
        assert (sub["error"] == "FP").sum() == fp
        assert (sub["error"] == "FN").sum() == fn
    fp_rows, fn_rows = m[m["error"] == "FP"], m[m["error"] == "FN"]
    assert (fp_rows["label"] == "background").all() and (fp_rows["prob"] >= 0.5).all()
    assert (fn_rows["label"] == "dialogue").all() and (fn_rows["prob"] < 0.5).all()
    assert len(m) == int((pred != oof["y_true"]).sum())


def test_mistakes_maps_to_original_rows(noisy):
    df, res = noisy
    assert not df.index.equals(pd.RangeIndex(len(df)))
    assert set(res["oof"]["index"]) <= set(df.index)
    m = ebs.collect_mistakes(df, res, 0.5)
    by_text = df.set_index("text")
    for _, r in m.iterrows():
        src = by_text.loc[r["text"]]
        assert r["source_file"] == src["source_file"]
        assert r["sample_id"] == src["sample_id"]
        assert r["label"] == src["label"]


def test_mistakes_sort_order(noisy):
    df, res = noisy
    m = ebs.collect_mistakes(df, res, 0.5)
    assert list(m["series"]) == sorted(m["series"])
    for _, g in m.groupby("series", sort=False):
        assert list(g["error"]) == sorted(g["error"])
        fp = g[g["error"] == "FP"]["prob"].tolist()
        fn = g[g["error"] == "FN"]["prob"].tolist()
        assert fp == sorted(fp, reverse=True)
        assert fn == sorted(fn)


def test_mistakes_bare_oof_input(noisy):
    df, res = noisy
    a = ebs.collect_mistakes(df, res, 0.5)
    b = ebs.collect_mistakes(df, res["oof"], 0.5)
    pd.testing.assert_frame_equal(a, b)


def test_mistakes_missing_optional_columns_omitted():
    df = make_noisy_df().drop(columns=["text", "sample_id"])
    res = evaluate_logo(df, "logistic_regression", threshold=0.5)
    m = ebs.collect_mistakes(df, res, 0.5)
    assert list(m.columns) == ["series", "error", "prob", "label", "source_file"]


def test_mistakes_threshold_zero_no_fn(noisy):
    df, res = noisy
    m = ebs.collect_mistakes(df, res, 0.0)
    assert (m["error"] == "FN").sum() == 0
    assert len(m) == int((res["oof"]["y_true"] == 0).sum())
    assert (m["error"] == "FP").all()


def test_mistakes_no_errors_returns_empty_frame():
    df = make_df(extras=False)
    res = evaluate_logo(df, "logistic_regression", threshold=0.5)
    m = ebs.collect_mistakes(df, res, 0.5)
    assert len(m) == 0
    assert {"series", "error", "prob", "label"} <= set(m.columns)


def test_cli_mistakes_csv_and_json_clean(tmp_path, monkeypatch, capsys):
    csv = tmp_path / "combined.csv"
    make_noisy_df().to_csv(csv, index=False)
    out = tmp_path / "report.json"
    mist = tmp_path / "sub" / "mistakes.csv"
    monkeypatch.setattr(
        sys, "argv",
        ["evaluate_by_series", str(csv), "--model", "logistic_regression",
         "--threshold", "0.5", "--mistakes", str(mist), "--out", str(out)],
    )
    ebs.main()
    m = pd.read_csv(mist)
    assert len(m) > 0
    assert {"series", "error", "prob", "label", "text", "source_file"} <= set(m.columns)
    assert set(m["error"]) <= {"FP", "FN"}
    data = json.loads(out.read_text())
    assert "index" not in data and "oof" not in data
    stdout = capsys.readouterr().out
    assert "Mistakes written to" in stdout and "FP" in stdout


def test_cli_without_mistakes_writes_no_csv(tmp_path, monkeypatch):
    csv = tmp_path / "combined.csv"
    make_noisy_df().to_csv(csv, index=False)
    monkeypatch.setattr(
        sys, "argv",
        ["evaluate_by_series", str(csv), "--model", "logistic_regression", "--threshold", "0.5"],
    )
    ebs.main()
    assert [p.name for p in tmp_path.iterdir()] == ["combined.csv"]
