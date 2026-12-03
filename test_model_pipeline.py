"""Tests unitaires de model_pipeline.py (rapides, sans téléchargement de données)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from model_pipeline import (
    CAT_COLS,
    NUM_COLS,
    _build_preprocessor,
    _feature_engineering,
    evaluate_model,
    load_model,
    save_model,
    train_model,
)


@pytest.fixture
def small_data():
    """Petit jeu de classification synthétique (X, y)."""
    return make_classification(n_samples=200, n_features=8, random_state=0)


def _raw_frame():
    """Petit DataFrame brut avec les colonnes du dataset Adult."""
    return pd.DataFrame(
        {
            "age": [22, 40, 67, 30],
            "workclass": ["Private", "Local-gov", np.nan, "Private"],
            "education_num": [9, 13, 10, 14],
            "marital_status": ["Never-married", "Married-civ-spouse"] * 2,
            "occupation": ["Sales", "Exec-managerial", "Sales", np.nan],
            "relationship": ["Not-in-family", "Husband"] * 2,
            "race": ["White"] * 4,
            "sex": ["Male", "Female", "Male", "Female"],
            "capital_gain": [0, 5000, 0, 0],
            "capital_loss": [0, 0, 300, 0],
            "hours_per_week": [20, 45, 38, 60],
        }
    )


def test_feature_engineering():
    df = _feature_engineering(_raw_frame())
    assert list(df["capital_net"]) == [0, 5000, -300, 0]
    assert list(df["has_capital"]) == [0, 1, 1, 0]
    assert list(df["age_group"]) == ["<25", "35-44", "65+", "25-34"]
    assert df["hours_group"].iloc[0] == "Part-time"


def test_preprocessor_handles_missing_values():
    df = _feature_engineering(_raw_frame())
    x = _build_preprocessor().fit_transform(df[NUM_COLS + CAT_COLS])
    assert x.shape[0] == 4
    assert not np.isnan(x).any()


def test_train_model_unknown_name(small_data):
    x, y = small_data
    with pytest.raises(ValueError):
        train_model(x, y, model_name="inconnu")


@pytest.mark.parametrize("name", ["decision_tree", "knn"])
def test_train_and_evaluate(small_data, name):
    x, y = small_data
    model = train_model(x, y, model_name=name)
    metrics = evaluate_model(model, x, y)
    assert 0.0 <= metrics["Accuracy"] <= 1.0
    assert 0.0 <= metrics["ROC-AUC"] <= 1.0


def test_save_and_load_roundtrip(small_data, tmp_path):
    x, y = small_data
    model = train_model(x, y)
    path = str(tmp_path / "model.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert (loaded.predict(x) == model.predict(x)).all()


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))
