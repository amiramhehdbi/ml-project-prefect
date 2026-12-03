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


def test_predict_with_saved_model(small_data, tmp_path):
    from model_pipeline import predict

    x, y = small_data
    model = train_model(x, y)
    path = str(tmp_path / "model.joblib")
    save_model(model, path)

    predictions = predict(x, model_path=path)

    assert len(predictions) == len(y)
    assert set(predictions).issubset({0, 1})


def test_predict_missing_model(tmp_path):
    from model_pipeline import predict

    path = str(tmp_path / "absent.joblib")

    with pytest.raises(FileNotFoundError):
        predict(np.array([[1, 2, 3]]), model_path=path)


def test_download_if_missing_downloads_absent_files(tmp_path, monkeypatch):
    import model_pipeline

    calls = []

    def fake_download(url, path):
        calls.append((url, path))
        with open(path, "w", encoding="utf-8") as file:
            file.write("test data")

    monkeypatch.setattr(model_pipeline.urllib.request, "urlretrieve", fake_download)

    data_dir = tmp_path / "data"
    model_pipeline._download_if_missing(str(data_dir))

    assert (data_dir / "adult.data").exists()
    assert (data_dir / "adult.test").exists()
    assert len(calls) == 2


def test_download_if_missing_skips_existing_files(tmp_path, monkeypatch):
    import model_pipeline

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "adult.data").write_text("existing data")
    (data_dir / "adult.test").write_text("existing data")

    def unexpected_download(url, path):
        pytest.fail("Le téléchargement ne devrait pas être appelé")

    monkeypatch.setattr(
        model_pipeline.urllib.request, "urlretrieve", unexpected_download
    )

    model_pipeline._download_if_missing(str(data_dir))


def test_prepare_data_success(tmp_path, monkeypatch):
    import model_pipeline

    train_df = _raw_frame()
    train_df["fnlwgt"] = [100, 200, 300, 400]
    train_df["income"] = [">50K", "<=50K", ">50K", "<=50K"]

    test_df = train_df.copy()
    test_df["income"] = ["<=50K", ">50K", "<=50K", ">50K"]

    frames = iter([train_df, test_df])

    monkeypatch.setattr(model_pipeline, "_download_if_missing", lambda path: None)
    monkeypatch.setattr(
        model_pipeline.pd, "read_csv", lambda *args, **kwargs: next(frames)
    )

    preprocessor_path = str(tmp_path / "preprocessor.joblib")

    x_train, x_test, y_train, y_test = model_pipeline.prepare_data(
        data_dir=str(tmp_path / "data"),
        preprocessor_path=preprocessor_path,
    )

    assert x_train.shape[0] == 4
    assert x_test.shape[0] == 4
    assert len(y_train) == 4
    assert len(y_test) == 4
    assert set(y_train) == {0, 1}
    assert (tmp_path / "preprocessor.joblib").exists()


def test_prepare_data_missing_columns(tmp_path, monkeypatch):
    import model_pipeline

    invalid_df = pd.DataFrame({"income": [">50K", "<=50K"]})

    frames = iter([invalid_df.copy(), invalid_df.copy()])

    monkeypatch.setattr(model_pipeline, "_download_if_missing", lambda path: None)
    monkeypatch.setattr(
        model_pipeline.pd, "read_csv", lambda *args, **kwargs: next(frames)
    )

    with pytest.raises(KeyError):
        model_pipeline.prepare_data(
            data_dir=str(tmp_path / "data"),
            preprocessor_path=str(tmp_path / "preprocessor.joblib"),
        )


def test_train_model_empty_data():
    x_empty = np.empty((0, 8))
    y_empty = np.array([])

    with pytest.raises(ValueError):
        train_model(x_empty, y_empty)


def test_evaluate_model_single_class_in_test_data(small_data):
    x, y = small_data
    model = train_model(x, y)

    y_test_single_class = np.zeros(len(y), dtype=int)

    with pytest.raises(ValueError):
        evaluate_model(model, x, y_test_single_class)


def test_save_model_invalid_path(small_data, tmp_path):
    x, y = small_data
    model = train_model(x, y)

    invalid_path = tmp_path / "missing_folder" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        save_model(model, str(invalid_path))


def test_load_model_corrupted_file(tmp_path):
    corrupted_path = tmp_path / "corrupted.joblib"
    corrupted_path.write_text("this is not a valid model")

    with pytest.raises(Exception):
        load_model(str(corrupted_path))


def test_feature_engineering_boundary_values():
    df = pd.DataFrame(
        {
            "age": [25, 35, 65],
            "capital_gain": [0, 100, 0],
            "capital_loss": [0, 0, 50],
            "hours_per_week": [30, 40, 50],
        }
    )

    result = _feature_engineering(df)

    assert list(result["age_group"]) == ["<25", "25-34", "55-64"]
    assert list(result["hours_group"]) == [
        "Part-time",
        "Full-time",
        "Overtime",
    ]
    assert list(result["capital_net"]) == [0, 100, -50]
