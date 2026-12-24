import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from sklearn.preprocessing import StandardScaler
from preprocessing import CLASSES, MERGED_FILES, NEVER, temporal_split, to_numeric, transform

@pytest.fixture
def meta():
    X = pd.DataFrame({"a": [0., 1., 2.], "b": [5., 6., 9.]}, dtype=np.float32)
    return {"features": ["a", "b"], "scaler": StandardScaler().fit(X), "classes": CLASSES}

def test_shape_and_dtype(meta):
    out = transform(pd.DataFrame({"b": [1, 2], "a": [3, 4], "extra": [0, 0]}), meta)
    assert out.shape == (2, 2) and out.dtype == np.float32

@pytest.mark.parametrize("bad", [np.nan, np.inf, "abc"])
def test_rejects_bad_values(meta, bad):
    with pytest.raises(ValueError):
        transform(pd.DataFrame({"a": [bad], "b": [1]}), meta)

def test_missing_column(meta):
    with pytest.raises(ValueError):
        transform(pd.DataFrame({"a": [1]}), meta)

def test_scaler_round_trip(meta):
    raw = pd.DataFrame({"a": [1.5], "b": [7.0]}, dtype=np.float32)
    back = meta["scaler"].inverse_transform(transform(raw, meta))
    np.testing.assert_allclose(back, raw.values, rtol=1e-5)

def test_label_mapping_is_sorted_and_unique():
    assert CLASSES == sorted(set(CLASSES))

def test_split_order_and_gap():
    assert list(temporal_split([0, .702, .75, .852, .9])) == ["train", "gap", "val", "gap", "test"]

def test_exclusions():
    assert MERGED_FILES.match("DNN-EdgeIIoT-dataset.csv") and MERGED_FILES.match("ML-EdgeIIoT-dataset.csv")
    assert not MERGED_FILES.match("MITM_attack.csv")
    assert {"Attack_label", "Attack_type"} <= NEVER
    assert to_numeric(pd.DataFrame({"a": ["1"]}), ["a"]).iloc[0, 0] == 1
