import numpy as np
import pandas as pd

from vlm_latency.train import build_sequences, chronological_split, conformal_margin


def test_build_sequences_is_causal() -> None:
    frame = pd.DataFrame(
        {
            "latency_ms": np.arange(1, 21, dtype=float),
            "width": np.arange(101, 121, dtype=float),
        }
    )
    data = build_sequences(frame, 4, ["latency_ms"], ["width"])
    np.testing.assert_array_equal(data.history[0, :, 0], [1, 2, 3, 4])
    assert data.target[0] == 5
    assert data.current[0, 0] == 105
    assert data.target_indices[0] == 4


def test_chronological_split_has_no_overlap() -> None:
    train, validation, test = chronological_split(100)
    assert len(train) == 70
    assert train[-1] < validation[0] < test[0]
    assert set(train).isdisjoint(validation)
    assert set(validation).isdisjoint(test)


def test_conformal_margin_is_one_sided() -> None:
    actual = np.array([10.0, 20.0, 30.0, 40.0])
    predicted = np.array([9.0, 19.0, 29.0, 39.0])
    assert conformal_margin(actual, predicted, coverage=0.75) == 1.0

