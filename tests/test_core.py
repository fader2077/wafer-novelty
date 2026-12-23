import io
import pickle

import numpy as np
import pytest

from src.features import hand_features
from src.load import Safe, resize
from src.run import delay, lot_split


def test_lots_never_cross_sides():
    lot = np.random.default_rng(0).integers(0, 500, 5000)
    side = lot_split(lot, 1)
    assert all(len(set(side[lot == k])) == 1 for k in np.unique(lot)) and set(side) == {0, 1, 2}


def test_unsafe_pickle_is_refused():
    import os
    with pytest.raises(RuntimeError, match="refused"):
        Safe(io.BytesIO(pickle.dumps(os.getcwd))).load()


def test_resize_keeps_the_three_states():
    m = np.random.default_rng(0).integers(0, 3, (26, 39))
    assert resize(m).shape == (64, 64) and set(np.unique(resize(m))) <= {0, 1, 2}


def test_hand_features_ignore_quarter_turns():
    x = np.random.default_rng(0).integers(0, 3, (4, 64, 64)).astype(np.uint8)
    a, b = hand_features(x), hand_features(np.rot90(x, 1, (1, 2)).copy())
    assert np.allclose(a[:, :8], b[:, :8], atol=1e-5) and np.allclose(a[:, -1], b[:, -1])


def test_delay():
    rng = np.random.default_rng(0)
    assert delay(np.ones(5, bool), rng) == 1 and delay(np.zeros(5, bool), rng) == float("inf")


def test_dedupe_keeps_one_copy_and_drops_conflicting_labels():
    from src.mixed import dedupe
    x = np.zeros((5, 2, 2), np.uint8)
    x[1] = x[2] = 1            # same map, same label: keep one
    x[3] = x[4] = 2            # same map, different labels: keep none
    assert dedupe(x, np.array([0, 1, 1, 2, 4])).tolist() == [0, 1]


def test_pattern_names():
    from src.mixed import name
    assert name(0) == "none" and name(0b1000001) == "Center+Scratch"
