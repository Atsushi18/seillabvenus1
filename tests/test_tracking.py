"""Unit tests for ``pytorch/src/tracking.py``.

Covers the previously-untested pure logic: configuration path derivation
and the ``TeamClassifier`` clustering wrapper.
"""

import numpy as np
import pytest

from conftest import _load_module


@pytest.fixture(scope="module")
def tracking():
    return _load_module("tracking", "pytorch/src/tracking.py")


# ---------------------------------------------------------------------------
# Module-level configuration
# ---------------------------------------------------------------------------
def test_paths_are_derived_from_input_filename(tracking):
    assert tracking.INPUT_FILENAME == "soccer.mp4"
    assert tracking.INPUT_PATH == "/workspace/date/soccer.mp4"
    assert tracking.OUTPUT_PATH == "/workspace/output/result_tracking.mp4"


# ---------------------------------------------------------------------------
# TeamClassifier
# ---------------------------------------------------------------------------
def test_classifier_initial_state(tracking):
    clf = tracking.TeamClassifier()
    assert clf.trained is False
    assert clf.team_colors == [(0, 0, 255), (255, 0, 0)]


def test_predict_returns_zero_when_untrained(tracking):
    clf = tracking.TeamClassifier()
    assert clf.predict([0.1, 0.2, 0.3, 0.4]) == 0


def test_fit_sets_trained_flag(tracking):
    clf = tracking.TeamClassifier()
    features = np.random.RandomState(2).rand(20, 8)
    clf.fit(features)
    assert clf.trained is True


def test_predict_assigns_distinct_clusters_after_fit(tracking):
    clf = tracking.TeamClassifier()
    group_a = np.zeros((10, 4))
    group_b = np.full((10, 4), 10.0)
    clf.fit(np.vstack([group_a, group_b]))

    label_a = clf.predict(np.zeros(4))
    label_b = clf.predict(np.full(4, 10.0))
    assert label_a in (0, 1)
    assert label_b in (0, 1)
    assert label_a != label_b
