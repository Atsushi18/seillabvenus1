"""Unit tests for ``pytorch/src/soccer_tracker.py``.

This module previously had no test coverage at all. The tests below focus
on the pure logic that does not require GPUs, trained model weights, or
video files: output-path derivation, the dynamic team classifier, and the
colour-based referee fallback detector.
"""

import numpy as np
import pytest

from conftest import _load_module


@pytest.fixture(scope="module")
def soccer_tracker():
    return _load_module("soccer_tracker", "pytorch/src/soccer_tracker.py")


# ---------------------------------------------------------------------------
# Module-level output path derivation
# ---------------------------------------------------------------------------
def test_output_filename_appends_tracked_suffix(soccer_tracker):
    assert soccer_tracker.INPUT_FILENAME == "short.mp4"
    assert soccer_tracker.OUTPUT_FILENAME == "short_tracked.mp4"


def test_output_path_is_under_output_dir(soccer_tracker):
    assert soccer_tracker.OUTPUT_PATH == "/workspace/output/short_tracked.mp4"
    assert soccer_tracker.OUTPUT_PATH.startswith(soccer_tracker.OUTPUT_DIR)


# ---------------------------------------------------------------------------
# DynamicTeamClassifier
# ---------------------------------------------------------------------------
def test_classifier_initial_state(soccer_tracker):
    clf = soccer_tracker.DynamicTeamClassifier()
    assert clf.trained is False
    assert len(clf.team_colors) == 2
    assert clf.referee_color == (0, 255, 255)


def test_predict_returns_zero_when_untrained(soccer_tracker):
    clf = soccer_tracker.DynamicTeamClassifier()
    assert clf.predict([0.1, 0.2, 0.3]) == 0


def test_fit_rejects_too_few_features(soccer_tracker):
    clf = soccer_tracker.DynamicTeamClassifier()
    features = np.random.RandomState(0).rand(9, 8)
    assert clf.fit(features) is False
    assert clf.trained is False


def test_fit_succeeds_with_enough_features(soccer_tracker):
    clf = soccer_tracker.DynamicTeamClassifier()
    features = np.random.RandomState(1).rand(20, 8)
    assert clf.fit(features) is True
    assert clf.trained is True


def test_predict_returns_valid_team_after_fit(soccer_tracker):
    clf = soccer_tracker.DynamicTeamClassifier()
    # Two well-separated clusters so KMeans is deterministic.
    group_a = np.zeros((10, 4)) + 0.0
    group_b = np.zeros((10, 4)) + 10.0
    features = np.vstack([group_a, group_b])
    assert clf.fit(features) is True

    label_a = clf.predict(np.zeros(4))
    label_b = clf.predict(np.full(4, 10.0))
    assert label_a in (0, 1)
    assert label_b in (0, 1)
    assert label_a != label_b


# ---------------------------------------------------------------------------
# CLIPRefereeDetector colour-based fallback
# ---------------------------------------------------------------------------
@pytest.fixture
def color_detector(soccer_tracker):
    """A detector instance with the CLIP path disabled (fallback only)."""
    detector = soccer_tracker.CLIPRefereeDetector.__new__(
        soccer_tracker.CLIPRefereeDetector
    )
    detector.use_clip = False
    detector.threshold = 0.65
    return detector


def _solid_bgr(b, g, r):
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[:, :, 0] = b
    img[:, :, 1] = g
    img[:, :, 2] = r
    return img


def test_black_uniform_detected_as_referee(color_detector):
    assert bool(color_detector._color_based_detection(_solid_bgr(30, 30, 30))) is True


def test_yellow_uniform_detected_as_referee(color_detector):
    assert bool(color_detector._color_based_detection(_solid_bgr(50, 200, 200))) is True


def test_bright_uniform_detected_as_referee(color_detector):
    assert bool(color_detector._color_based_detection(_solid_bgr(100, 230, 100))) is True


def test_typical_player_not_detected_as_referee(color_detector):
    assert bool(color_detector._color_based_detection(_solid_bgr(100, 100, 100))) is False


def test_is_referee_uses_color_fallback_when_clip_disabled(color_detector):
    assert bool(color_detector.is_referee(_solid_bgr(30, 30, 30))) is True
    assert bool(color_detector.is_referee(_solid_bgr(100, 100, 100))) is False
