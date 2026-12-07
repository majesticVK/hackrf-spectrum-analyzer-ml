import numpy as np
import pytest

from engines.waterfall_engine import WaterfallEngine


def test_waterfall_dimensions_follow_added_frames_and_bin_count() -> None:
    waterfall = WaterfallEngine(history_length=4)

    waterfall.add_frame(np.array([-80.0, -75.0, -70.0]))
    waterfall.add_frame(np.array([-79.0, -74.0, -69.0]))

    result = waterfall.get_waterfall()
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result[-1], [-79.0, -74.0, -69.0])


def test_waterfall_discards_oldest_frame_when_history_is_full() -> None:
    waterfall = WaterfallEngine(history_length=2)

    waterfall.add_frame(np.array([1.0, 1.0]))
    waterfall.add_frame(np.array([2.0, 2.0]))
    waterfall.add_frame(np.array([3.0, 3.0]))

    np.testing.assert_array_equal(waterfall.get_waterfall(), [[2.0, 2.0], [3.0, 3.0]])


def test_clear_removes_frames_and_retains_known_fft_width() -> None:
    waterfall = WaterfallEngine(history_length=3)
    waterfall.add_frame(np.array([-50.0, -49.0, -48.0, -47.0]))

    waterfall.clear()

    assert waterfall.get_waterfall().shape == (0, 4)


def test_mismatched_frame_size_is_rejected() -> None:
    waterfall = WaterfallEngine(history_length=2)
    waterfall.add_frame(np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="2 bins"):
        waterfall.add_frame(np.array([1.0, 2.0, 3.0]))
