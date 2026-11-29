"""The sigma modes of the flow tracker: reliability-scaled spreads or one constant pair."""

import pytest
from rapid_nav_perception.flow_tracker import (
    cluster_sigmas, CONSTANT_POSITION_SIGMA, CONSTANT_VELOCITY_SIGMA)
from rapid_nav_perception.tracking import track_sigmas

CLUSTER = {'n': 20, 'pos_spread': 0.3, 'vel_spread': 0.6}


def test_reliability_mode_is_track_sigmas():
    """The default mode gives exactly the values of tracking.track_sigmas."""
    for r in (1.0, 0.6, 0.2):
        assert cluster_sigmas(CLUSTER, r) == track_sigmas(CLUSTER, r)
        assert cluster_sigmas(CLUSTER, r, 'reliability') == track_sigmas(CLUSTER, r)


def test_constant_mode_ignores_spread_and_reliability():
    """'constant' gives 0.10 m and 0.25 m/s whatever the cluster and the frame."""
    assert (CONSTANT_POSITION_SIGMA, CONSTANT_VELOCITY_SIGMA) == (0.10, 0.25)
    for c in (CLUSTER, {'n': 3, 'pos_spread': 0.0, 'vel_spread': 2.0}):
        for r in (1.0, 0.1):
            assert cluster_sigmas(c, r, 'constant') == (0.10, 0.25)


def test_unknown_mode_is_an_error():
    """Any other mode raises."""
    with pytest.raises(ValueError):
        cluster_sigmas(CLUSTER, 1.0, 'fixed')
