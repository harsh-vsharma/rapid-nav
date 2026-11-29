"""Tests of the Sintel helpers and the flow metrics with synthetic flows."""

import numpy as np
import pytest

from metrics import aggregate, epe_map, pair_metrics
from sintel import parse_res, read_flo, resize_bilinear, resize_flow, resize_image, write_flo


def uniform(h, w, u, v):
    """Return an (h, w, 2) flow equal to (u, v) everywhere."""
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0], flow[..., 1] = u, v
    return flow


def test_epe_of_a_constant_offset():
    """A (3, 4) px offset everywhere gives EPE 5."""
    gt = uniform(6, 8, 1.0, 2.0)
    pred = gt + uniform(6, 8, 3.0, 4.0)
    assert np.allclose(epe_map(pred, gt), 5.0)
    assert pair_metrics(pred, gt)['epe'] == pytest.approx(5.0)


def test_fl_needs_both_3px_and_5_percent():
    """Error 4 px: an outlier at |GT| 20 px (20 %), not at |GT| 100 px (4 %)."""
    gt = uniform(4, 4, 20.0, 0.0)
    gt[:, 2:, 0] = 100.0
    pred = gt + uniform(4, 4, 4.0, 0.0)
    m = pair_metrics(pred, gt)
    assert m['fl'] == pytest.approx(0.5)
    small = pair_metrics(gt + uniform(4, 4, 2.5, 0.0), gt)   # below 3 px everywhere
    assert small['fl'] == 0.0


def test_magnitude_bins():
    """Columns at |GT| 5, 20 and 50 px with errors 1, 2 and 3 land in their bins."""
    gt = np.zeros((2, 3, 2), np.float32)
    gt[:, 0, 0], gt[:, 1, 0], gt[:, 2, 0] = 5.0, 20.0, 50.0
    pred = gt.copy()
    pred[:, 0, 1], pred[:, 1, 1], pred[:, 2, 1] = 1.0, 2.0, 3.0
    m = pair_metrics(pred, gt)
    assert (m['s0_10_n'], m['s10_40_n'], m['s40p_n']) == (2, 2, 2)
    assert m['s0_10_sum'] == pytest.approx(2.0)
    assert m['s10_40_sum'] == pytest.approx(4.0)
    assert m['s40p_sum'] == pytest.approx(6.0)
    agg = aggregate([m])
    assert agg['epe_s10_40'] == pytest.approx(2.0)
    assert agg['epe_px'] == pytest.approx(2.0)


def test_aggregate_pixel_and_pair_means_and_times():
    """Pixel-weighted and per-pair means differ when pairs differ in size."""
    a = pair_metrics(uniform(2, 2, 1.0, 0.0), uniform(2, 2, 0.0, 0.0))    # EPE 1, 4 px
    b = pair_metrics(uniform(4, 4, 3.0, 0.0), uniform(4, 4, 0.0, 0.0))    # EPE 3, 16 px
    a.update(time_ms=10.0, searaft=1, flownets=0)
    b.update(time_ms=30.0, searaft=0, flownets=1)
    agg = aggregate([a, b])
    assert agg['epe_pair'] == pytest.approx(2.0)
    assert agg['epe_px'] == pytest.approx((4 * 1 + 16 * 3) / 20)
    assert agg['searaft_share'] == pytest.approx(0.5)
    assert agg['time_mean'] == pytest.approx(20.0)
    assert agg['time_median'] == pytest.approx(20.0)


def test_flo_round_trip(tmp_path):
    """A flow written as .flo reads back identically."""
    rng = np.random.default_rng(0)
    flow = rng.normal(size=(7, 9, 2)).astype(np.float32)
    path = tmp_path / 'x.flo'
    write_flo(path, flow)
    assert np.array_equal(read_flo(path), flow)


def test_resize_scales_flow_into_new_pixels():
    """A uniform (8, 4) px flow at 1024x436 becomes (5, 4.4037) px at 640x480."""
    flow = resize_flow(uniform(436, 1024, 8.0, 4.0), 480, 640)
    assert flow.shape == (480, 640, 2)
    assert np.allclose(flow[..., 0], 8.0 * 640 / 1024)
    assert np.allclose(flow[..., 1], 4.0 * 480 / 436)


def test_bilinear_resize_of_a_ramp_and_images():
    """Halving a linear ramp keeps it linear at the new pixel centres; images stay uint8."""
    ramp = np.tile(np.arange(8, dtype=np.float32), (4, 1))
    half = resize_bilinear(ramp, 2, 4)
    assert np.allclose(half[0], [0.5, 2.5, 4.5, 6.5])
    rgb = np.full((10, 12, 3), 200, np.uint8)
    out = resize_image(rgb, 5, 6)
    assert out.dtype == np.uint8 and out.shape == (5, 6, 3) and (out == 200).all()


def test_parse_res():
    """640x480 is width x height; native is None."""
    assert parse_res('640x480') == (480, 640)
    assert parse_res('native') is None
