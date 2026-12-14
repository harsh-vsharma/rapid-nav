"""
Optical flow metrics on one pair and their aggregation over many pairs.

EPE is the Euclidean distance between the predicted and the ground-truth flow vector, in pixels.
Fl is the share of pixels whose error is above 3 px and above 5 % of the ground-truth length.
EPE by ground-truth magnitude uses the bins below 10 px, 10 to 40 px and above 40 px (s0-10,
s10-40, s40+). All pixels count: the Sintel training flow has no invalid mask.
"""

import numpy as np

BINS = (('s0_10', 0.0, 10.0), ('s10_40', 10.0, 40.0), ('s40p', 40.0, np.inf))


def epe_map(pred, gt):
    """Return the per-pixel end-point error of two (H, W, 2) flows."""
    diff = np.asarray(pred, np.float64) - np.asarray(gt, np.float64)
    return np.hypot(diff[..., 0], diff[..., 1])


def pair_metrics(pred, gt, valid=None):
    """
    Return the metrics of one pair as a flat dict.

    valid: optional (H, W) bool mask; only those pixels count (the robot set). None: all pixels.

    epe (mean over pixels), fl (share), n_px, and per bin <name>_sum (EPE sum) and <name>_n
    (pixel count), so that pixel-weighted aggregates are exact.
    """
    if pred.shape != gt.shape:
        raise ValueError('flow shapes differ: {} vs {}'.format(pred.shape, gt.shape))
    err = epe_map(pred, gt)
    mag = np.hypot(gt[..., 0].astype(np.float64), gt[..., 1].astype(np.float64))
    if valid is not None:
        err, mag = err[valid], mag[valid]
        if not err.size:
            raise ValueError('no valid pixel in the pair')
    out = {
        'epe': float(err.mean()),
        'fl': float(((err > 3.0) & (err > 0.05 * mag)).mean()),
        'n_px': int(err.size),
    }
    for name, lo, hi in BINS:
        mask = (mag >= lo) & (mag < hi)
        out[name + '_sum'] = float(err[mask].sum())
        out[name + '_n'] = int(mask.sum())
    return out


def aggregate(rows):
    """
    Return aggregate metrics of per-pair rows (dicts as from pair_metrics, plus time_ms, searaft).

    epe_px: mean EPE over the pixels of all pairs; epe_pair: mean of per-pair EPE; epe_median:
    median of per-pair EPE; fl: pixel-weighted Fl; per bin the pixel mean EPE; searaft_share:
    share of pairs on which SEA-RAFT ran; time mean, median and p95 in ms.
    """
    if not rows:
        return {'pairs': 0}
    epe = np.array([float(r['epe']) for r in rows])
    n_px = np.array([float(r['n_px']) for r in rows])
    fl = np.array([float(r['fl']) for r in rows])
    out = {
        'pairs': len(rows),
        'epe_px': float((epe * n_px).sum() / n_px.sum()),
        'epe_pair': float(epe.mean()),
        'epe_median': float(np.median(epe)),
        'fl': float((fl * n_px).sum() / n_px.sum()),
    }
    for name, _, _ in BINS:
        total = sum(float(r[name + '_sum']) for r in rows)
        count = sum(float(r[name + '_n']) for r in rows)
        out['epe_' + name] = total / count if count else float('nan')
    for name in ('mover', 'static'):
        if name + '_n' in rows[0]:
            total = sum(float(r[name + '_sum']) for r in rows)
            count = sum(float(r[name + '_n']) for r in rows)
            out['epe_' + name] = total / count if count else float('nan')
    if 'searaft' in rows[0]:
        out['searaft_share'] = float(np.mean([float(r['searaft']) for r in rows]))
    if 'flownets' in rows[0]:
        out['flownets_share'] = float(np.mean([float(r['flownets']) for r in rows]))
    if 'time_ms' in rows[0]:
        times = np.array([float(r['time_ms']) for r in rows])
        out['time_mean'] = float(times.mean())
        out['time_median'] = float(np.median(times))
        out['time_p95'] = float(np.percentile(times, 95))
    return out
