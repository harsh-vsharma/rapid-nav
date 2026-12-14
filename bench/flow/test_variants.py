"""Tests of the routing variants with stub networks (constant flows per frame)."""

import numpy as np
import pytest

from metrics import aggregate, pair_metrics
from rapid_nav_perception.frame_route import FrameRouter
import variants as V

H, W = 16, 24


def frame(i):
    """Return a frame whose pixels hold its index (the stubs read it back)."""
    return np.full((H, W, 3), i, np.uint8)


def uniform(dx):
    """Return an (H, W, 2) flow moving dx px to the right."""
    flow = np.zeros((H, W, 2), np.float32)
    flow[..., 0] = dx
    return flow


class StubStream:
    """A stream returning speeds[i] for the pair starting at frame i; logs continuations."""

    def __init__(self, speeds):
        """Keep the scripted speeds."""
        self.speeds = speeds
        self.last = None
        self.log = []

    def reset(self):
        """Forget the last frame."""
        self.last = None

    def compute(self, prev, curr):
        """Return the scripted flow; record (pair, continued)."""
        i = int(prev[0, 0, 0])
        self.log.append((i, self.last is not None and np.array_equal(self.last, prev)))
        self.last = curr
        return uniform(self.speeds[i])


class StubNets:
    """FlowNetS reads fn_speeds, SEA-RAFT reads sr_speeds; counts calls."""

    def __init__(self, fn_speeds, sr_speeds):
        """Keep the scripts."""
        self.fn_speeds, self.sr_speeds = fn_speeds, sr_speeds
        self.streams = []
        self.calls = {'F': 0, 'C': 0, 'R': 0}
        self.neuflow = None

    def flownets(self, prev, curr):
        """FlowNetS stub."""
        self.calls['F'] += 1
        return uniform(self.fn_speeds[int(prev[0, 0, 0])])

    def cold(self, prev, curr):
        """Cold SEA-RAFT stub."""
        self.calls['C'] += 1
        return uniform(self.sr_speeds[int(prev[0, 0, 0])])

    def raft(self, prev, curr):
        """RAFT stub."""
        self.calls['R'] += 1
        return uniform(0.0)

    def new_stream(self, warm=True, **_):
        """Return a new stub stream."""
        stream = StubStream(self.sr_speeds)
        self.streams.append(stream)
        return stream


def clock():
    """A fake clock."""
    return 0.0


# A scene: calm, onset at pair 3, fast 3-5, calm again from 6
FN = [1, 1, 1, 12, 12, 12, 1, 1, 1, 1]
SR = [1, 1, 1, 11, 11, 11, 1, 1, 1, 1]
GT = [uniform(s) for s in SR]
FRAMES = [frame(i) for i in range(len(GT) + 1)]


def run(variant, nets, done=None):
    """Run one variant on the scripted scene."""
    policy = V.build(variant, nets)
    if isinstance(policy, V.Schedule):
        policy.set_mask(V.schedule_mask(variant, 'alley_1', len(GT), done or {}))
    return V.run_scene(policy, FRAMES, GT, clock, pair_metrics)


def test_v6_reproduces_the_router_decisions():
    """V6's ran column matches FrameRouter driven directly with the same networks."""
    rows = run('V6', StubNets(FN, SR))
    nets = StubNets(FN, SR)
    stream = nets.new_stream()
    router = FrameRouter(nets.flownets, stream.compute, disp_px=10.0, frac=0.3)
    expected = []
    for i in range(len(GT)):
        hard = router.hard
        router.compute(FRAMES[i], FRAMES[i + 1])
        expected.append('S' if hard else ('F+S' if router.rechecked else 'F'))
    assert [r['ran'] for r in rows] == expected
    assert expected == ['S', 'F', 'F', 'F+S', 'S', 'S', 'S', 'F', 'F', 'F']
    assert sum(r['searaft'] for r in rows) == 5


def test_v6_stream_continues_only_on_consecutive_searaft_pairs():
    """Pair 3 is a recheck (keyframe); pairs 4 and 5 continue the stream."""
    nets = StubNets(FN, SR)
    run('V6', nets)
    assert nets.streams[0].log == [(0, False), (3, False), (4, True), (5, True), (6, True)]


def test_v8_hits_v6_share_and_differs_by_seed():
    """Every V8 seed runs SEA-RAFT on exactly as many pairs as V6."""
    done = {'V6': run('V6', StubNets(FN, SR))}
    masks = []
    for seed in range(5):
        rows = run('V8s{}'.format(seed), StubNets(FN, SR), done)
        assert sum(r['searaft'] for r in rows) == 5
        assert sum(r['flownets'] for r in rows) == 5
        masks.append(tuple(r['searaft'] for r in rows))
    assert len(set(masks)) > 1
    again = run('V8s0', StubNets(FN, SR), done)
    assert tuple(r['searaft'] for r in again) == masks[0]


def test_v9_oracle_picks_largest_gains():
    """V9m: SEA-RAFT on the m pairs where FlowNetS loses most; V9u: wherever it wins."""
    done = {'V6': run('V6', StubNets(FN, SR)),
            'V1': run('V1', StubNets(FN, SR)), 'V2': run('V2', StubNets(FN, SR))}
    rows = run('V9m', StubNets(FN, SR), done)
    on = [r['pair'] for r in rows if r['searaft']]
    assert {3, 4, 5} <= set(on) and len(on) == 5     # the other two are ties at gain 0
    assert aggregate(rows)['epe_px'] == pytest.approx(0.0)
    unconstrained = run('V9u', StubNets(FN, SR), done)
    assert [r['pair'] for r in unconstrained if r['searaft']] == [3, 4, 5]


def test_v7_every_kth_pair_and_expansion():
    """V7k3 runs SEA-RAFT on pairs 0, 3, 6, 9; group ids expand."""
    rows = run('V7k3', StubNets(FN, SR))
    assert [r['pair'] for r in rows if r['searaft']] == [0, 3, 6, 9]
    assert len(V.expand('V10')) == 20 and len(V.expand('V8', seeds=20)) == 20
    assert V.expand('V7,V7k2') == ['V7k2', 'V7k3', 'V7k4']
    assert V.order(['V8s0', 'V1']) == ['V6', 'V1', 'V8s0']


def test_v11_ablations():
    """V11a lags by one pair; V11b re-runs fast FlowNetS pairs on cold SEA-RAFT."""
    rows = run('V11a', StubNets(FN, SR))
    assert [r['ran'] for r in rows] == ['S', 'F', 'F', 'F', 'S', 'S', 'S', 'F', 'F', 'F']
    nets = StubNets(FN, SR)
    rows = run('V11b', nets)
    assert [r['ran'] for r in rows][2:7] == ['F', 'F+C', 'F+C', 'F+C', 'F']
    assert nets.calls['C'] == 3 and nets.calls['F'] == 10


def test_gate_scale_and_v10_parsing():
    """V10d5f0.2 builds a router with disp 5 px (x scale) and frac 0.2."""
    policy = V.build('V10d5f0.2', StubNets(FN, SR), gate_scale=1.6)
    assert policy.disp_px == pytest.approx(8.0) and policy.frac == pytest.approx(0.2)
    with pytest.raises(ValueError):
        V.build('V5', StubNets(FN, SR))


def test_gyro_gate_bypasses_flownets_on_fast_rotation():
    """V12: a predicted rotation above the gate goes straight to SEA-RAFT; else the router."""
    nets = StubNets(fn_speeds=[0.0] * 6, sr_speeds=[0.0, 0.0, 20.0, 0.0, 0.0, 0.0])
    policy = V.build('V12', nets)
    rates = V.gyro_rates(462.0, [0.0, 0.0, 1.0, 0.0, 0.0], [1 / 30.0] * 5)
    assert np.allclose(rates[2], 15.4)
    policy.set_rates(rates)
    frames = [frame(i) for i in range(6)]
    rows = V.run_scene(policy, frames, [uniform(0.0)] * 5, lambda: 0.0, pair_metrics)
    ran = [r['ran'] for r in rows]
    # pair 0: router's first pair (S); 1: calm (F); 2: gyro -> S without F; 3: router hard
    # after the fast SEA-RAFT flow -> S; 4: calm again -> F
    assert ran == ['S', 'F', 'S', 'S', 'F']
    assert nets.calls['F'] == 2


def test_valid_mask_in_pair_metrics():
    """Only valid pixels count; mover and static sums split them."""
    import robot
    gt = uniform(0.0)
    pred = uniform(0.0)
    pred[0, 0, 0] = 100.0
    valid = np.ones((H, W), bool)
    mover = np.zeros((H, W), bool)
    mover[1, 1] = True
    pred[1, 1, 0] = 2.0
    out = robot.pair_metrics(pred, robot.RobotGT(gt, valid, mover))
    assert np.isclose(out['epe'], 102.0 / (H * W))
    assert out['mover_n'] == 1 and np.isclose(out['mover_sum'], 2.0)
    valid[0, 0] = False
    out = robot.pair_metrics(pred, robot.RobotGT(gt, valid, mover))
    assert np.isclose(out['epe'], 2.0 / (H * W - 1)) and out['n_px'] == H * W - 1
