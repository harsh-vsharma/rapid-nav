"""
Routing variants as policies over one set of networks.

Every variant sees the same networks (an object with the attributes below) and differs only in
which network runs on each pair:

* nets.flownets(prev, curr): FlowNetS
* nets.cold(prev, curr): SEA-RAFT-S without state (4 iterations, no warm start)
* nets.new_stream(warm=True): a fresh streaming SEA-RAFT-S (compute(prev, curr), reset());
  a pair continues the stream only when its first frame is the stream's last frame
* nets.raft(prev, curr): RAFT-Small (12 iterations)
* nets.neuflow(prev, curr) or None: NeuFlow v2 (optional)

A policy has reset() (called at each scene start) and step(prev, curr) -> (flow, ran), where ran
names the networks that ran on the pair: F FlowNetS, S streaming SEA-RAFT, C cold SEA-RAFT,
R RAFT-Small, N NeuFlow, joined by '+' in order (F+S: FlowNetS ran, then SEA-RAFT on the
same pair).

Variant ids: V1 V2 V3 V4 V5 V6, V7k<k>, V8s<seed>, V9m (oracle at V6's share), V9u (oracle,
unconstrained), V10d<disp>f<frac>, V11a (gate on the previous pair's flow, no recheck), V11b
(gate on the current FlowNetS flow, cold SEA-RAFT, no stream), V11c (router, stream without
warm start), V12 (gyro gate: when the IMU predicts more than 10 px of rotational flow, the
pair goes straight to the SEA-RAFT stream; otherwise the router decides; robot set only). Gate
thresholds are given at 640x480 and scaled by the width (gate_scale).
"""

import zlib

import numpy as np
from rapid_nav_perception.frame_route import fast_share, FrameRouter

V6_DISP, V6_FRAC = 10.0, 0.3
V7_KS = (2, 3, 4)
V10_DISPS = (5.0, 7.5, 10.0, 15.0, 20.0)
V10_FRACS = (0.1, 0.2, 0.3, 0.5)
SEARAFT_TOKENS = ('S', 'C')
V12_DISP = 10.0


def uses_searaft(ran):
    """Return True when SEA-RAFT (streaming or cold) ran on the pair."""
    return any(t in SEARAFT_TOKENS for t in ran.split('+'))


def uses_flownets(ran):
    """Return True when FlowNetS ran on the pair."""
    return 'F' in ran.split('+')


def fmt(x):
    """Return a short number for ids: 10.0 -> '10', 7.5 -> '7.5'."""
    return '{:g}'.format(x)


def expand(spec, seeds=20):
    """
    Return the list of variant ids for a comma list such as 'V1,V3,V6,V7,V8' or 'all'.

    Group ids expand: V7 -> V7k2..V7k4, V8 -> V8s0..V8s<seeds-1>, V9 -> V9m, V9u,
    V10 -> the 20-point grid, V11 -> V11a, V11b, V11c. Single ids (V7k2, V8s3) pass through.
    """
    if spec == 'all':
        spec = 'V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11'
    out = []
    for item in (s.strip() for s in spec.split(',') if s.strip()):
        if item == 'V7':
            out += ['V7k{}'.format(k) for k in V7_KS]
        elif item == 'V8':
            out += ['V8s{}'.format(s) for s in range(seeds)]
        elif item == 'V9':
            out += ['V9m', 'V9u']
        elif item == 'V10':
            out += ['V10d{}f{}'.format(fmt(d), fmt(f)) for d in V10_DISPS for f in V10_FRACS]
        elif item == 'V11':
            out += ['V11a', 'V11b', 'V11c']
        else:
            out.append(item)
    seen = set()
    return [v for v in out if not (v in seen or seen.add(v))]


def needs(variant):
    """Return the variants whose per-scene results this one needs (run before it)."""
    if variant.startswith('V8') or variant == 'V9m':
        return ['V6'] + (['V1', 'V2'] if variant == 'V9m' else [])
    if variant == 'V9u':
        return ['V1', 'V2']
    return []


def order(variants):
    """Return the variants with their dependencies added and placed first."""
    out = []
    for v in variants:
        for dep in needs(v):
            if dep not in out:
                out.append(dep)
        if v not in out:
            out.append(v)
    first = [v for v in out if not needs(v)]
    return first + [v for v in out if needs(v)]


class Single:
    """One network on every pair."""

    def __init__(self, fn, token):
        """Run fn on every pair; token names it in ran."""
        self.fn, self.token = fn, token

    def reset(self):
        """Nothing to forget."""

    def step(self, prev, curr):
        """Return (flow, token)."""
        return self.fn(prev, curr), self.token


class StreamEvery:
    """Streaming SEA-RAFT on every pair (V3)."""

    def __init__(self, nets):
        """Make a stream."""
        self.stream = nets.new_stream()

    def reset(self):
        """Start a new stream."""
        self.stream.reset()

    def step(self, prev, curr):
        """Return (flow, 'S')."""
        return self.stream.compute(prev, curr), 'S'


class Router:
    """FrameRouter (recheck gate) over FlowNetS and a stream (V6, V10, V11c)."""

    def __init__(self, nets, disp_px, frac, warm=True):
        """Keep the networks and the gate; the router is rebuilt at each scene start."""
        self.nets, self.disp_px, self.frac = nets, disp_px, frac
        self.stream = nets.new_stream(warm=warm)
        self.router = None

    def reset(self):
        """New router state and a new stream: the scene's first pair goes to SEA-RAFT."""
        self.stream.reset()
        self.router = FrameRouter(self.nets.flownets, self.stream.compute,
                                  disp_px=self.disp_px, frac=self.frac)

    def step(self, prev, curr):
        """Return (flow, 'S' | 'F' | 'F+S')."""
        hard = self.router.hard
        flow = self.router.compute(prev, curr)
        if hard:
            return flow, 'S'
        return flow, 'F+S' if self.router.rechecked else 'F'


class GyroRouter(Router):
    """
    V12: the router, plus a gyro gate in front of it.

    set_rates gives, per pair of the scene, the rotational flow the IMU predicts (f |w_z| dt,
    in px). Above gyro_px the pair runs on the SEA-RAFT stream directly (no FlowNetS pass) and
    the router's state follows that flow, exactly as after its own SEA-RAFT pass.
    """

    def __init__(self, nets, disp_px, frac, gyro_px):
        """Keep the router settings and the gyro threshold."""
        super().__init__(nets, disp_px, frac)
        self.gyro_px = float(gyro_px)
        self.rates = None
        self.i = 0

    def set_rates(self, rates):
        """Set the scene's predicted rotational flow per pair (px)."""
        self.rates = np.asarray(rates, float)

    def reset(self):
        """New router and stream; back to the scene's first pair."""
        super().reset()
        self.i = 0

    def step(self, prev, curr):
        """Return (flow, 'S' | 'F' | 'F+S')."""
        rate = self.rates[self.i]
        self.i += 1
        if rate > self.gyro_px:
            flow = self.stream.compute(prev, curr)
            self.router.hard = fast_share(flow, self.disp_px, self.router.step) > self.frac
            self.router.last_ran, self.router.rechecked = 'searaft', False
            return flow, 'S'
        return super().step(prev, curr)


def gyro_rates(focal, gyro, dt):
    """Return the predicted rotational flow f |w_z| dt per pair (px)."""
    return float(focal) * np.abs(np.asarray(gyro, float)) * np.asarray(dt, float)


class Schedule:
    """SEA-RAFT stream on the pairs of a mask, FlowNetS on the others (V7, V8, V9)."""

    def __init__(self, nets):
        """Make a stream; the mask is set per scene with set_mask."""
        self.nets = nets
        self.stream = nets.new_stream()
        self.mask = None
        self.i = 0

    def set_mask(self, mask):
        """Set the scene's boolean mask (True: SEA-RAFT)."""
        self.mask = np.asarray(mask, bool)

    def reset(self):
        """Start a new stream at the scene's first pair."""
        self.stream.reset()
        self.i = 0

    def step(self, prev, curr):
        """Return (flow, 'S' | 'F') following the mask."""
        on = bool(self.mask[self.i])
        self.i += 1
        if on:
            return self.stream.compute(prev, curr), 'S'
        return self.nets.flownets(prev, curr), 'F'


class PrevGate:
    """V11a: the previous pair's flow decides; no recheck. First pair: SEA-RAFT."""

    def __init__(self, nets, disp_px, frac):
        """Keep the networks and the gate."""
        self.nets, self.disp_px, self.frac = nets, disp_px, frac
        self.stream = nets.new_stream()
        self.fast = True

    def reset(self):
        """New stream; the first pair goes to SEA-RAFT."""
        self.stream.reset()
        self.fast = True

    def step(self, prev, curr):
        """Return (flow, 'S' | 'F')."""
        if self.fast:
            flow, ran = self.stream.compute(prev, curr), 'S'
        else:
            flow, ran = self.nets.flownets(prev, curr), 'F'
        self.fast = fast_share(flow, self.disp_px) > self.frac
        return flow, ran


class FlowNetSGate:
    """V11b: FlowNetS on every pair; when its flow is fast, cold SEA-RAFT re-runs the pair."""

    def __init__(self, nets, disp_px, frac):
        """Keep the networks and the gate."""
        self.nets, self.disp_px, self.frac = nets, disp_px, frac

    def reset(self):
        """No state."""

    def step(self, prev, curr):
        """Return (flow, 'F' | 'F+C')."""
        flow = self.nets.flownets(prev, curr)
        if fast_share(flow, self.disp_px) <= self.frac:
            return flow, 'F'
        return self.nets.cold(prev, curr), 'F+C'


def build(variant, nets, gate_scale=1.0):
    """Return the policy of a variant id (Schedule ones still need set_mask per scene)."""
    disp, frac = V6_DISP * gate_scale, V6_FRAC
    if variant == 'V1':
        return Single(nets.flownets, 'F')
    if variant == 'V2':
        return Single(nets.cold, 'C')
    if variant == 'V3':
        return StreamEvery(nets)
    if variant == 'V4':
        return Single(nets.raft, 'R')
    if variant == 'V5':
        if getattr(nets, 'neuflow', None) is None:
            raise ValueError('V5 needs NeuFlow v2, which is not loaded')
        return Single(nets.neuflow, 'N')
    if variant == 'V6':
        return Router(nets, disp, frac)
    if variant.startswith('V7k') or variant.startswith('V8s') or variant.startswith('V9'):
        return Schedule(nets)
    if variant.startswith('V10d'):
        d, f = variant[4:].split('f')
        return Router(nets, float(d) * gate_scale, float(f))
    if variant == 'V11a':
        return PrevGate(nets, disp, frac)
    if variant == 'V11b':
        return FlowNetSGate(nets, disp, frac)
    if variant == 'V11c':
        return Router(nets, disp, frac, warm=False)
    if variant == 'V12':
        return GyroRouter(nets, disp, frac, V12_DISP * gate_scale)
    raise ValueError('unknown variant {!r}'.format(variant))


def scene_seed(seed, scene):
    """Return a numpy Generator for a seed and a scene name (stable across runs)."""
    return np.random.default_rng([int(seed), zlib.crc32(scene.encode('utf-8'))])


def schedule_mask(variant, scene, n_pairs, done):
    """
    Return the SEA-RAFT mask of a Schedule variant on a scene.

    done maps variant ids to this scene's rows (dicts with 'ran' and 'epe'), in pair order.
    V7k<k>: every k-th pair from the first. V8s<seed>: as many random pairs as V6 ran SEA-RAFT
    on. V9m: the same number of pairs, those with the largest EPE(V1) - EPE(V2). V9u: the pairs
    where EPE(V2) < EPE(V1).
    """
    mask = np.zeros(n_pairs, bool)
    if variant.startswith('V7k'):
        mask[::int(variant[3:])] = True
        return mask
    if variant.startswith('V8s') or variant == 'V9m':
        m = sum(uses_searaft(r['ran']) for r in done['V6'])
        if variant.startswith('V8s'):
            mask[scene_seed(int(variant[3:]), scene).choice(n_pairs, m, replace=False)] = True
            return mask
    e1 = np.array([r['epe'] for r in done['V1']])
    e2 = np.array([r['epe'] for r in done['V2']])
    if variant == 'V9m':
        mask[np.argsort(-(e1 - e2), kind='stable')[:m]] = True
        return mask
    if variant == 'V9u':
        return e2 < e1
    raise ValueError('{} is not a schedule variant'.format(variant))


def run_scene(policy, frames, flows, clock, metrics_fn):
    """
    Run a policy over a scene in sequence order; return per-pair rows.

    clock() returns seconds after synchronising the device; the time of a pair covers the
    policy's whole step (networks and gate). metrics_fn(pred, gt) gives the metric dict.
    """
    policy.reset()
    rows = []
    for i in range(len(flows)):
        t0 = clock()
        flow, ran = policy.step(frames[i], frames[i + 1])
        t1 = clock()
        row = {'pair': i, 'ran': ran, 'searaft': int(uses_searaft(ran)),
               'flownets': int(uses_flownets(ran)), 'time_ms': 1000.0 * (t1 - t0)}
        row.update(metrics_fn(flow, flows[i]))
        rows.append(row)
    return rows
