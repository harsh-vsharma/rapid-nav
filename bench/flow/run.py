"""
Run routing variants over MPI-Sintel and write per-pair results.

Example (one pass, the robot camera's size, the router and its controls on the GPU):

    python bench/flow/run.py --sintel data/sintel --pass clean --res 640x480 \
        --variants V1,V2,V3,V6,V8,V9 --device cuda --out results/clean_640

Writes <out>/per_pair.csv (one row per variant and pair), <out>/summary.json (aggregates per
variant) and <out>/run.json (settings, versions, hardware, checkpoints with SHA-256).
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for _path in (HERE, HERE.parents[1] / 'src' / 'rapid_nav_perception'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import metrics  # noqa: E402
import robot  # noqa: E402
import sintel  # noqa: E402
import variants as V  # noqa: E402

COLUMNS = ['pass', 'res', 'variant', 'scene', 'pair', 'ran', 'searaft', 'flownets', 'time_ms',
           'epe', 'fl', 'n_px'] + ['{}_{}'.format(b[0], s) for b in metrics.BINS
                                   for s in ('sum', 'n')]
ROBOT_COLUMNS = ['mover_sum', 'mover_n', 'static_sum', 'static_n', 'gyro_px', 'onset']


def parse_args(argv=None):
    """Return the command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--sintel', help='Sintel root (holds training/)')
    src.add_argument('--robot', help='robot flow set root (bench/flow/robot.py layout)')
    p.add_argument('--pass', dest='pass_name', choices=sintel.PASSES, default='clean')
    p.add_argument('--scenes', default='all',
                   help="'all', 'timing' (the CPU timing subset) or a comma list")
    p.add_argument('--variants', default='all', help="comma list of ids or groups, or 'all'")
    p.add_argument('--seeds', type=int, default=20, help='seeds of V8 when given as a group')
    p.add_argument('--res', default='640x480', help="'640x480' (width x height) or 'native'")
    p.add_argument('--device', default='cuda')
    p.add_argument('--threads', type=int, default=0, help='PyTorch threads (0: default)')
    p.add_argument('--amp', action='store_true', help='fp16 autocast and TF32 (default fp32)')
    p.add_argument('--flownets', required=True, help='flownets_EPE1.951.pth.tar')
    p.add_argument('--searaft', default='Tartan-C-T432x960-S', help='name or checkpoint path')
    p.add_argument('--raft', required=True, help='raft_small C_T_V2 state dict')
    p.add_argument('--warmup', type=int, default=10, help='warm-up pairs (not counted)')
    p.add_argument('--commit', default='', help='source commit, recorded in run.json')
    p.add_argument('--out', required=True)
    return p.parse_args(argv)


def pick_scenes(root, pass_name, spec, data=sintel):
    """Return the scene list for 'all', 'timing' or a comma list."""
    if spec == 'all' or (spec == 'timing' and data is robot):
        return data.list_scenes(root, pass_name)
    if spec == 'timing':
        return list(sintel.TIMING_SCENES)
    return [s.strip() for s in spec.split(',') if s.strip()]


def main(argv=None):
    """Run the benchmark."""
    args = parse_args(argv)
    from nets import environment, Nets

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, root = (robot, args.robot) if args.robot else (sintel, args.sintel)
    if args.robot:
        args.pass_name = 'robot'
    size = sintel.parse_res(args.res)
    width = size[1] if size else sintel.NATIVE[1]
    gate_scale = width / 640.0
    requested = V.expand(args.variants, seeds=args.seeds)
    if 'V5' in requested:
        print('V5 (NeuFlow v2) skipped: no checkpoint loaded', flush=True)
        requested.remove('V5')
    plan = V.order(requested)
    scenes = pick_scenes(root, args.pass_name, args.scenes, data)
    metrics_fn = robot.pair_metrics if args.robot else metrics.pair_metrics
    columns = COLUMNS + (ROBOT_COLUMNS if args.robot else [])

    started = time.time()
    nets = Nets(args.device, args.flownets, args.searaft, args.raft, amp=args.amp,
                threads=args.threads)
    policies = {v: V.build(v, nets, gate_scale) for v in plan}
    run_info = {
        'data': 'robot' if args.robot else 'sintel', 'pass': args.pass_name, 'res': args.res,
        'gate_scale': gate_scale, 'scenes': scenes,
        'variants': plan, 'requested': requested, 'device': args.device, 'amp': args.amp,
        'warmup_pairs': args.warmup, 'commit': args.commit, 'argv': sys.argv[1:],
        'resize': 'bilinear (half-pixel centres, no antialias) for frames and GT flow; '
                  'GT flow scaled by the size ratio',
        'checkpoints': nets.checkpoints, 'env': environment(args.device),
    }
    (out / 'run.json').write_text(json.dumps(run_info, indent=2))

    all_rows = {v: [] for v in plan}
    with open(out / 'per_pair.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for k, scene in enumerate(scenes):
            frames, flows = data.load_scene(root, args.pass_name, scene, size)
            info = robot.scene_info(root, scene) if args.robot else None
            rates = (V.gyro_rates(info['focal'], info['gyro'], info['dt'])
                     if info else None)
            if k == 0 and args.warmup:
                nets.warm_up(frames, args.warmup)
            done = {}
            for v in plan:
                policy = policies[v]
                if isinstance(policy, V.Schedule):
                    policy.set_mask(V.schedule_mask(v, scene, len(flows), done))
                if isinstance(policy, V.GyroRouter):
                    if rates is None:
                        raise ValueError('V12 needs the gyro: robot set only')
                    policy.set_rates(rates)
                rows = V.run_scene(policy, frames, flows, nets.clock, metrics_fn)
                if info:
                    onset = set(info['onset_pairs'])
                    for row in rows:
                        row['gyro_px'] = float(rates[row['pair']])
                        row['onset'] = int(row['pair'] in onset)
                done[v] = rows
                for row in rows:
                    row.update({'pass': args.pass_name, 'res': args.res, 'variant': v,
                                'scene': scene})
                    writer.writerow(row)
                all_rows[v].extend(rows)
            stream.flush()
            print('{} {} pairs, {:.0f} s'.format(scene, len(flows), time.time() - started),
                  flush=True)

    summary = {v: metrics.aggregate(rows) for v, rows in all_rows.items()}
    run_info['seconds'] = time.time() - started
    (out / 'run.json').write_text(json.dumps(run_info, indent=2))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    for v in plan:
        s = summary[v]
        print('{:12s} EPE {:6.3f}  Fl {:5.3f}  SEA {:4.2f}  {:7.1f} ms'.format(
            v, s['epe_px'], s['fl'], s['searaft_share'], s['time_mean']), flush=True)


if __name__ == '__main__':
    main()
