"""
Check that the CPU and the GPU give the same flows: mean EPE between them on a few pairs.

    python bench/flow/agree.py --sintel data/sintel --flownets F --raft R --pairs 20 --out o.json

Each network (FlowNetS, cold SEA-RAFT-S, streaming SEA-RAFT-S, RAFT-Small) runs on the same
pairs on both devices in fp32; the check passes when every mean difference is below --tol px.
"""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for _path in (HERE, HERE.parents[1] / 'src' / 'rapid_nav_perception'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import metrics  # noqa: E402
import sintel  # noqa: E402


def main(argv=None):
    """Run the check and write a JSON summary."""
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--sintel', required=True)
    p.add_argument('--pass', dest='pass_name', default='clean')
    p.add_argument('--scene', default=sintel.TIMING_SCENES[0])
    p.add_argument('--res', default='640x480')
    p.add_argument('--pairs', type=int, default=20)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--flownets', required=True)
    p.add_argument('--searaft', default='Tartan-C-T432x960-S')
    p.add_argument('--raft', required=True)
    p.add_argument('--tol', type=float, default=0.05)
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    from nets import Nets

    frames, _ = sintel.load_scene(args.sintel, args.pass_name, args.scene,
                                  sintel.parse_res(args.res))
    frames = frames[:args.pairs + 1]
    flows = {}
    for device in ('cpu', 'cuda'):
        nets = Nets(device, args.flownets, args.searaft, args.raft, threads=args.threads)
        stream = nets.new_stream()
        out = {'flownets': [], 'searaft_cold': [], 'searaft_stream': [], 'raft_small': []}
        for i in range(len(frames) - 1):
            a, b = frames[i], frames[i + 1]
            out['flownets'].append(nets.flownets(a, b))
            out['searaft_cold'].append(nets.cold(a, b))
            out['searaft_stream'].append(stream.compute(a, b))
            out['raft_small'].append(nets.raft(a, b))
        flows[device] = out
    result = {'scene': args.scene, 'pass': args.pass_name, 'res': args.res,
              'pairs': len(frames) - 1, 'tol_px': args.tol, 'networks': {}}
    for name in flows['cpu']:
        diffs = [float(metrics.epe_map(c, g).mean())
                 for c, g in zip(flows['cpu'][name], flows['cuda'][name])]
        result['networks'][name] = {'mean_epe_diff': sum(diffs) / len(diffs),
                                    'max_pair_diff': max(diffs)}
    result['passed'] = all(v['mean_epe_diff'] < args.tol for v in result['networks'].values())
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
