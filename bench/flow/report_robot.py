"""
Tables of the robot-camera flow set.

    python bench/flow/report_robot.py --runs experiments/flow_robot

expects gpu_robot/ and cpu_timing/ (run.py --robot) under --runs. Writes table_robot.tex
(the S15 main-table columns for the one robot set, plus EPE on mover and static pixels, the
p95 per-pair EPE over the 10 pairs after each turn onset and GPU p95 ms),
table_robot_ablation.tex (V10 grid, V11, V12) and summary_robot.json.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from metrics import aggregate
from report import cell, fold_seeds, get, METRICS, NAMES, num

ROWS = ['V1', 'V2', 'V3', 'V4', 'V6', 'V12', 'V7k2', 'V7k3', 'V7k4', 'V8', 'V9m', 'V9u']
NAMES = dict(NAMES, V12='Router + gyro gate (V12)')
EXTRA = ('epe_mover', 'epe_static', 'onset_p95', 'onset_mean', 'onset_pairs')


def onset_stats(per_pair):
    """Return {variant: {onset_p95, onset_mean, onset_pairs}} from a per_pair.csv."""
    by = {}
    with open(per_pair, newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('onset') == '1':
                by.setdefault(row['variant'], []).append(float(row['epe']))
    return {v: {'onset_p95': float(np.percentile(e, 95)), 'onset_mean': float(np.mean(e)),
                'onset_pairs': len(e)} for v, e in by.items()}


SUBSETS = {'all': lambda scene: True,
           'arena': lambda scene: 'warehouse' not in scene,
           'warehouse': lambda scene: 'warehouse' in scene}


def load_run(folder, subset='all'):
    """Return the summary of a run's scenes in a subset, with onset statistics and V8 folded."""
    folder = Path(folder)
    keep = SUBSETS[subset]
    by = {}
    with open(folder / 'per_pair.csv', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if keep(r['scene'])]
    for r in rows:
        by.setdefault(r['variant'], []).append(r)
    summary = {v: aggregate(rs) for v, rs in by.items()}
    tmp = folder / '.subset.csv'
    with open(tmp, 'w', newline='') as stream:
        if rows:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    stats = onset_stats(tmp)
    tmp.unlink()
    for v, extra in stats.items():
        summary.setdefault(v, {}).update(extra)
    seeds = [s for k, s in summary.items() if k.startswith('V8s')]
    fold_seeds(summary)
    if seeds:
        for m in EXTRA:
            if m in seeds[0]:
                vals = [s[m] for s in seeds]
                summary['V8'][m] = float(np.mean(vals))
                summary['V8_sd'][m] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return summary


def table_robot(gpu, cpu, path):
    """Write the main robot table."""
    rows = []
    for v in ROWS:
        if v not in gpu:
            continue
        cpu_v = 'V8s0' if v == 'V8' else v
        cells = [NAMES.get(v, v), cell(gpu, v, 'epe_px'), cell(gpu, v, 'fl', pct=True),
                 cell(gpu, v, 'epe_s0_10'), cell(gpu, v, 'epe_s10_40'), cell(gpu, v, 'epe_s40p'),
                 cell(gpu, v, 'epe_mover'), cell(gpu, v, 'epe_static'),
                 cell(gpu, v, 'onset_p95'), cell(gpu, v, 'searaft_share', pct=True),
                 cell(gpu, v, 'time_mean', 1), cell(gpu, v, 'time_p95', 1),
                 num(get(cpu, cpu_v, 'time_mean'), 0), num(get(cpu, cpu_v, 'time_p95'), 0)]
        rows.append(' & '.join(cells) + r' \\')
    head = (r'\begin{tabular}{l rrrrr rr r r rr rr}' '\n' r'\toprule' '\n'
            r'Method & EPE & Fl\% & $s_{<10}$ & $s_{10-40}$ & $s_{>40}$ & mover & static & '
            r'onset p95 & SEA\% & GPU ms & p95 & CPU ms & p95 \\' '\n' r'\midrule')
    Path(path).write_text('\n'.join([head] + rows + [r'\bottomrule', r'\end{tabular}']) + '\n')


def table_ablation(gpu, path):
    """Write V6, the V10 grid, V11a-c and V12: EPE, onset p95, SEA share, GPU ms."""
    ids = ['V6'] + sorted(k for k in gpu if k.startswith('V10d')) + ['V11a', 'V11b', 'V11c',
                                                                     'V12']
    rows = []
    for v in ids:
        if v not in gpu:
            continue
        rows.append(' & '.join([NAMES.get(v, v), cell(gpu, v, 'epe_px'),
                                cell(gpu, v, 'onset_p95'), cell(gpu, v, 'searaft_share', pct=True),
                                cell(gpu, v, 'time_mean', 1)]) + r' \\')
    head = (r'\begin{tabular}{l rrrr}' '\n' r'\toprule' '\n'
            r'Variant & EPE & onset p95 & SEA\% & GPU ms \\' '\n' r'\midrule')
    Path(path).write_text('\n'.join([head] + rows + [r'\bottomrule', r'\end{tabular}']) + '\n')


def main(argv=None):
    """Write the tables and the merged summary."""
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--runs', required=True)
    args = p.parse_args(argv)
    runs = Path(args.runs)
    cpu = load_run(runs / 'cpu_timing') if (runs / 'cpu_timing').is_dir() else {}
    keep = METRICS + EXTRA + ('pairs', 'epe_pair', 'epe_median')
    out = {'cpu_timing': {v: {m: s[m] for m in keep if m in s} for v, s in cpu.items()}}
    for subset in SUBSETS:
        gpu = load_run(runs / 'gpu_robot', subset)
        suffix = '' if subset == 'all' else '_' + subset
        table_robot(gpu, cpu, runs / 'table_robot{}.tex'.format(suffix))
        table_ablation(gpu, runs / 'table_robot_ablation{}.tex'.format(suffix))
        out['gpu_robot_' + subset] = {v: {m: s[m] for m in keep if m in s}
                                      for v, s in gpu.items()}
        print('--', subset)
        show(gpu)
    (runs / 'summary_robot.json').write_text(json.dumps(out, indent=2))


def show(gpu):
    """Print the main rows."""
    for v in ROWS:
        if v in gpu:
            print('{:5s} EPE {:6.3f} mover {:6.3f} static {:6.3f} onset p95 {:6.2f} SEA {:5.1%} '
                  '{:5.1f} ms'.format(v, get(gpu, v, 'epe_px'), get(gpu, v, 'epe_mover'),
                                      get(gpu, v, 'epe_static'), get(gpu, v, 'onset_p95'),
                                      get(gpu, v, 'searaft_share'), get(gpu, v, 'time_mean')))


if __name__ == '__main__':
    main()
