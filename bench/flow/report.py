"""
Tables and figures from benchmark runs.

    python bench/flow/report.py --runs experiments/flow_bench

expects run folders written by run.py under --runs: gpu_clean_640x480, gpu_final_640x480 (and
optionally gpu_clean_native, gpu_final_native) and cpu_timing (clean pass, timing subset),
each with summary.json and run.json. Writes table_main.tex, table_ablation.tex, pareto.pdf,
share_vs_epe.pdf and summary_all.json into --runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

NAMES = {
    'V1': 'FlowNetS', 'V2': 'SEA-RAFT-S, cold', 'V3': 'SEA-RAFT-S, stream', 'V4': 'RAFT-Small',
    'V5': 'NeuFlow v2', 'V6': 'Router (ours)', 'V7k2': 'Keyframe, $k=2$',
    'V7k3': 'Keyframe, $k=3$', 'V7k4': 'Keyframe, $k=4$', 'V8': 'Random, same share',
    'V9m': 'Oracle, same share$^\\dagger$',
    'V9u': 'Oracle, unconstrained$^\\dagger$', 'V11a': 'Gate on previous flow (no recheck)',
    'V11b': 'Gate on FlowNetS flow, no stream', 'V11c': 'Router, stream without warm start',
}
MAIN = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7k2', 'V7k3', 'V7k4', 'V8', 'V9m', 'V9u']
METRICS = ('epe_px', 'fl', 'epe_s0_10', 'epe_s10_40', 'epe_s40p', 'searaft_share',
           'flownets_share', 'time_mean', 'time_median', 'time_p95')


def load(runs):
    """Return {run folder name: summary dict} for every folder with a summary.json."""
    out = {}
    for path in sorted(Path(runs).glob('*/summary.json')):
        out[path.parent.name] = json.loads(path.read_text())
    return out


def fold_seeds(summary):
    """Add 'V8' (mean) and 'V8_sd' over the V8s<seed> entries of a summary; return it."""
    seeds = [v for k, v in summary.items() if k.startswith('V8s')]
    if seeds:
        summary['V8'] = {m: float(np.mean([s[m] for s in seeds])) for m in METRICS
                         if m in seeds[0]}
        summary['V8_sd'] = {m: float(np.std([s[m] for s in seeds], ddof=1))
                            if len(seeds) > 1 else 0.0 for m in METRICS if m in seeds[0]}
        summary['V8']['seeds'] = len(seeds)
    return summary


def get(summary, variant, metric):
    """Return a metric or nan."""
    return summary.get(variant, {}).get(metric, float('nan'))


def num(x, digits=2, pct=False):
    """Format a number for LaTeX (-- for nan)."""
    if x is None or not np.isfinite(x):
        return '--'
    return '{:.{}f}'.format(100 * x if pct else x, 1 if pct else digits)


def pm(mean, sd, digits=2, pct=False):
    """Format mean ± sd."""
    if not np.isfinite(sd) or sd * (100 if pct else 1) < 0.5 * 10 ** -(1 if pct else digits):
        return num(mean, digits, pct)
    return '{}$\\pm${}'.format(num(mean, digits, pct), num(sd, digits, pct))


def cell(summary, variant, metric, digits=2, pct=False):
    """Format a table cell; V8 gets ± sd."""
    if variant == 'V8':
        return pm(get(summary, 'V8', metric), get(summary, 'V8_sd', metric), digits, pct)
    return num(get(summary, variant, metric), digits, pct)


def table_main(s, res, path):
    """Write the main table (both passes at one resolution)."""
    clean, final = s.get('gpu_clean_' + res, {}), s.get('gpu_final_' + res, {})
    cpu = s.get('cpu_timing', {})
    rows = []
    for v in MAIN:
        if v not in clean and v not in final:
            continue
        cpu_v = 'V8s0' if v == 'V8' else v
        cells = [NAMES.get(v, v)]
        for summ in (clean, final):
            cells += [cell(summ, v, 'epe_px'), cell(summ, v, 'fl', pct=True),
                      cell(summ, v, 'epe_s0_10'), cell(summ, v, 'epe_s10_40'),
                      cell(summ, v, 'epe_s40p')]
        cells += [cell(clean, v, 'searaft_share', pct=True), cell(clean, v, 'time_mean', 1),
                  num(get(cpu, cpu_v, 'time_mean'), 0)]
        rows.append(' & '.join(cells) + r' \\')
    head = (r'\begin{tabular}{l rrrrr rrrrr rrr}' '\n' r'\toprule' '\n'
            r' & \multicolumn{5}{c}{Clean} & \multicolumn{5}{c}{Final} & & & \\'
            '\n' r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}' '\n'
            r'Method & EPE & Fl\% & $s_{<10}$ & $s_{10-40}$ & $s_{>40}$ & EPE & Fl\% & '
            r'$s_{<10}$ & $s_{10-40}$ & $s_{>40}$ & SEA\% & GPU ms & CPU ms \\'
            '\n' r'\midrule')
    tail = r'\bottomrule' '\n' r'\end{tabular}'
    Path(path).write_text('\n'.join([head] + rows + [tail]) + '\n')


def pareto_mask(x, y):
    """Return a mask of the points not dominated (lower x and lower y are better)."""
    x, y = np.asarray(x), np.asarray(y)
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        dominated = (x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i]))
        keep[i] = not dominated.any()
    return keep


def v10_points(clean, final, cpu):
    """Return the V10 grid as a list of dicts with disp, frac and metrics."""
    out = []
    for v in (k for k in clean if k.startswith('V10d')):
        d, f = v[4:].split('f')
        out.append({'id': v, 'disp': float(d), 'frac': float(f),
                    'epe_clean': get(clean, v, 'epe_px'), 'epe_final': get(final, v, 'epe_px'),
                    'share': get(clean, v, 'searaft_share'),
                    'gpu_ms': get(clean, v, 'time_mean'), 'cpu_ms': get(cpu, v, 'time_mean')})
    return sorted(out, key=lambda p: (p['disp'], p['frac']))


def table_ablation(s, path):
    """Write the V10 Pareto points and the V11 ablations (640x480)."""
    clean, final = s.get('gpu_clean_640x480', {}), s.get('gpu_final_640x480', {})
    cpu = s.get('cpu_timing', {})
    points = v10_points(clean, final, cpu)
    x = [p['cpu_ms'] if np.isfinite(p['cpu_ms']) else p['gpu_ms'] for p in points]
    keep = pareto_mask(x, [p['epe_clean'] for p in points]) if points else []
    rows = [r'\multicolumn{6}{l}{\emph{Gate sweep, Pareto-optimal points}} \\']
    for p, k in zip(points, keep):
        if k:
            mark = ' (default)' if (p['disp'], p['frac']) == (10.0, 0.3) else ''
            rows.append('$d={:g}$, $f={:g}${} & {} & {} & {} & {} & {} \\\\'.format(
                p['disp'], p['frac'], mark, num(p['epe_clean']), num(p['epe_final']),
                num(p['share'], pct=True), num(p['gpu_ms'], 1), num(p['cpu_ms'], 0)))
    rows.append(r'\midrule' '\n' r'\multicolumn{6}{l}{\emph{Ablations}} \\')
    for v in ('V6', 'V11a', 'V11b', 'V11c'):
        if v in clean:
            rows.append('{} & {} & {} & {} & {} & {} \\\\'.format(
                NAMES[v], cell(clean, v, 'epe_px'), cell(final, v, 'epe_px'),
                cell(clean, v, 'searaft_share', pct=True), cell(clean, v, 'time_mean', 1),
                num(get(cpu, v, 'time_mean'), 0)))
    head = (r'\begin{tabular}{l rrrrr}' '\n' r'\toprule' '\n'
            r'Setting & EPE clean & EPE final & SEA\% & GPU ms & CPU ms \\' '\n' r'\midrule')
    Path(path).write_text('\n'.join([head] + rows + [r'\bottomrule', r'\end{tabular}']) + '\n')
    return points, keep


def style():
    """Serif fonts, small sizes, vector output readable at column width."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif', 'Times'],
                         'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    return plt


SINGLE = {'V1': ('s', '#7f7f7f'), 'V2': ('D', '#9467bd'), 'V3': ('^', '#1f77b4'),
          'V4': ('v', '#8c564b'), 'V5': ('P', '#e377c2')}


def plot_pareto(s, path):
    """EPE (clean, 640x480) against CPU time per pair."""
    plt = style()
    clean, cpu = s.get('gpu_clean_640x480', {}), s.get('cpu_timing', {})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    pts = v10_points(clean, {}, cpu)
    if pts:
        x = np.array([p['cpu_ms'] for p in pts])
        y = np.array([p['epe_clean'] for p in pts])
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=6, color='#ff7f0e', alpha=0.35, lw=0, label='Gate sweep')
        front = pareto_mask(x[ok], y[ok])
        order = np.argsort(x[ok][front])
        ax.plot(x[ok][front][order], y[ok][front][order], color='#ff7f0e', lw=0.8)
    for v, (marker, color) in SINGLE.items():
        if v in clean and v in cpu:
            ax.scatter(cpu[v]['time_mean'], clean[v]['epe_px'], marker=marker, color=color,
                       s=18, label=NAMES[v], zorder=3)
    for k, marker in (('V7k2', '1'), ('V7k3', '2'), ('V7k4', '3')):
        if k in clean and k in cpu:
            ax.scatter(cpu[k]['time_mean'], clean[k]['epe_px'], marker=marker, color='#2ca02c',
                       s=30, label=NAMES[k], zorder=3)
    if 'V8' in clean and 'V8s0' in cpu:
        ax.errorbar(cpu['V8s0']['time_mean'], clean['V8']['epe_px'],
                    yerr=clean['V8_sd']['epe_px'], fmt='o', ms=3.5, color='#17becf', capsize=2,
                    label=NAMES['V8'], zorder=3)
    for v, marker in (('V9m', 'o'), ('V9u', 'h')):
        if v in clean and v in cpu:
            ax.scatter(cpu[v]['time_mean'], clean[v]['epe_px'], marker=marker,
                       facecolors='none', edgecolors='k', s=22, label=NAMES[v], zorder=3)
    if 'V6' in clean and 'V6' in cpu:
        ax.scatter(cpu['V6']['time_mean'], clean['V6']['epe_px'], marker='*', color='#d62728',
                   s=70, label=NAMES['V6'], zorder=4)
    ax.set_xlabel('CPU time per pair (ms, 8 threads)')
    ax.set_ylabel('EPE (px), Sintel clean, 640$\\times$480')
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.45, -0.22),
              columnspacing=0.8, handletextpad=0.3)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def plot_share(s, path):
    """EPE against the SEA-RAFT share: gate family, random and oracle routing, both passes."""
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharex=True)
    for ax, pass_name in zip(axes, ('clean', 'final')):
        summ = s.get('gpu_{}_640x480'.format(pass_name), {})
        if not summ:
            continue
        pts = [(summ[v]['searaft_share'], summ[v]['epe_px']) for v in summ if v.startswith('V10d')]
        if pts:
            x, y = zip(*pts)
            ax.scatter(x, y, s=6, color='#ff7f0e', alpha=0.45, lw=0, label='Gate sweep')
        seeds = [summ[v] for v in summ if v.startswith('V8s')]
        if seeds:
            ax.scatter([p['searaft_share'] for p in seeds], [p['epe_px'] for p in seeds], s=5,
                       color='#17becf', alpha=0.5, lw=0)
            ax.errorbar(summ['V8']['searaft_share'], summ['V8']['epe_px'],
                        yerr=summ['V8_sd']['epe_px'], fmt='o', ms=3.5, color='#17becf',
                        capsize=2, label=NAMES['V8'])
        for k in ('V7k2', 'V7k3', 'V7k4'):
            if k in summ:
                ax.scatter(summ[k]['searaft_share'], summ[k]['epe_px'], marker='x', s=16,
                           color='#2ca02c', label='Keyframe' if k == 'V7k2' else None)
        for v, marker in (('V9m', 'o'), ('V9u', 'h')):
            if v in summ:
                ax.scatter(summ[v]['searaft_share'], summ[v]['epe_px'], marker=marker,
                           facecolors='none', edgecolors='k', s=22, label=NAMES[v])
        for v, (marker, color) in SINGLE.items():
            if v in ('V1', 'V3') and v in summ:
                ax.scatter(summ[v]['searaft_share'], summ[v]['epe_px'], marker=marker,
                           color=color, s=18, label=NAMES[v])
        if 'V6' in summ:
            ax.scatter(summ['V6']['searaft_share'], summ['V6']['epe_px'], marker='*',
                       color='#d62728', s=70, label=NAMES['V6'], zorder=4)
        ax.set_title('Sintel {}'.format(pass_name))
        ax.set_xlabel('Share of pairs on SEA-RAFT-S')
    axes[0].set_ylabel('EPE (px), 640$\\times$480')
    axes[1].legend(frameon=False, fontsize=6, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def main(argv=None):
    """Build every table and figure."""
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--runs', required=True)
    args = p.parse_args(argv)
    runs = Path(args.runs)
    s = {name: fold_seeds(summ) for name, summ in load(runs).items()}
    table_main(s, '640x480', runs / 'table_main.tex')
    if 'gpu_clean_native' in s:
        table_main(s, 'native', runs / 'table_main_native.tex')
    table_ablation(s, runs / 'table_ablation.tex')
    plot_pareto(s, runs / 'pareto.pdf')
    plot_share(s, runs / 'share_vs_epe.pdf')
    (runs / 'summary_all.json').write_text(json.dumps(s, indent=2))
    print('wrote tables and figures to {}'.format(runs))


if __name__ == '__main__':
    main()
