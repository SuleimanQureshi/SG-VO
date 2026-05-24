#!/usr/bin/env python3
"""Ablation runner: 5 mask cells × 2 SOA modes = 10 cells on KITTI 00-10.

Mask cells:
  baseline         — no masking
  prefilter        — mean-fill dynamic pixels before ORB (YOLO standard mask)
  posthoc          — zero ORB channels at dynamic pixels (YOLO standard mask)
  prefilter_shadow — same as prefilter but with shadow-extended YOLO masks
  posthoc_shadow   — same as posthoc but with shadow-extended YOLO masks

Usage:
    python run_ablation.py \\
        --pose-net checkpoints/exp_pose112_model_best.pth.tar \\
        --disp-net checkpoints/dispnet112_model_best.pth.tar \\
        --dataset-dir /data/kitti/sequences/ \\
        --yolo-cache-dir /cache/kitti_masks/ \\
        --yolo-shadow-cache-dir /cache/kitti_masks_shadow/ \\
        --output-root vo_results/ablation/ \\
        --sequences 00 01 02 03 04 05 06 07 08 09 10
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Cell definitions
# ---------------------------------------------------------------------------
# Each cell: (script, extra_cli_args_template).
# {YOLO_CACHE} and {YOLO_WEIGHTS} are substituted at runtime.
NO_SOA_BASE_ARGS = [
    '--img-height', '256', '--img-width', '832',
]
SOA_EXTRA_ARGS = [
    '-p', '1', '-s', '0.1', '-c', '0.5',
    '--epochs', '2', '--lr', '1e-4',
    '--sequence-length', '3', '--resnet-layers', '50',
    '--select-best', '1', '--with-mask', '1',
    '--with-auto-mask', '1', '--padding-mode', 'border',
]

CELLS = {
    # ---- Standard YOLO masks (no shadow fix) ----
    'baseline_no_soa': {
        'script': 'test_vo.py', 'extra': [], 'soa': False, 'needs_yolo': False, 'shadow': False,
    },
    'prefilter_no_soa': {
        'script': 'test_vo_masked.py', 'extra': ['--mask-mode', 'prefilter'],
        'soa': False, 'needs_yolo': True, 'shadow': False,
    },
    'posthoc_no_soa': {
        'script': 'test_vo_masked.py', 'extra': ['--mask-mode', 'posthoc'],
        'soa': False, 'needs_yolo': True, 'shadow': False,
    },
    'baseline_soa': {
        'script': 'test_vo_online.py', 'extra': [], 'soa': True, 'needs_yolo': False, 'shadow': False,
    },
    'prefilter_soa': {
        'script': 'test_vo_online_masked.py', 'extra': ['--mask-mode', 'prefilter'],
        'soa': True, 'needs_yolo': True, 'shadow': False,
    },
    'posthoc_soa': {
        'script': 'test_vo_online_masked.py', 'extra': ['--mask-mode', 'posthoc'],
        'soa': True, 'needs_yolo': True, 'shadow': False,
    },
    # ---- Shadow-extended YOLO masks ----
    'prefilter_shadow_no_soa': {
        'script': 'test_vo_masked.py', 'extra': ['--mask-mode', 'prefilter'],
        'soa': False, 'needs_yolo': True, 'shadow': True,
    },
    'posthoc_shadow_no_soa': {
        'script': 'test_vo_masked.py', 'extra': ['--mask-mode', 'posthoc'],
        'soa': False, 'needs_yolo': True, 'shadow': True,
    },
    'prefilter_shadow_soa': {
        'script': 'test_vo_online_masked.py', 'extra': ['--mask-mode', 'prefilter'],
        'soa': True, 'needs_yolo': True, 'shadow': True,
    },
    'posthoc_shadow_soa': {
        'script': 'test_vo_online_masked.py', 'extra': ['--mask-mode', 'posthoc'],
        'soa': True, 'needs_yolo': True, 'shadow': True,
    },
}

CELL_ORDER = [
    'baseline_no_soa', 'prefilter_no_soa', 'posthoc_no_soa',
    'prefilter_shadow_no_soa', 'posthoc_shadow_no_soa',
    'baseline_soa', 'prefilter_soa', 'posthoc_soa',
    'prefilter_shadow_soa', 'posthoc_shadow_soa',
]

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description='Run YOLO-mask ablation on KITTI')
parser.add_argument('--pose-net', required=True, help='Path to PoseNet checkpoint')
parser.add_argument('--disp-net', required=True, help='Path to DispNet checkpoint (for SOA cells)')
parser.add_argument('--dataset-dir', required=True,
                    help='KITTI odometry sequences root (contains 00/, 01/, ...)')
parser.add_argument('--yolo-cache-dir', required=True,
                    help='Root of precomputed YOLO mask cache (standard, no shadow fix)')
parser.add_argument('--yolo-shadow-cache-dir', default=None,
                    help='Root of shadow-extended YOLO mask cache; required for shadow cells')
parser.add_argument('--yolo-weights', default='yolo11s-seg.pt')
parser.add_argument('--output-root', default='vo_results/ablation/',
                    help='Root dir for all cell outputs')
parser.add_argument('--sequences', nargs='+', default=[f'{i:02d}' for i in range(11)],
                    help='Sequences to evaluate (e.g. 09 10)')
parser.add_argument('--cells', nargs='+', default=CELL_ORDER,
                    help='Subset of cells to run')
parser.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES value')
parser.add_argument('--dry-run', action='store_true', help='Print commands without executing')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_cmd(cmd: list, dry_run: bool = False, env_prefix: str = '') -> str:
    cmd_str = (' '.join(env_prefix.split() + cmd)) if env_prefix else ' '.join(cmd)
    print(f'\n>>> {cmd_str}')
    if dry_run:
        return ''
    import os
    env = os.environ.copy()
    if env_prefix.startswith('CUDA_VISIBLE_DEVICES='):
        val = env_prefix.split('=', 1)[1].strip()
        env['CUDA_VISIBLE_DEVICES'] = val
    result = subprocess.run(cmd, capture_output=False, text=True, env=env)
    if result.returncode != 0:
        print(f'[WARNING] Command exited with code {result.returncode}', file=sys.stderr)
    return ''


def run_eval(result_dir: Path, sequences: list, dry_run: bool = False) -> dict:
    """Run eval_odom.py on result_dir and return {seq: {ATE, t_err, r_err}}."""
    seq_ints = [int(s) for s in sequences]
    seq_args = [str(s) for s in seq_ints]
    cmd = [
        sys.executable, 'kitti_eval/eval_odom.py',
        f'--result={result_dir}/',
        '--align=7dof',
        '--seqs', *seq_args,
    ]
    print(f'\n>>> {" ".join(cmd)}')
    if dry_run:
        return {}
    import os
    result = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    stdout = result.stdout + result.stderr
    print(stdout)
    return parse_eval_output(stdout, sequences)


def parse_eval_output(text: str, sequences: list) -> dict:
    """Parse kitti_odometry eval stdout into {seq: {ATE, t_err, r_err}}."""
    metrics = {}
    current_seq = None
    for line in text.splitlines():
        m = re.search(r'Sequence:\s+(\d+)', line)
        if m:
            current_seq = f'{int(m.group(1)):02d}'
            metrics[current_seq] = {}
            continue
        if current_seq is None:
            continue
        m = re.search(r'Translational error \(%\):\s+([\d.]+)', line)
        if m:
            metrics[current_seq]['t_err'] = float(m.group(1))
            continue
        m = re.search(r'Rotational error \(deg/100m\):\s+([\d.]+)', line)
        if m:
            metrics[current_seq]['r_err'] = float(m.group(1))
            continue
        m = re.search(r'ATE \(m\):\s+([\d.]+)', line)
        if m:
            metrics[current_seq]['ATE'] = float(m.group(1))
    return metrics


def build_inference_cmd(cell_name: str, cell: dict, seq: str, args, out_dir: Path) -> list:
    cmd = [sys.executable, cell['script']]
    cmd += NO_SOA_BASE_ARGS
    cmd += ['--pretrained-posenet', args.pose_net]
    cmd += ['--dataset-dir', args.dataset_dir]
    cmd += ['--output-dir', str(out_dir) + '/']
    cmd += ['--sequence', seq]
    cmd += cell['extra']
    if cell['soa']:
        cmd += ['--pretrained-disp', args.disp_net]
        cmd += SOA_EXTRA_ARGS
    if cell['needs_yolo']:
        if cell.get('shadow', False):
            if not args.yolo_shadow_cache_dir:
                raise ValueError(f'Cell {cell_name} requires --yolo-shadow-cache-dir')
            cmd += ['--yolo-cache-dir', args.yolo_shadow_cache_dir]
        else:
            cmd += ['--yolo-cache-dir', args.yolo_cache_dir]
        cmd += ['--yolo-weights', args.yolo_weights]
    return cmd


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parser.parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    env_prefix = f'CUDA_VISIBLE_DEVICES={args.gpu}'

    all_results = {}  # {cell_name: {seq: {ATE, t_err, r_err}}}

    for cell_name in args.cells:
        if cell_name not in CELLS:
            print(f'[ERROR] Unknown cell: {cell_name}. Valid: {list(CELLS)}', file=sys.stderr)
            continue
        cell = CELLS[cell_name]
        out_dir = output_root / cell_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f'\n{"="*60}')
        print(f'Cell: {cell_name}')
        print(f'{"="*60}')

        for seq in args.sequences:
            out_txt = out_dir / f'{seq}.txt'
            if out_txt.exists():
                print(f'  [SKIP] {out_txt} exists — skipping inference')
                continue
            cmd = build_inference_cmd(cell_name, cell, seq, args, out_dir)
            run_cmd(cmd, dry_run=args.dry_run, env_prefix=env_prefix)

        metrics = run_eval(out_dir, args.sequences, dry_run=args.dry_run)
        all_results[cell_name] = metrics

    if not args.dry_run:
        write_results(all_results, args.sequences, output_root)


def write_results(all_results: dict, sequences: list, output_root: Path):
    import math
    metrics_keys = ['ATE', 't_err', 'r_err']
    header_labels = {'ATE': 'ATE (m)', 't_err': 'Trans %', 'r_err': 'Rot deg/100m'}

    CELL_LABEL = {
        'baseline_no_soa': 'Baseline', 'prefilter_no_soa': 'Prefilter',
        'posthoc_no_soa': 'Posthoc', 'prefilter_shadow_no_soa': 'Prefilter+Shadow',
        'posthoc_shadow_no_soa': 'Posthoc+Shadow',
        'baseline_soa': 'Baseline', 'prefilter_soa': 'Prefilter',
        'posthoc_soa': 'Posthoc', 'prefilter_shadow_soa': 'Prefilter+Shadow',
        'posthoc_shadow_soa': 'Posthoc+Shadow',
    }
    NO_SOA_CELLS = [
        'baseline_no_soa', 'prefilter_no_soa', 'posthoc_no_soa',
        'prefilter_shadow_no_soa', 'posthoc_shadow_no_soa',
    ]
    SOA_CELLS = [
        'baseline_soa', 'prefilter_soa', 'posthoc_soa',
        'prefilter_shadow_soa', 'posthoc_shadow_soa',
    ]

    def get(cell, seq, metric):
        return all_results.get(cell, {}).get(seq, {}).get(metric, float('nan'))

    def mean_val(cell, metric):
        vals = [get(cell, s, metric) for s in sequences]
        vals = [v for v in vals if not math.isnan(v)]
        return sum(vals) / len(vals) if vals else float('nan')

    def fmt(v):
        return f'{v:.3f}' if not math.isnan(v) else 'N/A'

    all_seqs = sequences + ['MEAN']

    # --- CSV (all 10 cells × 3 metrics) ---
    csv_path = output_root / 'ablation_table.csv'
    col_keys = [f'{c}/{k}' for c in CELL_ORDER for k in metrics_keys]
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seq'] + col_keys)
        for seq in all_seqs:
            if seq == 'MEAN':
                row = ['MEAN'] + [fmt(mean_val(c, k)) for c in CELL_ORDER for k in metrics_keys]
            else:
                row = [seq] + [fmt(get(c, seq, k)) for c in CELL_ORDER for k in metrics_keys]
            w.writerow(row)
    print(f'\nCSV → {csv_path}')

    # --- Markdown (split into No-SOA and SOA sub-tables) ---
    md_path = output_root / 'ablation_table.md'
    with open(md_path, 'w') as f:
        f.write('# Ablation Results — YOLO-Masked ORB-SfMLearner\n\n')

        for group_label, group_cells in [('No-SOA', NO_SOA_CELLS), ('SOA', SOA_CELLS)]:
            f.write(f'## {group_label}\n\n')
            col_headers = ['Seq'] + [
                f'{CELL_LABEL[c]} / {header_labels[k]}'
                for c in group_cells for k in metrics_keys
            ]
            f.write('| ' + ' | '.join(col_headers) + ' |\n')
            f.write('|' + '---|' * len(col_headers) + '\n')
            for seq in all_seqs:
                if seq == 'MEAN':
                    cells = ['MEAN'] + [fmt(mean_val(c, k)) for c in group_cells for k in metrics_keys]
                else:
                    cells = [seq] + [fmt(get(c, seq, k)) for c in group_cells for k in metrics_keys]
                f.write('| ' + ' | '.join(cells) + ' |\n')
            f.write('\n')

        # Δ ATE tables
        f.write('## Δ ATE Analysis\n\n')

        # 1. Approach B − A (ORB suppression vs. RGB fill), per shadow variant
        f.write('### Posthoc − Prefilter (positive = ORB-side suppression worse than full RGB fill)\n\n')
        f.write('| Seq | No-shadow no-SOA | No-shadow SOA | Shadow no-SOA | Shadow SOA |\n')
        f.write('|---|---|---|---|---|\n')
        for seq in all_seqs:
            fn = mean_val if seq == 'MEAN' else lambda c, k: get(c, seq, k)
            d1 = fn('posthoc_no_soa', 'ATE') - fn('prefilter_no_soa', 'ATE')
            d2 = fn('posthoc_soa', 'ATE') - fn('prefilter_soa', 'ATE')
            d3 = fn('posthoc_shadow_no_soa', 'ATE') - fn('prefilter_shadow_no_soa', 'ATE')
            d4 = fn('posthoc_shadow_soa', 'ATE') - fn('prefilter_shadow_soa', 'ATE')
            f.write(f'| {seq} | {fmt(d1)} | {fmt(d2)} | {fmt(d3)} | {fmt(d4)} |\n')
        f.write('\n')

        # 2. Shadow fix effect: shadow − no-shadow, per ORB approach
        f.write('### Shadow fix effect: Shadow − No-shadow (negative = shadow fix helps)\n\n')
        f.write('| Seq | Prefilter no-SOA | Prefilter SOA | Posthoc no-SOA | Posthoc SOA |\n')
        f.write('|---|---|---|---|---|\n')
        for seq in all_seqs:
            fn = mean_val if seq == 'MEAN' else lambda c, k: get(c, seq, k)
            d1 = fn('prefilter_shadow_no_soa', 'ATE') - fn('prefilter_no_soa', 'ATE')
            d2 = fn('prefilter_shadow_soa', 'ATE') - fn('prefilter_soa', 'ATE')
            d3 = fn('posthoc_shadow_no_soa', 'ATE') - fn('posthoc_no_soa', 'ATE')
            d4 = fn('posthoc_shadow_soa', 'ATE') - fn('posthoc_soa', 'ATE')
            f.write(f'| {seq} | {fmt(d1)} | {fmt(d2)} | {fmt(d3)} | {fmt(d4)} |\n')
        f.write('\n')

    print(f'Markdown → {md_path}')

    # Risk register
    risk_path = output_root / 'risk_report.md'
    with open(risk_path, 'w') as f:
        f.write('# Risk Report\n\n')
        f.write('## Posthoc worse than Prefilter by > 0.5 m ATE\n\n')
        comparisons = [
            ('no-SOA, no-shadow', 'prefilter_no_soa', 'posthoc_no_soa'),
            ('SOA, no-shadow', 'prefilter_soa', 'posthoc_soa'),
            ('no-SOA, shadow', 'prefilter_shadow_no_soa', 'posthoc_shadow_no_soa'),
            ('SOA, shadow', 'prefilter_shadow_soa', 'posthoc_shadow_soa'),
        ]
        for seq in sequences:
            for label, a_cell, b_cell in comparisons:
                a, b = get(a_cell, seq, 'ATE'), get(b_cell, seq, 'ATE')
                if not math.isnan(a) and not math.isnan(b) and (b - a) > 0.5:
                    f.write(f'- Seq {seq} ({label}): ΔATE = {b - a:.3f} m\n')
        f.write('\n## Shadow fix hurt by > 0.5 m ATE\n\n')
        shadow_pairs = [
            ('no-SOA prefilter', 'prefilter_no_soa', 'prefilter_shadow_no_soa'),
            ('SOA prefilter', 'prefilter_soa', 'prefilter_shadow_soa'),
            ('no-SOA posthoc', 'posthoc_no_soa', 'posthoc_shadow_no_soa'),
            ('SOA posthoc', 'posthoc_soa', 'posthoc_shadow_soa'),
        ]
        for seq in sequences:
            for label, base_cell, shadow_cell in shadow_pairs:
                base, shad = get(base_cell, seq, 'ATE'), get(shadow_cell, seq, 'ATE')
                if not math.isnan(base) and not math.isnan(shad) and (shad - base) > 0.5:
                    f.write(f'- Seq {seq} ({label}): shadow ΔATE = {shad - base:.3f} m\n')
    print(f'Risk report → {risk_path}')


if __name__ == '__main__':
    main()
