#!/usr/bin/env python3
"""Ablation runner: 3 mask modes × 2 SOA modes = 6 cells on KITTI 00-10.

Usage:
    python run_ablation.py \\
        --pose-net checkpoints/exp_pose112_model_best.pth.tar \\
        --disp-net checkpoints/dispnet112_model_best.pth.tar \\
        --dataset-dir /data/kitti/sequences/ \\
        --yolo-cache-dir /cache/kitti_masks/ \\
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
    'baseline_no_soa': {
        'script': 'test_vo.py',
        'extra': [],
        'soa': False,
        'needs_yolo': False,
    },
    'prefilter_no_soa': {
        'script': 'test_vo_masked.py',
        'extra': ['--mask-mode', 'prefilter'],
        'soa': False,
        'needs_yolo': True,
    },
    'posthoc_no_soa': {
        'script': 'test_vo_masked.py',
        'extra': ['--mask-mode', 'posthoc'],
        'soa': False,
        'needs_yolo': True,
    },
    'baseline_soa': {
        'script': 'test_vo_online.py',
        'extra': [],
        'soa': True,
        'needs_yolo': False,
    },
    'prefilter_soa': {
        'script': 'test_vo_online_masked.py',
        'extra': ['--mask-mode', 'prefilter'],
        'soa': True,
        'needs_yolo': True,
    },
    'posthoc_soa': {
        'script': 'test_vo_online_masked.py',
        'extra': ['--mask-mode', 'posthoc'],
        'soa': True,
        'needs_yolo': True,
    },
}

CELL_ORDER = [
    'baseline_no_soa', 'prefilter_no_soa', 'posthoc_no_soa',
    'baseline_soa', 'prefilter_soa', 'posthoc_soa',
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
                    help='Root of precomputed YOLO mask cache')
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
    metrics_keys = ['ATE', 't_err', 'r_err']
    header_labels = {
        'ATE': 'ATE (m)', 't_err': 'Trans %', 'r_err': 'Rot deg/100m'
    }

    # Build table: rows=sequences, columns=cell×metric
    rows = []
    for seq in sequences:
        row = {'seq': seq}
        for cell_name in CELL_ORDER:
            m = all_results.get(cell_name, {}).get(seq, {})
            for k in metrics_keys:
                row[f'{cell_name}/{k}'] = m.get(k, float('nan'))
        rows.append(row)

    # Mean row
    mean_row = {'seq': 'MEAN'}
    for cell_name in CELL_ORDER:
        for k in metrics_keys:
            vals = [r[f'{cell_name}/{k}'] for r in rows if not __import__('math').isnan(r[f'{cell_name}/{k}'])]
            mean_row[f'{cell_name}/{k}'] = sum(vals) / len(vals) if vals else float('nan')
    rows.append(mean_row)

    # --- CSV ---
    csv_path = output_root / 'ablation_table.csv'
    col_keys = [f'{c}/{k}' for c in CELL_ORDER for k in metrics_keys]
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seq'] + col_keys)
        for row in rows:
            w.writerow([row['seq']] + [f'{row[k]:.3f}' if not __import__("math").isnan(row[k]) else 'N/A' for k in col_keys])
    print(f'\nCSV → {csv_path}')

    # --- Markdown ---
    md_path = output_root / 'ablation_table.md'
    with open(md_path, 'w') as f:
        # Header
        f.write('# Ablation Results — YOLO-Masked ORB-SfMLearner\n\n')
        # Column groups
        col_headers = ['Seq']
        for cell_name in CELL_ORDER:
            label = cell_name.replace('_', ' ')
            for k in metrics_keys:
                col_headers.append(f'{label} / {header_labels[k]}')
        f.write('| ' + ' | '.join(col_headers) + ' |\n')
        f.write('|' + '---|' * len(col_headers) + '\n')
        for row in rows:
            cells = [row['seq']]
            for cell_name in CELL_ORDER:
                for k in metrics_keys:
                    v = row[f'{cell_name}/{k}']
                    cells.append(f'{v:.3f}' if not __import__('math').isnan(v) else 'N/A')
            f.write('| ' + ' | '.join(cells) + ' |\n')

        # A vs B delta table
        f.write('\n## Δ ATE: Approach B − Approach A (positive = B worse = ORB guidance more important)\n\n')
        f.write('| Seq | Δ ATE no-SOA | Δ ATE SOA |\n')
        f.write('|---|---|---|\n')
        for row in rows:
            d_no_soa = row.get('posthoc_no_soa/ATE', float('nan')) - row.get('prefilter_no_soa/ATE', float('nan'))
            d_soa = row.get('posthoc_soa/ATE', float('nan')) - row.get('prefilter_soa/ATE', float('nan'))
            import math
            f.write(f"| {row['seq']} | {f'{d_no_soa:.3f}' if not math.isnan(d_no_soa) else 'N/A'} | {f'{d_soa:.3f}' if not math.isnan(d_soa) else 'N/A'} |\n")

    print(f'Markdown → {md_path}')

    # Risk register: flag sequences with high delta
    import math
    risk_path = output_root / 'risk_report.md'
    with open(risk_path, 'w') as f:
        f.write('# Risk Report\n\n')
        f.write('## Sequences where A vs B delta > 0.5 m ATE (posthoc worse than prefilter)\n\n')
        for row in rows[:-1]:
            for soa_label, a_key, b_key in [
                ('no-SOA', 'prefilter_no_soa/ATE', 'posthoc_no_soa/ATE'),
                ('SOA', 'prefilter_soa/ATE', 'posthoc_soa/ATE'),
            ]:
                a, b = row.get(a_key, float('nan')), row.get(b_key, float('nan'))
                if not math.isnan(a) and not math.isnan(b) and (b - a) > 0.5:
                    f.write(f"- Seq {row['seq']} ({soa_label}): ΔATE = {b - a:.3f} m\n")
    print(f'Risk report → {risk_path}')


if __name__ == '__main__':
    main()
