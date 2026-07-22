"""
Export .npz result files to CSV.

For each logsig_kscaling_{alg}_K{K}.npz, writes:
  logsig_kscaling_{alg}_K{K}_regrets.csv  – cumulative regret, rows=paths cols=cycles
  logsig_kscaling_{alg}_K{K}_arms.csv     – arm chosen each cycle, same shape
  logsig_kscaling_{alg}_K{K}_times.csv    – cumulative wall-time, same shape

Usage
-----
  python export_to_csv.py                         # export all logsig_kscaling_* files
  python export_to_csv.py --prefix fig1_qops_K50  # export one specific file
"""

import os
import sys
import argparse
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')


def export_npz(name):
    """Export one .npz file to three CSVs (regrets, arms, times)."""
    npz_path = os.path.join(RESULTS_DIR, f'{name}.npz')
    if not os.path.exists(npz_path):
        print(f"  [skip] {npz_path} not found")
        return

    data = np.load(npz_path)

    arrays = {
        'regrets': data['all_regrets'],   # (num_paths, num_cycles)
        'times':   data['all_times'],
    }
    if 'all_arms' in data.files:
        arrays['arms'] = data['all_arms']

    num_paths, num_cycles = arrays['regrets'].shape

    for suffix, arr in arrays.items():
        csv_path = os.path.join(RESULTS_DIR, f'{name}_{suffix}.csv')
        # Header: cycle_1, cycle_2, …
        header = ','.join(f'cycle_{c+1}' for c in range(num_cycles))
        np.savetxt(csv_path, arr, delimiter=',', header=header, comments='')
        print(f"  saved ({num_paths} paths × {num_cycles} cycles) → {os.path.basename(csv_path)}")


def export_all(prefix='logsig_kscaling_'):
    """Export every .npz whose stem starts with prefix."""
    npz_files = sorted(
        f for f in os.listdir(RESULTS_DIR)
        if f.startswith(prefix) and f.endswith('.npz')
    )
    if not npz_files:
        print(f"No .npz files with prefix '{prefix}' found in {RESULTS_DIR}")
        return

    print(f"Exporting {len(npz_files)} file(s) with prefix '{prefix}'...\n")
    for fname in npz_files:
        name = fname[:-4]   # strip .npz
        print(f"  [{name}]")
        export_npz(name)
        print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', type=str, default='logsig_kscaling_',
                        help='File prefix to match (default: logsig_kscaling_)')
    parser.add_argument('--name', type=str, default=None,
                        help='Export a single file stem (overrides --prefix)')
    args = parser.parse_args()

    if args.name:
        print(f"Exporting: {args.name}")
        export_npz(args.name)
    else:
        export_all(prefix=args.prefix)

    print("Done.")
