"""
Export every case-related .npz in results/ to CSV files under csv_exports/.

Covers:
  - run_all_cases.py outputs:  logpow_*, logstep_*, expmult_*, exppiece_*,
                               unifjump_*, unifsig_*
  - legacy logsig_* experiments (K-scaling, traj, instB, ablation, etc.)

For each .npz containing all_regrets / all_times / (optional) all_arms:
  {stem}_regrets.csv  – rows = Monte Carlo paths, cols = epoch/cycle index
  {stem}_times.csv
  {stem}_arms.csv     – only if all_arms present

Usage
-----
  python export_all_cases_csv.py
  python export_all_cases_csv.py --out D:/path/to/folder
"""

import os
import sys
import argparse
import shutil
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from common.all_cases import CASES

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), 'csv_exports')


def _case_prefixes():
    return tuple(CASES.keys()) + ('logsig',)


def _belongs_to_case(stem: str) -> bool:
    """True if file stem is from a registered case or logsig."""
    for p in _case_prefixes():
        if stem == p or stem.startswith(p + '_'):
            return True
    return False


def export_one_npz(stem: str, out_dir: str, copy_info: bool = True) -> bool:
    """
    Export results/{stem}.npz → out_dir/{stem}_*.csv
    Returns True if exported.
    """
    npz_path = os.path.join(RESULTS_DIR, f'{stem}.npz')
    if not os.path.exists(npz_path):
        return False

    data = np.load(npz_path)
    if 'all_regrets' not in data.files or 'all_times' not in data.files:
        return False

    os.makedirs(out_dir, exist_ok=True)

    regrets = data['all_regrets']
    times = data['all_times']
    num_paths, num_epochs = regrets.shape

    header = ','.join(f'epoch_{t + 1}' for t in range(num_epochs))

    for suffix, arr in (('regrets', regrets), ('times', times)):
        csv_path = os.path.join(out_dir, f'{stem}_{suffix}.csv')
        np.savetxt(csv_path, arr, delimiter=',', header=header, comments='')

    if 'all_arms' in data.files:
        csv_path = os.path.join(out_dir, f'{stem}_arms.csv')
        np.savetxt(csv_path, data['all_arms'], delimiter=',',
                   header=header, comments='')

    if copy_info:
        info_src = os.path.join(RESULTS_DIR, f'{stem}_info.json')
        if os.path.exists(info_src):
            shutil.copy2(info_src, os.path.join(out_dir, f'{stem}_info.json'))

    print(f'  {stem}  ({num_paths} paths × {num_epochs} epochs)')
    return True


def export_all(out_dir: str, copy_info: bool = True) -> int:
    os.makedirs(out_dir, exist_ok=True)
    npz_names = sorted(
        f[:-4] for f in os.listdir(RESULTS_DIR)
        if f.endswith('.npz') and _belongs_to_case(f[:-4])
    )
    if not npz_names:
        print(f'No matching .npz files in {RESULTS_DIR}')
        return 0

    print(f'Exporting {len(npz_names)} file(s) → {out_dir}\n')
    n = 0
    for stem in npz_names:
        if export_one_npz(stem, out_dir, copy_info=copy_info):
            n += 1
    return n


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default=DEFAULT_OUT,
                        help='Output directory for CSV (and optional JSON)')
    parser.add_argument('--no-info', action='store_true',
                        help='Do not copy *_info.json sidecars')
    args = parser.parse_args()

    count = export_all(args.out, copy_info=not args.no_info)
    print(f'\nDone. Exported {count} experiment bundle(s).')
