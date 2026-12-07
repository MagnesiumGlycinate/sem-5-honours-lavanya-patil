"""Decide whether a subset needs a seed-1 (noise-floor) hybrid run, by the NEXT.md rule agreed before the runs:
add it only if the paired bottom-up − hybrid nDCG@10 difference lands near the noise level, operationalised as
  |difference| < 4 nDCG@10 (the ThT seed-to-seed level), or
  the 95% CI excludes 0 but its bound nearest 0 is within 1 nDCG@10 of 0 ("only just excludes 0").
Usage: python seed1_rule.py <subset> <N>  -> prints 'yes' or 'no' on the last line, writes results/round4/seed1_rule_<subset>.json"""
import glob
import json
import os
import re
import sys

import pandas as pd

from common import LT, REPO, paired_diff, save_json

subset, N = sys.argv[1], int(sys.argv[2])


def per_query(tree, tag):
    d = glob.glob(f'{LT}/results/part3/{subset}_{tree}_n{N}_*_{tag}')
    assert len(d) == 1, d
    hp = re.findall(r'(?:Creating new log file|Log file already exists): (\S+\.log)', open(f'{d[0]}/stdout.log').read())[0]
    f = f"{REPO}/results/BRIGHT/{subset}/all_eval_metrics-{os.path.basename(hp)[:-4].rstrip(',')}.pkl"
    df = pd.read_pickle(f)
    return df[df.columns.get_level_values(0).unique()[-1]]['nDCG@10'].to_numpy(float), f


hy, f_hy = per_query('hybrid', 'HY')
bu, f_bu = per_query('bottom-up', 'BU')
r = paired_diff(hy, bu)  # bottom-up − hybrid
lo, hi = r['ci95_bootstrap']
excludes0 = lo > 0 or hi < 0
near = abs(r['diff_b_minus_a']) < 4 or (excludes0 and min(abs(lo), abs(hi)) < 1)
save_json({'subset': subset, 'n': N, 'bottom_up_minus_hybrid_nDCG@10': r, 'rule': __doc__.split('Usage')[0].strip(),
           'seed1_run': near, 'files': [f_bu, f_hy]}, f'{LT}/results/round4/seed1_rule_{subset}.json')
print(f"{subset}: bottom-up − hybrid = {r['diff_b_minus_a']:+.2f} [{lo:+.2f}, {hi:+.2f}] -> seed-1 run: {'yes' if near else 'no'}")
print('yes' if near else 'no')
