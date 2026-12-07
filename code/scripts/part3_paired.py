"""Paired tree comparison for the Part 3 LLM runs: per-query nDCG@10 / Recall@100 at the last iteration,
tree B minus tree A on the same 50 queries, with standard error and a seeded bootstrap 95% CI."""
import json

import pandas as pd

from common import LT, paired_diff, save_json

PAIRS = [('biology', 'bottom-up', 'hybrid'), ('robotics', 'bottom-up', 'hybrid'),
         ('theoremqa_theorems', 'top-down', 'top-down-after-dynamic-updates')]
runs = {(r['subset'], r['tree']): r for r in json.load(open(f'{LT}/results/part3/summary.json'))['runs']
        if r['num_eval_samples'] == 50}


def per_query(r, metric):
    df = pd.read_pickle(r['metrics_file'])
    return df[df.columns.get_level_values(0).unique()[-1]][metric].to_numpy(dtype=float)


out = []
for s, a, b in PAIRS:
    for metric in ['nDCG@10', 'Recall@100']:
        xa, xb = per_query(runs[(s, a)], metric), per_query(runs[(s, b)], metric)
        row = {'subset': s, 'tree_a': a, 'tree_b': b, 'metric': metric, **paired_diff(xa, xb)}
        out.append(row)
        print(f"{s:20s} {metric:10s} {b} - {a}: {row['diff_b_minus_a']:+.2f} (SE {row['se']:.2f}, "
              f"95% CI {row['ci95_bootstrap'][0]:+.2f}..{row['ci95_bootstrap'][1]:+.2f}; b better on {row['queries_b_better']}, a on {row['queries_a_better']})")
save_json({'bootstrap_seed': 0, 'bootstrap_samples': 10000, 'pairs': out}, f'{LT}/results/part3/paired_tree_diff.json')
