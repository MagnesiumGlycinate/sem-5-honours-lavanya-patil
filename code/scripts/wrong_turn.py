"""Wrong-turn analysis of saved LLM-walker runs (CPU only; reads run.py's all_eval_sample_dicts-*.pkl).

For each query: gold paths come from the saved sample (path = child indices from the root; a gold document at path p
has internal ancestors p[:1], ..., p[:len(p)-1], the last being its leaf-parent). A node counts as "opened" if the
walker expanded it (the LLM scored its children; saved prediction-tree node has children). The root is always opened.
  wrong-turn depth = the shallowest depth d >= 1 such that the query has at least one gold-path internal node at depth d
                     and the walker opened none of them.
  'none'           = no such depth: the walker opened the leaf-parent of every gold document.
Because opening is prefix-closed, wrong-turn depth = 1 + (deepest depth reached along any gold path), unless every gold
leaf-parent was opened. We also record whether the leaf-parent of at least one gold doc was opened ('reached any gold').
Depth 1 = children of the root.
Usage: python wrong_turn.py --runs A B C --out results/round2/wrong_turn  (writes .json, .md and figs/wrong_turn_<runs>.png)
"""
import argparse
import json
import os
import pickle
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LT, save_json
from make_report import INK, INK2, TREE_COLORS

ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', default=['A', 'B', 'C'])
ap.add_argument('--subset', default='theoremqa_theorems')
ap.add_argument('--out', default=f'{LT}/results/round2/wrong_turn')
ap.add_argument('--fig', default=None)
a = ap.parse_args()

runs = {r['tag']: r for r in json.load(open(f'{LT}/results/part3/summary.json'))['runs'] if r['subset'] == a.subset and r.get('tag') in a.runs}
missing = [t for t in a.runs if t not in runs]
assert not missing, f'runs not found in results/part3/summary.json: {missing}'


def opened_paths(n, out):
    if n.get('child'):
        out.add(tuple(n['path']))
        for c in n['child']:
            opened_paths(c, out)
    return out


def analyse(sample):
    gold = [tuple(p) for p in sample['gold_paths']]
    opened = opened_paths(sample['prediction_tree'], set())
    wt = None
    for d in range(1, max(len(p) for p in gold)):
        level = {p[:d] for p in gold if len(p) > d}
        if level and not (level & opened):
            wt = d
            break
    lp_opened = [p[:-1] in opened for p in gold]
    reach = [max(d for d in range(len(p)) if p[:d] in opened) for p in gold]  # deepest opened ancestor per gold doc
    return {'wrong_turn_depth': wt, 'reached_any_gold': any(lp_opened), 'reached_all_gold': all(lp_opened),
            'n_gold': len(gold), 'gold_leaf_depths': [len(p) for p in gold], 'deepest_reach_per_gold': reach,
            'n_opened': len(opened)}


out, rows = {'definition': __doc__.split('Usage')[0].strip(), 'runs': {}}, []
for tag in a.runs:
    r = runs[tag]
    f = r['metrics_file'].replace('all_eval_metrics-', 'all_eval_sample_dicts-')
    samples = pickle.load(open(f, 'rb'))
    df = pd.read_pickle(r['metrics_file'])
    nd = df[df.columns.get_level_values(0).unique()[-1]]['nDCG@10'].to_numpy(float)
    assert len(samples) == len(nd) == r['num_eval_samples']
    per_q = [analyse(s) | {'nDCG@10': float(x), 'query': s['query'][:80]} for s, x in zip(samples, nd)]
    c = Counter('none' if q['wrong_turn_depth'] is None else q['wrong_turn_depth'] for q in per_q)
    out['runs'][tag] = {'tree': r['tree'], 'sample_dicts_file': f, 'counts': {str(k): v for k, v in c.items()},
                        'reached_any_gold': sum(q['reached_any_gold'] for q in per_q),
                        'wrong_turn_but_reached_some_gold': sum(q['reached_any_gold'] and q['wrong_turn_depth'] is not None for q in per_q),
                        'mean_nDCG@10_by_outcome': {str(k): float(np.mean([q['nDCG@10'] for q in per_q if ('none' if q['wrong_turn_depth'] is None else q['wrong_turn_depth']) == k])) for k in c},
                        'per_query': per_q}
save_json(out, a.out + '.json')

cats = sorted({k for t in a.runs for k in out['runs'][t]['counts'] if k != 'none'}, key=int) + ['none']
n = {t: sum(out['runs'][t]['counts'].values()) for t in a.runs}
md = ['| run | tree | ' + ' | '.join(f'wrong turn at depth {c}' if c != 'none' else 'no wrong turn (all gold leaf-parents opened)' for c in cats) +
      ' | reached ≥1 gold leaf-parent | wrong turn but reached some gold |', '|---|---|' + '---|' * (len(cats) + 2)]
for t in a.runs:
    o = out['runs'][t]
    cell = lambda c: f"{o['counts'].get(c, 0)} ({o['counts'].get(c, 0) / n[t] * 100:.0f}%)" + (f", nDCG@10 {o['mean_nDCG@10_by_outcome'][c]:.1f}" if c in o['counts'] else '')
    md.append(f"| {t} | {o['tree']} | " + ' | '.join(cell(c) for c in cats) + f" | {o['reached_any_gold']} / {n[t]} | {o['wrong_turn_but_reached_some_gold']} |")
open(a.out + '.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))

# Figure: share of queries by wrong-turn depth, one bar group per depth, one colour per tree (fixed order).
# same colours as round3_report.py: A blue, B orange, C aqua, E yellow, F magenta; C5 = C's hue + hatch
color = {'A': TREE_COLORS[0], 'A2': TREE_COLORS[0], 'D': TREE_COLORS[0], 'B': TREE_COLORS[1], 'C': TREE_COLORS[2],
         'C5': TREE_COLORS[2], 'E': '#eda100', 'F': '#e87ba4'}
color.update({'Gcen': '#6250d6', 'Gdesc': '#6250d6'})  # round 4: palette slot 7 (violet); G-desc hatched
color.update({'Gcen2': '#6250d6', 'H': '#008300', 'R': '#e34948'})  # round 5: slots 6 (green), 8 (red); G-cen seed 1 hatched
color.update({'HY': '#2a78d6', 'HY2': '#2a78d6', 'HYB': '#eb6834', 'HYG': '#6250d6', 'HYR': '#e34948', 'HYF': '#e87ba4'})  # round 6 (biology)
hatch = {'C5': '////', 'A2': '////', 'D': '////', 'Gdesc': '////', 'Gcen2': '////', 'HY2': '////'}
fig, ax = plt.subplots(figsize=(7.5, 3.4))
w = 0.8 / len(a.runs)
for i, t in enumerate(a.runs):
    v = np.array([out['runs'][t]['counts'].get(c, 0) / n[t] * 100 for c in cats])
    x = np.arange(len(cats)) + (i - (len(a.runs) - 1) / 2) * w
    c = color.get(t, TREE_COLORS[i % 3])
    ax.bar(x, v, w - 0.03, color='white' if t in hatch else c, edgecolor=c, hatch=hatch.get(t), lw=1, label=f"{t}: {out['runs'][t]['tree']}")
    for xi, vi, c in zip(x, v, cats):
        ax.text(xi, vi + 0.8, str(out['runs'][t]['counts'].get(c, 0)), ha='center', fontsize=7, color=INK2)
ax.set_xticks(range(len(cats)), [f'depth {c}' if c != 'none' else 'none\n(all gold leaf-parents opened)' for c in cats], fontsize=8)
ax.set_ylabel(f'% of queries (n={n[a.runs[0]]})')
ax.set_xlabel('shallowest depth where the walker opened no gold-path node (labels = query counts)')
ax.set_title(f'Where the LLM walker leaves the gold path ({a.subset}, iteration 20)', color=INK)
ax.legend(frameon=False, fontsize=7.5)
ax.grid(axis='x', visible=False)
fig.tight_layout()
fig.savefig(a.fig or f'{LT}/figs/wrong_turn_{"".join(a.runs)}.png', dpi=200)
