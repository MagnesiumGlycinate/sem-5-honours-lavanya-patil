"""Round 2 report (theoremqa_theorems, all 76 queries): LLM walker runs A, A2, B, C, D with paired 95% CIs vs A,
Part 1/2 diagnostics for trees A, B, C, and the description build cost. Writes results/round2/{tables.md,summary.json}
and figs/round2_llm.png, figs/round2_trees.png."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LT, paired_diff, save_json
from make_report import GRAY, INK, INK2, TREE_COLORS

S = 'theoremqa_theorems'
R2 = f'{LT}/results/round2'
RUNS = [('A', 'released top-down, seed 0'), ('A2', 'released top-down, seed 1 (noise floor)'),
        ('B', 'top-down structure, descriptions rewritten by Qwen3.5-4B'), ('C', 'hierarchical k-means, descriptions by Qwen3.5-4B'),
        ('D', 'released top-down, calibrated beam, seed 0')]
TREES = {'A': 'top-down', 'B': 'top-down-redesc', 'C': 'kmeans'}
load = lambda p: json.load(open(p)) if os.path.exists(p) else None
fmt_ci = lambda r: f"{r['diff_b_minus_a']:+.2f} [{r['ci95_bootstrap'][0]:+.2f}, {r['ci95_bootstrap'][1]:+.2f}]"

runs = {r['tag']: r for r in load(f'{LT}/results/part3/summary.json')['runs'] if r.get('tag') in dict(RUNS) and r['subset'] == S}


def per_query(r, metric):
    df = pd.read_pickle(r['metrics_file'])
    return df[df.columns.get_level_values(0).unique()[-1]][metric].to_numpy(dtype=float)


out, summary = [], {'runs': {}, 'trees': {}, 'build': {}}
out.append(f'### LLM walker, {S}, all queries (Qwen3.5-4B, temperature 0, structured outputs, iteration 20)\n')
out.append('| run | setting | nDCG@10 | Recall@100 | nDCG@10 − A [95% CI] | Recall@100 − A [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|')
for tag, setting in RUNS:
    r = runs.get(tag)
    if not r or 'nDCG@10' not in r:
        out.append(f'| {tag} | {setting} | not run | | | | | | | | |')
        continue
    row = {k: r[k] for k in ['nDCG@10', 'Recall@100', 'llm_calls', 'parse_failures', 'prompt_tokens', 'generation_tokens', 'wall_sec', 'num_eval_samples', 'command']}
    if tag != 'A' and 'A' in runs:
        row['vs_A'] = {m: paired_diff(per_query(runs['A'], m), per_query(r, m)) for m in ['nDCG@10', 'Recall@100']}
    d = row.get('vs_A')
    out.append(f"| {tag} | {setting} | {r['nDCG@10']:.2f} | {r['Recall@100']:.2f} | {fmt_ci(d['nDCG@10']) if d else '—'} | "
               f"{fmt_ci(d['Recall@100']) if d else '—'} | {r['llm_calls']} | {r['parse_failures']} ({r['parse_failure_rate']*100:.1f}%) | "
               f"{r['prompt_tokens']:,} | {r['generation_tokens']:,} | {r['wall_sec']/60:.0f} |")
    summary['runs'][tag] = row

# Part 1 / Part 2 for the three trees (A from Parts 1-2, B and C from round 2)
diagA = load(f'{LT}/results/part1/diag_{S}.json')['trees']['top-down']
diagBC = load(f'{R2}/diag_{S}-top-down-redesc+kmeans.json')
walker = lambda t, k: load(f'{LT}/results/part2/walker_{S}_{t}_{k}.json') if t == 'top-down' else load(f'{R2}/walker_{S}_{t}_{k}.json')
oracle = lambda t: load(f'{LT}/results/part1/oracle_{S}_{t}.json') if t == 'top-down' else load(f'{R2}/oracle_{S}_{t}.json')
wq = lambda w, m: [q['per_iter'][-1][m] for q in w['per_query']]
out.append(f'\n### Trees A, B, C: structure (Part 1) and embedding walker (Part 2), {S}, all queries\n')
out.append('| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− A [95% CI]) | walker centroid nDCG@10 (− A [95% CI]) |')
out.append('|---|---|---|---|---|---|---|---|---|')
for key, t in TREES.items():
    dg = diagA if key == 'A' else (diagBC or {}).get('trees', {}).get(t)
    o = oracle(t)
    cells = []
    for k in ['desc', 'centroid']:
        w, wa = walker(t, k), walker('top-down', k)
        if not w:
            cells.append('not run'); continue
        nd = np.mean(wq(w, 'nDCG@10'))
        cells.append(f'{nd:.2f}' + ('' if key == 'A' else f" ({fmt_ci(paired_diff(wq(wa, 'nDCG@10'), wq(w, 'nDCG@10')))})"))
        summary['trees'].setdefault(key, {})[f'walker_{k}'] = {'nDCG@10': nd, 'Recall@100': float(np.mean(wq(w, 'Recall@100'))),
                                                              'command': w['command']}
    if dg:
        sh, g = dg['shape'], dg['gold']
        orc = ' / '.join(f"{o['summary_by_iter'][str(n)]['gold_found_micro']*100:.1f}" for n in [5, 10, 20]) if o else 'not run'
        out.append(f"| {key} ({t}) | {sh['num_nodes']} | {sh['leaf_parent_nodes']} | {sh['max_depth']} | {g['d1_subtrees']['median']:g} | "
                   f"{g['lca_depth']['median']:g} | {orc} | {cells[0]} | {cells[1]} |")
    else:
        out.append(f'| {key} ({t}) | not run | | | | | | {cells[0]} | {cells[1]} |')

# Build cost of the descriptions
km = load(f'{R2}/build_kmeans_tree.json')
out.append('\n### Build cost of the node descriptions (Qwen3.5-4B, 1× RTX A4000, Figure 13 prompt)\n')
out.append('| tree | internal nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours | per 100K docs (scaled linearly) |')
out.append('|---|---|---|---|---|---|---|---|---|')
n_docs = 23839
for key in ['B', 'C']:
    st = (load(f'{R2}/describe_{key}.json') or {}).get('stats')
    if not st:
        out.append(f'| {key} | not run | | | | | | | |'); continue
    gpu_h = st['wall_sec'] / 3600
    out.append(f"| {key} | {st['nodes']} | {st['calls']} | {st['fallback_short_nodes']} | {st['failed_nodes']} | {st['prompt_tokens']:,} | "
               f"{st['completion_tokens']:,} | {gpu_h:.2f} | {gpu_h * 100000 / n_docs:.1f} GPU-h, {st['prompt_tokens'] * 100000 / n_docs / 1e6:.1f}M in / "
               f"{st['completion_tokens'] * 100000 / n_docs / 1e6:.1f}M out |")
    summary['build'][key] = st
out.append(f"\nk-means grouping for C: {km['cpu_sec']:.0f} s on CPU. Paper reference: about 6 h per 100K documents for its top-down build."
           if km else '')
open(f'{R2}/tables.md', 'w').write('\n'.join(out) + '\n')
save_json(summary, f'{R2}/summary.json')
print('\n'.join(out))

# Figures
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e4e3df', 'axes.axisbelow': True, 'axes.edgecolor': INK2})
os.makedirs(f'{LT}/figs', exist_ok=True)
rng = np.random.default_rng(0)
color = {'A': TREE_COLORS[0], 'A2': TREE_COLORS[0], 'D': TREE_COLORS[0], 'B': TREE_COLORS[1], 'C': TREE_COLORS[2]}
have = [t for t, _ in RUNS if t in runs and 'nDCG@10' in runs[t]]
if have:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, tag in enumerate(have):
        x = per_query(runs[tag], 'nDCG@10')
        boot = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ax.bar(i, x.mean(), 0.6, color=color[tag] if tag in ('A', 'B', 'C') else 'white', edgecolor=color[tag], lw=1.5,
               hatch=None if tag in ('A', 'B', 'C') else '////')
        ax.errorbar(i, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], color=INK, capsize=4, lw=1)
        ax.text(i + 0.33, x.mean(), f'{x.mean():.1f}', va='center', fontsize=8, color=INK)
    ax.set_xticks(range(len(have)), [f'{t}\n{dict(RUNS)[t].split(",")[0]}' for t in have], fontsize=7)
    ax.set_ylabel('nDCG@10 (76 queries)')
    ax.set_title('LLM walker on theoremqa_theorems, mean with bootstrap 95% CI', color=INK)
    ax.grid(axis='x', visible=False)
    fig.tight_layout(); fig.savefig(f'{LT}/figs/round2_llm.png', dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for i, (key, t) in enumerate(TREES.items()):
    o = oracle(t)
    if o:
        Ns = sorted(int(k) for k in o['summary_by_iter'])
        axes[0].plot(Ns, [o['summary_by_iter'][str(n)]['gold_found_micro'] * 100 for n in Ns], color=TREE_COLORS[i], lw=2,
                     ls='--' if key == 'B' else '-', label=f'{key}: {t}')
axes[0].axvline(20, color=INK2, lw=0.8, ls=':')
axes[0].set_xlabel('iterations N'); axes[0].set_ylabel('% of gold docs in prediction set')
axes[0].set_title('Oracle ceiling'); axes[0].legend(frameon=False, fontsize=7.5, loc='lower right')
w = 0.38
for i, (key, t) in enumerate(TREES.items()):
    for j, k in enumerate(['desc', 'centroid']):
        wk = walker(t, k)
        if wk:
            v = np.mean(wq(wk, 'nDCG@10'))
            axes[1].bar(i + (j - 0.5) * w, v, w - 0.04, color=TREE_COLORS[i] if k == 'centroid' else 'white', edgecolor=TREE_COLORS[i], hatch='////' if k == 'desc' else None, lw=1.2)
            axes[1].text(i + (j - 0.5) * w, v + 0.4, f'{v:.1f}', ha='center', fontsize=7.5, color=INK)
axes[1].set_xticks(range(3), [f'{k}: {t}' for k, t in TREES.items()], fontsize=7.5)
axes[1].set_ylabel('nDCG@10 (76 queries)'); axes[1].set_title('Embedding walker (hatched = desc vectors, solid = centroid)')
axes[1].grid(axis='x', visible=False)
fig.tight_layout(); fig.savefig(f'{LT}/figs/round2_trees.png', dpi=200)
