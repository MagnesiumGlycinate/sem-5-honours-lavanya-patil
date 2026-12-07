"""Round 5 report (theoremqa_theorems, all 76 queries, round-2 protocol). Trees H (every grouping by size-constrained k-means on
document vectors, A's exact shape and document counts, Figure 13 descriptions for all internal nodes) and R (A's leaf-parent groups
with B's descriptions, placed into A's slots at random, seed 0; Figure 13 for the 258 upper nodes), and G-cen with run seed 1 if it ran.
LLM walker vs B with paired 95% CIs, H − G-cen, R − G-cen, G-cen2 − G-cen; Part 1 diagnostics, oracle, embedding walkers; wrong turns;
build cost. Writes results/round5/{tables.md,summary.json}, figs/round5_tht.png, figs/round5_wrong_turn.png."""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LT, paired_diff, save_json
from make_report import INK, INK2, GRID

S = 'theoremqa_theorems'
R2, R4, R5 = (f'{LT}/results/round{i}' for i in (2, 4, 5))
load = lambda p: json.load(open(p)) if os.path.exists(p) else None
star = lambda r: '*' if r['ci95_bootstrap'][0] > 0 or r['ci95_bootstrap'][1] < 0 else ''
fmt_ci = lambda r: f"{r['diff_b_minus_a']:+.2f} [{r['ci95_bootstrap'][0]:+.2f}, {r['ci95_bootstrap'][1]:+.2f}]{star(r)}"
ALL = load(f'{LT}/results/part3/summary.json')['runs']
M = ['nDCG@10', 'Recall@100']


def run(tag):
    r = [x for x in ALL if x['subset'] == S and x.get('tag') == tag and x['num_eval_samples'] == 76 and 'nDCG@10' in x and x.get('exit_code') == 0]
    return r[0] if len(r) == 1 else None


def pq(r, m):
    df = pd.read_pickle(r['metrics_file'])
    return df[df.columns.get_level_values(0).unique()[-1]][m].to_numpy(float)


cells = lambda r: (f"{r['llm_calls']} | {r['parse_failures']} ({r['parse_failure_rate']*100:.1f}%) | {r['prompt_tokens']:,} | "
                   f"{r['generation_tokens']:,} | {r['wall_sec']/60:.0f}")
TH = {'B': ('top-down-redesc', R2, 'A\'s topology, groups and placement; Qwen3.5-4B descriptions (reference)'),
      'Gcen': ('g-cen', R4, 'A\'s topology and leaf-parent groups; placement by k-means on leaf-parent centroids (seed 0 run)'),
      'Gcen2': ('g-cen', R4, 'G-cen, run seed 1'),
      'H': ('h', R5, 'A\'s topology and document count per node; every grouping by k-means on document vectors'),
      'R': ('r', R5, 'A\'s topology and leaf-parent groups (B descriptions); random placement, seed 0')}
NAME = {'B': 'B', 'Gcen': 'G-cen', 'Gcen2': 'G-cen2', 'H': 'H', 'R': 'R'}
R = {t: run(t) for t in TH}
out, summary = [], {'tht': {}, 'contrasts': {}, 'trees': {}, 'build': {}}
out.append(f'### {S}, all 76 queries (Qwen3.5-4B, T=0, structured outputs, iteration 20)\n')
out.append('| run | tree | what it is | run seed | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for t, (tree, _, what) in TH.items():
    r = R[t]
    if not r:
        out.append(f'| {NAME[t]} | {tree} | {what} | | not run | | | | | | | | |'); continue
    d = {m: paired_diff(pq(R['B'], m), pq(r, m)) for m in M} if t != 'B' else None
    seed = 1 if t == 'Gcen2' else 0
    summary['tht'][t] = {k: r[k] for k in ['nDCG@10', 'Recall@100', 'llm_calls', 'parse_failures', 'prompt_tokens', 'generation_tokens', 'wall_sec', 'command']} | ({'vs_B': d} if d else {})
    out.append(f"| {NAME[t]} | {tree} | {what} | {seed} | {r['nDCG@10']:.2f} | {r['Recall@100']:.2f} | {fmt_ci(d['nDCG@10']) if d else '—'} | "
               f"{fmt_ci(d['Recall@100']) if d else '—'} | {cells(r)} |")
out.append('\n`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples). B and G-cen are the round-2/4 runs.')

CON = [('k-means bottom groups instead of A\'s, under a k-means top, A\'s shape (H: document counts matched; G-cen: leaf-parent counts)', 'Gcen', 'H'),
       ('random vs k-means placement of A\'s leaf-parents, A\'s shape', 'Gcen', 'R'),
       ('run seed 1 vs 0 on G-cen (noise)', 'Gcen', 'Gcen2'),
       ('fully cheap tree with A\'s shape vs reference', 'B', 'H'),
       ('random placement vs A\'s placement', 'B', 'R')]
out.append('\n### Contrasts (LLM walker, paired 95% CI, second minus first)\n')
out.append('| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |\n|---|---|---|---|')
for name, x, y in CON:
    if R[x] and R[y]:
        c = {m: paired_diff(pq(R[x], m), pq(R[y], m)) for m in M}
        summary['contrasts'][f'{y}-{x}'] = c | {'what': name}
        out.append(f"| {name} | {NAME[y]} − {NAME[x]} | {fmt_ci(c['nDCG@10'])} | {fmt_ci(c['Recall@100'])} |")
    else:
        out.append(f'| {name} | {NAME[y]} − {NAME[x]} | not run | |')

diag = {}
for f in [f'{R2}/diag_{S}-top-down-redesc+kmeans.json', f'{R4}/diag_{S}-g-cen+g-desc.json', f'{R5}/diag_{S}-h.json', f'{R5}/diag_{S}-r.json']:
    diag |= (load(f) or {}).get('trees', {})
walker = lambda t, k: load(f'{TH[t][1]}/walker_{S}_{TH[t][0]}_{k}.json')
oracle = lambda t: load(f'{TH[t][1]}/oracle_{S}_{TH[t][0]}.json')
wq = lambda w, m: np.array([q['per_iter'][-1][m] for q in w['per_query']], float)
out.append(f'\n### Trees: structure (Part 1) and embedding walker (Part 2), all queries\n')
out.append('| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |')
out.append('|---|---|---|---|---|---|---|---|---|')
for t in ['B', 'Gcen', 'H', 'R']:
    tree = TH[t][0]
    dg, o, cs = diag.get(tree), oracle(t), []
    for k in ['desc', 'centroid']:
        w, wb = walker(t, k), walker('B', k)
        if not w:
            cs.append('not run'); continue
        cs.append(f"{wq(w, 'nDCG@10').mean():.2f}" + ('' if t == 'B' else f" ({fmt_ci(paired_diff(wq(wb, 'nDCG@10'), wq(w, 'nDCG@10')))})"))
        summary['trees'].setdefault(t, {})[f'walker_{k}'] = {'nDCG@10': float(wq(w, 'nDCG@10').mean()), 'command': w['command']}
    orc = ' / '.join(f"{o['summary_by_iter'][str(n)]['gold_found_micro']*100:.1f}" for n in [5, 10, 20]) if o else 'not run'
    if dg:
        sh, g = dg['shape'], dg['gold']
        out.append(f"| {NAME[t]} ({tree}) | {sh['num_nodes']} | {sh['leaf_parent_nodes']} | {sh['max_depth']} | {g['d1_subtrees']['median']:g} | "
                   f"{g['lca_depth']['median']:g} | {orc} | {cs[0]} | {cs[1]} |")
    else:
        out.append(f'| {NAME[t]} ({tree}) | not run | | | | | {orc} | {cs[0]} | {cs[1]} |')

have = [t for t in ['B', 'Gcen', 'Gcen2', 'H', 'R'] if R[t]]
if len(have) > 1:
    subprocess.run([sys.executable, 'wrong_turn.py', '--runs', *have, '--out', f'{R5}/wrong_turn', '--fig', f'{LT}/figs/round5_wrong_turn.png'],
                   check=True, stdout=subprocess.DEVNULL)
    out.append('\n### Wrong turns (definition as in round 2)\n')
    out.append(open(f'{R5}/wrong_turn.md').read())

out.append('\n### Build cost (Figure 13 descriptions; H: all internal nodes; R: upper nodes only, leaf-parent descriptions from B)\n')
out.append('| tree | nodes described | LLM calls | first try valid | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours |\n|---|---|---|---|---|---|---|---|---|')
for t in ['H', 'R']:
    st = (load(f'{R5}/describe_{t}.json') or {}).get('stats')
    if st:
        summary['build'][t] = st
        out.append(f"| {t} | {st['nodes']} | {st['calls']} | {st['first_try_ok']} | {st['fallback_short_nodes']} | {st['failed_nodes']} | "
                   f"{st['prompt_tokens']:,} | {st['completion_tokens']:,} | {st['wall_sec']/3600:.2f} |")
    else:
        out.append(f'| {t} | not run | | | | | | | |')
bt = load(f'{R5}/build_round5_trees.json')
if bt:
    h, r = bt['H'], bt['R']
    out.append(f"\nConstruction (CPU, {bt['cpu_sec']:.0f} s for both; checks: {bt['checks']}). H: {h['kmeans_calls']} size-constrained k-means splits, "
               f"mean {h['kmeans_rounds_mean']:.1f} rounds, max {h['kmeans_rounds_max']} (30 = cap reached without convergence); "
               f"{h['leaf_parent_groups_identical_to_A']} of 2,162 leaf-parent groups identical to A's; "
               f"{h['doc_pairs_sharing_leaf_parent_in_A_kept_in_H']*100:.1f}% of document pairs that share a leaf-parent in A share one in H; "
               f"{h['doc_pairs_sharing_depth1_subtree_in_A_kept']*100:.1f}% of document pairs sharing a depth-1 subtree in A still do "
               f"(G-cen {bt['G-cen_doc_pairs_sharing_depth1_subtree_in_A_kept']*100:.1f}%, R {r['doc_pairs_sharing_depth1_subtree_in_A_kept']*100:.1f}%). "
               f"Documents per depth 3 / 4 / 5: A " + ' / '.join(f'{v:,}' for v in bt['A_doc_depth_hist'].values()) + ', H '
               + ' / '.join(f'{v:,}' for v in h['doc_depth_hist'].values()) + ', R ' + ' / '.join(f'{v:,}' for v in r['doc_depth_hist'].values())
               + f"; R: {r['leaf_parents_at_same_depth_as_in_A']*100:.0f}% of leaf-parents at the same depth as in A.")
    summary['construction'] = bt

open(f'{R5}/tables.md', 'w').write('\n'.join(out) + '\n')
save_json(summary, f'{R5}/summary.json', cmd='round5_report.py')

# figure: LLM walker nDCG@10 and Recall@100 with bootstrap 95% CI of the mean
COL = {'B': '#eb6834', 'Gcen': '#6250d6', 'Gcen2': '#6250d6', 'H': '#008300', 'R': '#e34948'}
HAT = {'Gcen2': '////'}
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
for ax, m in zip(axes, M):
    for i, t in enumerate(have):
        x = pq(R[t], m)
        bs = rng.choice(x, (10_000, len(x))).mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ax.bar(i, x.mean(), 0.62, color='white' if t in HAT else COL[t], edgecolor=COL[t], hatch=HAT.get(t), lw=1)
        ax.errorbar(i, x.mean(), [[x.mean() - lo], [hi - x.mean()]], color=INK, capsize=4, lw=1.2)
        ax.text(i + 0.33, x.mean(), f'{x.mean():.1f}', fontsize=8, color=INK, va='bottom')
    ax.set_xticks(range(len(have)), [NAME[t] for t in have])
    ax.set_ylabel(f'{m} (76 queries)')
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.suptitle('theoremqa_theorems, round 5: LLM walker by tree (mean, bootstrap 95% CI; Qwen3.5-4B, T=0)', color=INK)
fig.tight_layout(); fig.savefig(f'{LT}/figs/round5_tht.png', dpi=200)
print('\n'.join(out))
