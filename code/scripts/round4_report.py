"""Round 4 report. (A) theoremqa_theorems shape control: G-cen / G-desc (A's topology, k-means placement of A's leaf-parents)
vs B with paired 95% CIs, G-cen − F (shape effect with a k-means top), Part 1/2 diagnostics, wrong turns, build cost.
(B) biology and robotics: released bottom-up vs hybrid under the round-2 protocol, all queries, + seed-1 noise floor if the
NEXT.md rule triggered. Writes results/round4/{tables.md,summary.json}, figs/round4_tht.png, figs/round4_bio_rob.png,
figs/round4_wrong_turn.png."""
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
from make_report import INK, INK2, TREE_COLORS

S = 'theoremqa_theorems'
R2, R3, R4 = (f'{LT}/results/round{i}' for i in (2, 3, 4))
load = lambda p: json.load(open(p)) if os.path.exists(p) else None
star = lambda r: '*' if r['ci95_bootstrap'][0] > 0 or r['ci95_bootstrap'][1] < 0 else ''
fmt_ci = lambda r: f"{r['diff_b_minus_a']:+.2f} [{r['ci95_bootstrap'][0]:+.2f}, {r['ci95_bootstrap'][1]:+.2f}]{star(r)}"
ALL = load(f'{LT}/results/part3/summary.json')['runs']


def run(subset, tag, n):
    r = [x for x in ALL if x['subset'] == subset and x.get('tag') == tag and x['num_eval_samples'] == n and 'nDCG@10' in x]
    return r[0] if len(r) == 1 else None


def pq(r, m):
    df = pd.read_pickle(r['metrics_file'])
    return df[df.columns.get_level_values(0).unique()[-1]][m].to_numpy(float)


cells = lambda r: (f"{r['llm_calls']} | {r['parse_failures']} ({r['parse_failure_rate']*100:.1f}%) | {r['prompt_tokens']:,} | "
                   f"{r['generation_tokens']:,} | {r['wall_sec']/60:.0f}")
out, summary = [], {'tht': {}, 'contrasts': {}, 'trees': {}, 'build': {}, 'bio_rob': {}}

# ---------------- (A) theoremqa_theorems ----------------
TH = {'B': ('top-down-redesc', R2, "A's topology and leaf-parents, A's placement (B descriptions)"),
      'F': ('kmupper-tdleaves', R3, "A's leaf-parents, k-means upper levels, regular depth-5 shape"),
      'Gcen': ('g-cen', R4, "A's topology and leaf-parents, placement by k-means on leaf-parent centroids"),
      'Gdesc': ('g-desc', R4, "A's topology and leaf-parents, placement by k-means on B leaf-parent description embeddings")}
NAME = {'B': 'B', 'F': 'F', 'Gcen': 'G-cen', 'Gdesc': 'G-desc'}
R = {t: run(S, t, 76) for t in TH}
out.append(f'### (A) {S}, all 76 queries: shape control (Qwen3.5-4B, T=0, structured outputs, --run_seed 0, iteration 20)\n')
out.append('| run | tree | what it is | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for t, (tree, _, what) in TH.items():
    r = R[t]
    if not r:
        out.append(f'| {NAME[t]} | {tree} | {what} | not run | | | | | | | | |'); continue
    d = {m: paired_diff(pq(R['B'], m), pq(r, m)) for m in ['nDCG@10', 'Recall@100']} if t != 'B' and R['B'] else None
    summary['tht'][t] = {k: r[k] for k in ['nDCG@10', 'Recall@100', 'llm_calls', 'parse_failures', 'prompt_tokens', 'generation_tokens', 'wall_sec', 'command']} | ({'vs_B': d} if d else {})
    out.append(f"| {NAME[t]} | {tree} | {what} | {r['nDCG@10']:.2f} | {r['Recall@100']:.2f} | {fmt_ci(d['nDCG@10']) if d else '—'} | "
               f"{fmt_ci(d['Recall@100']) if d else '—'} | {cells(r)} |")
out.append('\n`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples). B and F are the round-2/3 runs.')

CON = [('placement by k-means, A\'s shape kept (grouping at fixed shape)', 'B', 'Gcen'),
       ('shape, with a k-means top: A\'s irregular shape vs F\'s regular depth-5 shape', 'F', 'Gcen'),
       ('clustering vectors: description embeddings vs centroids', 'Gcen', 'Gdesc')]
out.append('\n### (A) Contrasts (LLM walker, paired 95% CI, second minus first)\n')
out.append('| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |\n|---|---|---|---|')
for name, x, y in CON:
    if R[x] and R[y]:
        c = {m: paired_diff(pq(R[x], m), pq(R[y], m)) for m in ['nDCG@10', 'Recall@100']}
        summary['contrasts'][f'{y}-{x}'] = c | {'what': name}
        out.append(f"| {name} | {NAME[y]} − {NAME[x]} | {fmt_ci(c['nDCG@10'])} | {fmt_ci(c['Recall@100'])} |")
    else:
        out.append(f'| {name} | {NAME[y]} − {NAME[x]} | not run | |')

diag = {}
for f in [f'{R2}/diag_{S}-top-down-redesc+kmeans.json', f'{R3}/diag_{S}-td-kmleaves+kmupper-tdleaves+kmeans-d5.json', f'{R4}/diag_{S}-g-cen+g-desc.json']:
    diag |= (load(f) or {}).get('trees', {})
walker = lambda t, k: load(f'{TH[t][1]}/walker_{S}_{TH[t][0]}_{k}.json')
oracle = lambda t: load(f'{TH[t][1]}/oracle_{S}_{TH[t][0]}.json')
wq = lambda w, m: np.array([q['per_iter'][-1][m] for q in w['per_query']], float)
out.append(f'\n### (A) Trees: structure (Part 1) and embedding walker (Part 2), {S}, all queries\n')
out.append('| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |')
out.append('|---|---|---|---|---|---|---|---|---|')
for t, (tree, _, _) in TH.items():
    dg, o, cs = diag.get(tree), oracle(t), []
    for k in ['desc', 'centroid']:
        w, wb = walker(t, k), walker('B', k)
        if not w:
            cs.append('not run'); continue
        cs.append(f"{wq(w, 'nDCG@10').mean():.2f}" + ('' if t == 'B' else f" ({fmt_ci(paired_diff(wq(wb, 'nDCG@10'), wq(w, 'nDCG@10')))})"))
        summary['trees'].setdefault(t, {})[f'walker_{k}'] = {'nDCG@10': float(wq(w, 'nDCG@10').mean()), 'command': w['command']}
    if dg:
        sh, g = dg['shape'], dg['gold']
        orc = ' / '.join(f"{o['summary_by_iter'][str(n)]['gold_found_micro']*100:.1f}" for n in [5, 10, 20]) if o else 'not run'
        out.append(f"| {NAME[t]} ({tree}) | {sh['num_nodes']} | {sh['leaf_parent_nodes']} | {sh['max_depth']} | {g['d1_subtrees']['median']:g} | "
                   f"{g['lca_depth']['median']:g} | {orc} | {cs[0]} | {cs[1]} |")
    else:
        out.append(f'| {NAME[t]} ({tree}) | not run | | | | | | {cs[0]} | {cs[1]} |')

have = [t for t in TH if R[t]]
if len(have) > 1:
    subprocess.run([sys.executable, 'wrong_turn.py', '--runs', *have, '--out', f'{R4}/wrong_turn', '--fig', f'{LT}/figs/round4_wrong_turn.png'],
                   check=True, stdout=subprocess.DEVNULL)
    out.append('\n### (A) Wrong turns (definition as in round 2)\n')
    out.append(open(f'{R4}/wrong_turn.md').read())

bt = load(f'{R4}/build_round4_trees.json')
out.append('\n### (A) Build cost: Figure 13 descriptions for the upper nodes only (leaf-parent descriptions reused from B)\n')
out.append('| tree | upper nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours |\n|---|---|---|---|---|---|---|---|')
for t in ['Gcen', 'Gdesc']:
    st = (load(f'{R4}/describe_{t}.json') or {}).get('stats')
    if st:
        summary['build'][t] = st
        out.append(f"| {NAME[t]} | {st['nodes']} | {st['calls']} | {st['fallback_short_nodes']} | {st['failed_nodes']} | {st['prompt_tokens']:,} | "
                   f"{st['completion_tokens']:,} | {st['wall_sec']/3600:.2f} |")
    else:
        out.append(f'| {NAME[t]} | not run | | | | | | |')
if bt:
    g = lambda k: bt[k]
    out.append(f"\nPlacement (CPU, {bt['cpu_sec']:.0f} s for both): share of leaf-parent pairs under the same depth-1 node in A that stay together: "
               f"G-cen {g('G-cen')['depth1_pairs_kept_together_share']*100:.0f}%, G-desc {g('G-desc')['depth1_pairs_kept_together_share']*100:.0f}%; "
               f"leaf-parents at the same depth as in A: {g('G-cen')['leaf_parents_at_same_depth_as_in_A']*100:.0f}% / "
               f"{g('G-desc')['leaf_parents_at_same_depth_as_in_A']*100:.0f}%. Documents per depth 3 / 4 / 5: A "
               + ' / '.join(f"{v:,}" for v in g('G-cen')['doc_depth_hist_A'].values()) + ', G-cen '
               + ' / '.join(f"{v:,}" for v in g('G-cen')['doc_depth_hist_G'].values()) + ', G-desc '
               + ' / '.join(f"{v:,}" for v in g('G-desc')['doc_depth_hist_G'].values()) + '.')

# ---------------- (B) biology and robotics ----------------
NQ = {'biology': 103, 'robotics': 101}
P3 = {(x['subset'], x['tree']): x for x in ALL if not x.get('tag') and x['num_eval_samples'] == 50}
PAPER = {'biology': 53.3, 'robotics': 31.8}
for s, n in NQ.items():
    BU, HY, HY2 = run(s, 'BU', n), run(s, 'HY', n), run(s, 'HY2', n)
    rule = load(f'{R4}/seed1_rule_{s}.json')
    out.append(f'\n### (B) {s}, all {n} queries: released bottom-up vs hybrid (round-2 protocol: Qwen3.5-4B, T=0, structured outputs)\n')
    out.append('| run | tree | seed | nDCG@10 | Recall@100 | − hybrid seed 0: nDCG@10 [95% CI] | Recall@100 [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |')
    out.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for tag, r, tree, seed in [('HY', HY, 'hybrid', 0), ('BU', BU, 'bottom-up', 0), ('HY2', HY2, 'hybrid', 1)]:
        if not r:
            out.append(f"| {tag} | {tree} | {seed} | {'not run (seed-1 rule: no)' if tag == 'HY2' and rule and not rule['seed1_run'] else 'not run'} | | | | | | | | |")
            continue
        d = {m: paired_diff(pq(HY, m), pq(r, m)) for m in ['nDCG@10', 'Recall@100']} if tag != 'HY' and HY else None
        summary['bio_rob'].setdefault(s, {})[tag] = {k: r[k] for k in ['nDCG@10', 'Recall@100', 'llm_calls', 'parse_failures', 'prompt_tokens', 'generation_tokens', 'wall_sec', 'command']} | ({'vs_HY': d} if d else {})
        out.append(f"| {tag} | {tree} | {seed} | {r['nDCG@10']:.2f} | {r['Recall@100']:.2f} | {fmt_ci(d['nDCG@10']) if d else '—'} | "
                   f"{fmt_ci(d['Recall@100']) if d else '—'} | {cells(r)} |")
    if rule:
        rr = rule['bottom_up_minus_hybrid_nDCG@10']
        out.append(f"\nSeed-1 rule (NEXT.md, fixed before the runs): bottom-up − hybrid = {fmt_ci(rr)} → seed-1 run **{'yes' if rule['seed1_run'] else 'no'}** "
                   "(yes if |difference| < 4 nDCG@10, or the CI excludes 0 with its nearest bound within 1 point of 0).")
    ctx = [f"Part 3 (T=1, unconstrained JSON, first 50 queries): bottom-up {P3[(s, 'bottom-up')]['nDCG@10']:.2f}, hybrid {P3[(s, 'hybrid')]['nDCG@10']:.2f}"
           if (s, 'bottom-up') in P3 and (s, 'hybrid') in P3 else '', f"paper Table 2, Qwen3.5-4B: {PAPER[s]}"]
    for t in ['bottom-up', 'hybrid']:
        w = {k: load(f'{LT}/results/part2/walker_{s}_{t}_{k}.json') for k in ['desc', 'centroid']}
        if all(w.values()):
            ctx.append(f"embedding walker {t} desc / centroid {wq(w['desc'], 'nDCG@10').mean():.2f} / {wq(w['centroid'], 'nDCG@10').mean():.2f}")
    out.append('\nContext: ' + '; '.join(c for c in ctx if c) + '.')

open(f'{R4}/tables.md', 'w').write('\n'.join(out) + '\n')
save_json(summary, f'{R4}/summary.json')
print('\n'.join(out))

# ---------------- figures ----------------
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e4e3df', 'axes.axisbelow': True, 'axes.edgecolor': INK2})
rng = np.random.default_rng(0)


def bars(ax, items, metric, ylabel):
    for i, (label, r, c, h) in enumerate(items):
        x = pq(r, metric)
        boot = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ax.bar(i, x.mean(), 0.62, color='white' if h else c, edgecolor=c, hatch=h, lw=1.2)
        ax.errorbar(i, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], color=INK, capsize=4, lw=1)
        ax.text(i + 0.34, x.mean(), f'{x.mean():.1f}', va='center', fontsize=7.5, color=INK)
    ax.set_xticks(range(len(items)), [it[0] for it in items], fontsize=7)
    ax.set_ylabel(ylabel); ax.grid(axis='x', visible=False)


COL = {'B': '#eb6834', 'F': '#e87ba4', 'Gcen': '#6250d6', 'Gdesc': '#6250d6'}
LBL = {'B': "B\nA's shape,\nA's placement", 'F': 'F\nregular depth-5 shape,\nk-means top', 'Gcen': "G-cen\nA's shape,\nk-means (centroids)",
       'Gdesc': "G-desc\nA's shape,\nk-means (descriptions)"}
if len(have) > 1:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, m in zip(axes, ['nDCG@10', 'Recall@100']):
        bars(ax, [(LBL[t], R[t], COL[t], '////' if t == 'Gdesc' else None) for t in have], m, f'{m} (76 queries)')
    fig.suptitle('theoremqa_theorems: same topology, different placement (LLM walker, mean with bootstrap 95% CI)', color=INK)
    fig.tight_layout(); fig.savefig(f'{LT}/figs/round4_tht.png', dpi=200)

panels = [(s, [(f'{lab}\n{tree}, seed {sd}', r, TREE_COLORS[ci], h) for lab, tree, sd, ci, h in
               [('HY', 'hybrid', 0, 1, None), ('BU', 'bottom-up', 0, 0, None), ('HY2', 'hybrid', 1, 1, '////')]
               for r in [run(s, lab, n)] if r]) for s, n in NQ.items()]
panels = [(s, it) for s, it in panels if it]
if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.4), squeeze=False)
    for ax, (s, items) in zip(axes[0], panels):
        bars(ax, items, 'nDCG@10', f'nDCG@10 ({NQ[s]} queries)')
        ax.set_title(s)
    fig.suptitle('Released bottom-up vs hybrid trees, LLM walker (Qwen3.5-4B, T=0), mean with bootstrap 95% CI', color=INK)
    fig.tight_layout(); fig.savefig(f'{LT}/figs/round4_bio_rob.png', dpi=200)
