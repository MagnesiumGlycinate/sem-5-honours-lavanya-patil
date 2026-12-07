"""Round 6 report: biology replication of the rounds 4-5 theoremqa_theorems (ThT) contrasts (all 103 biology queries, round-2 protocol).
Trees (scripts/build_round6_bio_trees.py): all keep the released hybrid tree's (HY) 2,055 leaf-parent groups and their released
descriptions; their upper nodes are described by Qwen3.5-4B with Figure 13.  B-bio = HY's placement; G-cen-bio = k-means placement on
leaf-parent centroids in HY's topology; R-bio = random placement in HY's topology; F-bio = regular depth-4 leaf-parent shape (F recipe).
Writes results/round6/{tables.md, summary.json, wrong_turn.*}, figs/round6_bio.png, figs/round6_replication.png, figs/round6_wrong_turn.png.
Every difference: paired bootstrap over queries (common.paired_diff, seed 0, 10,000 resamples), second minus first. Runs that did
not finish are reported as 'not run'."""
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

S, N = 'biology', 103
R6 = f'{LT}/results/round6'
load = lambda p: json.load(open(p)) if os.path.exists(p) else None
star = lambda r: '*' if r['ci95_bootstrap'][0] > 0 or r['ci95_bootstrap'][1] < 0 else ''
fmt_ci = lambda r: f"{r['diff_b_minus_a']:+.2f} [{r['ci95_bootstrap'][0]:+.2f}, {r['ci95_bootstrap'][1]:+.2f}]{star(r)}"
ALL = load(f'{LT}/results/part3/summary.json')['runs']
M = ['nDCG@10', 'Recall@100']


def run(subset, tag, n):
    r = [x for x in ALL if x['subset'] == subset and x.get('tag') == tag and x['num_eval_samples'] == n and 'nDCG@10' in x and x.get('exit_code') == 0]
    return r[0] if len(r) == 1 else None


def pq(r, m):
    df = pd.read_pickle(r['metrics_file'])
    return df[df.columns.get_level_values(0).unique()[-1]][m].to_numpy(float)


NAME = {'HY': 'HY', 'HY2': 'HY seed 1', 'BU': 'bottom-up', 'HYB': 'B-bio', 'HYG': 'G-cen-bio', 'HYR': 'R-bio', 'HYF': 'F-bio'}
TREE = {'HY': 'hybrid', 'HY2': 'hybrid', 'BU': 'bottom-up', 'HYB': 'hy-b', 'HYG': 'hy-gcen', 'HYR': 'hy-r', 'HYF': 'hy-f'}
WHAT = {'HY': 'released hybrid tree (released descriptions), round 4',
        'HY2': 'HY, run seed 1, round 4',
        'BU': 'released bottom-up tree, round 4',
        'HYB': "HY's topology and placement; upper descriptions by Qwen3.5-4B (reference for round 6)",
        'HYG': "HY's topology; leaf-parents placed by k-means on centroids",
        'HYR': "HY's topology; leaf-parents placed at random (seed 0)",
        'HYF': 'regular shape: 16 / 280 / 759 upper nodes, every leaf-parent at depth 4; k-means on centroids'}
R = {t: run(S, t, N) for t in NAME}
summary = {'runs': {}, 'contrasts': {}, 'trees': {}, 'build': {}}
cells = lambda r: (f"{r['llm_calls']} | {r['parse_failures']} ({r['parse_failure_rate']*100:.1f}%) | {r['prompt_tokens']:,} | "
                   f"{r['generation_tokens']:,} | {r['wall_sec']/60:.0f}")

out = [f'### biology, all {N} queries (Qwen3.5-4B, T=0, structured outputs, run seed 0 unless noted, iteration 20)\n',
       '| run | tree | what it is | nDCG@10 | Recall@100 | nDCG@10 − HY [95% CI] | nDCG@10 − B-bio [95% CI] | Recall@100 − B-bio [95% CI] | '
       'LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |', '|' + '---|' * 13]
for t in NAME:
    r = R[t]
    if not r:
        if t in ('HYB', 'HYG', 'HYR', 'HYF'):
            out.append(f'| {NAME[t]} | {TREE[t]} | {WHAT[t]} | not run | | | | | | | | | |')
        continue
    x = {m: pq(r, m) for m in M}
    vs_hy = fmt_ci(paired_diff(pq(R['HY'], 'nDCG@10'), x['nDCG@10'])) if t != 'HY' else '—'
    vs_b = [fmt_ci(paired_diff(pq(R['HYB'], m), x[m])) if R['HYB'] and t != 'HYB' else '—' for m in M]
    out.append(f"| {NAME[t]} | {TREE[t]} | {WHAT[t]} | {x['nDCG@10'].mean():.2f} | {x['Recall@100'].mean():.2f} | {vs_hy} | {vs_b[0]} | {vs_b[1]} | {cells(r)} |")
    summary['runs'][t] = {m: float(x[m].mean()) for m in M} | {k: r[k] for k in ['llm_calls', 'parse_failures', 'prompt_tokens', 'generation_tokens', 'wall_sec', 'command']}
out.append('\n`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples).')

# ---- replication: the same contrasts on ThT (76 queries) and biology (103 queries) ----
CON = [('G-cen − B', 'placement: k-means on centroids vs the reference placement (reference shape)', ('HYG', 'HYB'), ('Gcen', 'B')),
       ('R − G-cen', 'placement: random vs k-means on centroids (reference shape)', ('HYR', 'HYG'), ('R', 'Gcen')),
       ('R − B', 'placement: random vs the reference placement (reference shape)', ('HYR', 'HYB'), ('R', 'B')),
       ('G-cen − F', "shape: reference topology vs regular shape, both placed by k-means on centroids", ('HYG', 'HYF'), ('Gcen', 'F')),
       ('F − B', 'regular shape with k-means placement vs the reference tree', ('HYF', 'HYB'), ('F', 'B')),
       ('B − released', 'description writer: Qwen3.5-4B vs released (bio: upper nodes only; ThT: all internal nodes)', ('HYB', 'HY'), ('B', 'A')),
       ('seed 1 − seed 0', 'run-to-run noise (bio: HY; ThT: G-cen)', ('HY2', 'HY'), ('Gcen2', 'Gcen'))]
out.append('\n### Replication: the same contrasts on theoremqa_theorems (76 queries) and biology (103 queries)\n')
out.append('| contrast | what changes | ThT nDCG@10 [95% CI] | biology nDCG@10 [95% CI] | ThT Recall@100 [95% CI] | biology Recall@100 [95% CI] | '
           'pooled nDCG@10 [95% CI] (fixed effect) | runs (biology) |')
out.append('|' + '---|' * 8)
TH = {t: run('theoremqa_theorems', t, 76) for t in ['A', 'B', 'F', 'Gcen', 'Gcen2', 'R']}
for name, what, (bb, ba), (tb, ta) in CON:
    d = {}
    for key, rb, ra in [('tht', TH[tb], TH[ta]), ('bio', R[bb], R[ba])]:
        d[key] = {m: paired_diff(pq(ra, m), pq(rb, m)) for m in M} if rb and ra else None
    pooled = '—'
    if d['tht'] and d['bio']:
        a_, b_ = d['tht']['nDCG@10'], d['bio']['nDCG@10']
        w = np.array([1 / a_['se'] ** 2, 1 / b_['se'] ** 2]); e = np.array([a_['diff_b_minus_a'], b_['diff_b_minus_a']])
        est, se = float((w * e).sum() / w.sum()), float(1 / np.sqrt(w.sum()))
        q = float((w * (e - est) ** 2).sum())
        pooled = f'{est:+.2f} [{est - 1.96 * se:+.2f}, {est + 1.96 * se:+.2f}]' + ('*' if abs(est) > 1.96 * se else '') + f' (Q={q:.2f})'
        d['pooled_nDCG@10'] = {'estimate': est, 'se': se, 'ci95': [est - 1.96 * se, est + 1.96 * se], 'cochran_Q_1df': q}
    c = lambda key, m: fmt_ci(d[key][m]) if d[key] else 'not run'
    out.append(f"| {name} | {what} | {c('tht', 'nDCG@10')} | {c('bio', 'nDCG@10')} | {c('tht', 'Recall@100')} | {c('bio', 'Recall@100')} | {pooled} | "
               f"{NAME[bb]} − {NAME[ba]} |")
    summary['contrasts'][name] = d
out.append('\nThT rows are the round 2-5 runs (B = A structure with Qwen3.5-4B descriptions). Biology reference = B-bio (HY structure, '
           'HY leaf-parent descriptions, Qwen3.5-4B upper descriptions). Pooled = inverse-variance fixed-effect combination of the two '
           'subsets (normal SE of the paired mean differences); Q = Cochran\'s heterogeneity statistic (1 df; Q > 3.84 means the two '
           'subsets disagree at the 5% level). `*` = 95% CI excludes 0.')

# ---- trees: structure, oracle, embedding walkers ----
P1 = load(f'{LT}/results/part1/diag_{S}.json') or {}
diag = {'hybrid': P1.get('trees', {}).get('hybrid')}
for tr in ['hy-b', 'hy-gcen', 'hy-r', 'hy-f']:
    diag |= (load(f'{R6}/diag_{S}-{tr}.json') or {}).get('trees', {})
wfile = lambda tr, k: f'{LT}/results/part2/walker_{S}_{tr}_{k}.json' if tr == 'hybrid' else f'{R6}/walker_{S}_{tr}_{k}.json'
ofile = lambda tr: f'{LT}/results/part1/oracle_{S}_{tr}.json' if tr == 'hybrid' else f'{R6}/oracle_{S}_{tr}.json'
wq = lambda w, m: np.array([q['per_iter'][-1][m] for q in w['per_query']], float)
out.append(f'\n### Trees: structure (Part 1), oracle and embedding walkers (Part 2), all {N} queries\n')
out.append('| tree | nodes | upper nodes | leaf-parents | max depth | median d1 subtrees per query | median LCA depth | '
           'oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B-bio [95% CI]) | walker centroid nDCG@10 (− B-bio [95% CI]) |')
out.append('|' + '---|' * 10)
for t, tr in [('HY', 'hybrid'), ('HYB', 'hy-b'), ('HYG', 'hy-gcen'), ('HYR', 'hy-r'), ('HYF', 'hy-f')]:
    dg, o = diag.get(tr), load(ofile(tr))
    cs = []
    for k in ['desc', 'centroid']:
        w, wb = load(wfile(tr, k)), load(wfile('hy-b', k))
        if not w:
            cs.append('not run'); continue
        cs.append(f"{wq(w, 'nDCG@10').mean():.2f}" + (f" ({fmt_ci(paired_diff(wq(wb, 'nDCG@10'), wq(w, 'nDCG@10')))})" if wb and tr != 'hy-b' else ''))
        summary['trees'].setdefault(t, {})[f'walker_{k}'] = {'nDCG@10': float(wq(w, 'nDCG@10').mean()), 'command': w['command']}
    orc = ' / '.join(f"{o['summary_by_iter'][str(n)]['gold_found_micro']*100:.1f}" for n in [5, 10, 20]) if o else 'not run'
    if o:
        summary['trees'].setdefault(t, {})['oracle_gold_found_micro'] = {n: o['summary_by_iter'][str(n)]['gold_found_micro'] for n in [5, 10, 20, 40]}
    if dg:
        sh, g = dg['shape'], dg['gold']
        out.append(f"| {NAME[t]} ({tr}) | {sh['num_nodes']} | {sh['num_internal'] - sh['leaf_parent_nodes']} | {sh['leaf_parent_nodes']} | {sh['max_depth']} | "
                   f"{g['d1_subtrees']['median']:g} | {g['lca_depth']['median']:g} | {orc} | {cs[0]} | {cs[1]} |")
    else:
        out.append(f'| {NAME[t]} ({tr}) | not run | | | | | | {orc} | {cs[0]} | {cs[1]} |')

# ---- wrong turns ----
have = [t for t in ['HY', 'HYB', 'HYG', 'HYR', 'HYF'] if R[t]]
if len(have) > 1:
    subprocess.run([sys.executable, 'wrong_turn.py', '--subset', S, '--runs', *have, '--out', f'{R6}/wrong_turn',
                    '--fig', f'{LT}/figs/round6_wrong_turn.png'], check=True, stdout=subprocess.DEVNULL)
    out.append('\n### Wrong turns (definition as in round 2; run tags: HY, HYB = B-bio, HYG = G-cen-bio, HYR = R-bio, HYF = F-bio)\n')
    out.append(open(f'{R6}/wrong_turn.md').read())

# ---- build cost ----
out.append('\n### Build cost (Figure 13 descriptions of the upper nodes only; leaf-parent descriptions are HY\'s)\n')
out.append('| tree | nodes described | LLM calls | first try valid | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours (wall) |')
out.append('|' + '---|' * 9)
for t in ['HYB', 'HYG', 'HYR', 'HYF']:
    st = (load(f'{R6}/describe_{t}.json') or {}).get('stats')
    if st:
        summary['build'][t] = st
        out.append(f"| {NAME[t]} | {st['nodes']} | {st['calls']} | {st['first_try_ok']} | {st['fallback_short_nodes']} | {st['failed_nodes']} | "
                   f"{st['prompt_tokens']:,} | {st['completion_tokens']:,} | {st['wall_sec']/3600:.2f} |")
    else:
        out.append(f'| {NAME[t]} | not run | | | | | | | |')
out.append('\nThe two trees on one GPU were described concurrently on the same vLLM server, so each tree\'s wall time includes sharing the GPU.')
bt = load(f'{R6}/build_round6_bio_trees.json')
if bt:
    g, r, f = bt['G-cen-bio'], bt['R-bio'], bt['F-bio']
    hist = lambda h: ' / '.join(f'{v:,}' for v in h.values())
    out.append(f"\nConstruction (CPU, {bt['cpu_sec']:.0f} s for all four; checks: {bt['checks']}). G-cen-bio: {g['kmeans_calls']} size-constrained "
               f"k-means splits, mean {g['kmeans_rounds_mean']:.1f} rounds, {g['kmeans_calls_at_round_cap_50']} stopped at the 50-round cap "
               f"(sizes still exact). Document pairs sharing a depth-1 subtree in HY that still do: G-cen-bio {g['doc_pairs_sharing_depth1_subtree_in_HY_kept']*100:.1f}%, "
               f"R-bio {r['doc_pairs_sharing_depth1_subtree_in_HY_kept']*100:.1f}%, F-bio {f['doc_pairs_sharing_depth1_subtree_in_HY_kept']*100:.1f}%. "
               f"Leaf-parents at the same depth as in HY: G-cen-bio {g['leaf_parents_at_same_depth_as_in_HY']*100:.0f}%, R-bio {r['leaf_parents_at_same_depth_as_in_HY']*100:.0f}%. "
               f"Documents per depth 3 / 4 / 5 / 6: HY {hist(bt['HY_doc_depth_hist'])}, G-cen-bio {hist(g['doc_depth_hist'])}, R-bio {hist(r['doc_depth_hist'])}; "
               f"F-bio: all {bt['documents']:,} at depth 5 ({f['upper_nodes']} upper nodes: 1 / {bt['F_depths']['depth1']} / {bt['F_depths']['depth2']} / {bt['F_depths']['depth3']}).")
    summary['construction'] = bt

open(f'{R6}/tables.md', 'w').write('\n'.join(out) + '\n')
save_json(summary, f'{R6}/summary.json', cmd='round6_report.py')

# ---- figure 1: biology LLM walker by tree, bootstrap 95% CI of the mean ----
COL = {'HY': '#2a78d6', 'HY2': '#2a78d6', 'HYB': '#eb6834', 'HYG': '#6250d6', 'HYR': '#e34948', 'HYF': '#e87ba4'}
HAT = {'HY2': '////'}
bars = [t for t in ['HY', 'HY2', 'HYB', 'HYG', 'HYR', 'HYF'] if R[t]]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
for ax, m in zip(axes, M):
    for i, t in enumerate(bars):
        x = pq(R[t], m)
        bs = rng.choice(x, (10_000, len(x))).mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ax.bar(i, x.mean(), 0.62, color='white' if t in HAT else COL[t], edgecolor=COL[t], hatch=HAT.get(t), lw=1)
        ax.errorbar(i, x.mean(), [[x.mean() - lo], [hi - x.mean()]], color=INK, capsize=4, lw=1.2)
        ax.text(i + 0.33, x.mean(), f'{x.mean():.1f}', fontsize=8, color=INK, va='bottom')
    ax.set_xticks(range(len(bars)), [NAME[t] for t in bars], fontsize=8)
    ax.set_ylabel(f'{m} ({N} queries)')
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color=GRID, lw=0.6); ax.grid(axis='x', visible=False); ax.set_axisbelow(True)
fig.suptitle('biology, round 6: LLM walker by tree (mean, bootstrap 95% CI; Qwen3.5-4B, T=0)', color=INK)
fig.tight_layout(); fig.savefig(f'{LT}/figs/round6_bio.png', dpi=200); plt.close(fig)

# ---- figure 2: replication forest plot (ThT vs biology, nDCG@10) ----
rows = [(name, summary['contrasts'][name]) for name, *_ in CON if summary['contrasts'][name]['tht'] or summary['contrasts'][name]['bio']]
fig, ax = plt.subplots(figsize=(8.2, 0.62 * len(rows) + 1.3))
for i, (name, d) in enumerate(rows):
    y = len(rows) - 1 - i
    for key, dy, c, mk, lab_ in [('tht', 0.14, '#2a78d6', 'o', 'theoremqa_theorems (76 q)'), ('bio', -0.14, '#eb6834', 's', 'biology (103 q)')]:
        if not d[key]:
            continue
        r = d[key]['nDCG@10']
        ax.plot(r['ci95_bootstrap'], [y + dy] * 2, color=c, lw=2, solid_capstyle='round')
        ax.plot(r['diff_b_minus_a'], y + dy, mk, color=c, ms=7, mec='white', mew=1, label=lab_ if i == 0 else None)
        ax.text(max(r['ci95_bootstrap'][1], 0) + 0.6, y + dy, f"{r['diff_b_minus_a']:+.1f}", va='center', fontsize=7.5, color=INK2)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(range(len(rows)), [name for name, _ in rows][::-1])
ax.set_xlabel('nDCG@10 difference (paired bootstrap 95% CI)')
ax.grid(axis='y', visible=False)
ax.legend(frameon=False, fontsize=8, loc='lower left')
ax.set_title('Same contrasts on two BRIGHT subsets (biology reference: B-bio; ThT reference: B)', color=INK, fontsize=9.5)
fig.tight_layout(); fig.savefig(f'{LT}/figs/round6_replication.png', dpi=200); plt.close(fig)
print('\n'.join(out))
