"""Build tables (results/tables.md) and figs/*.png from results/part{1,2,3}/*.json.
Every number in the tables is read from a JSON that stores the command that produced it."""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import LT, SUBSETS, TREES

# Reference palette (dataviz skill), first three categorical slots: validated all-pairs in light mode.
TREE_COLORS = ['#2a78d6', '#eb6834', '#1baf7a']
GRAY = '#8a8984'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
SHORT = {'bottom-up': 'bottom-up', 'hybrid': 'hybrid', 'top-down': 'top-down',
         'top-down-after-dynamic-updates': 'top-down (dyn-upd)', 'placebo': 'placebo'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True})


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fig_dispersion():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, s in zip(axes, SUBSETS):
        d = load(f'{LT}/results/part1/diag_{s}.json')
        bins = ['1', '2', '3', '4+']
        w = 0.26
        for ti, t in enumerate(TREES[s]):
            rows = [r for r in d['trees'][t]['per_query'] if r['n_mapped'] > 0]
            v = np.array([r['d1_subtrees'] for r in rows])
            share = [np.mean(v == 1), np.mean(v == 2), np.mean(v == 3), np.mean(v >= 4)]
            ax.bar(np.arange(4) + (ti - 1) * w, np.array(share) * 100, w - 0.03, color=TREE_COLORS[ti],
                   label=f'{SHORT[t]} (median {np.median(v):g})')
        ax.set_xticks(range(4), bins)
        ax.set_xlabel('distinct depth-1 subtrees holding gold')
        ax.set_title(s)
        ax.legend(frameon=False, fontsize=7.5)
    axes[0].set_ylabel('% of queries')
    fig.suptitle('Gold dispersion: depth-1 subtrees per query', color=INK)
    fig.tight_layout()
    fig.savefig(f'{LT}/figs/gold_dispersion.png', dpi=200)


def fig_oracle():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, s in zip(axes, SUBSETS):
        for ti, t in enumerate(TREES[s]):
            d = load(f'{LT}/results/part1/oracle_{s}_{t}.json')
            if not d:
                continue
            Ns = sorted(int(k) for k in d['summary_by_iter'])
            y = [d['summary_by_iter'][str(n)]['gold_found_micro'] * 100 for n in Ns]
            ax.plot(Ns, y, color=TREE_COLORS[ti], lw=2, label=SHORT[t])
        ax.axvline(20, color=INK2, lw=0.8, ls='--')
        ax.text(20.5, 3, 'N=20 (default)', color=INK2, fontsize=7.5)
        ax.set_xlabel('iterations N (B=2 expansions each)')
        ax.set_title(s)
        ax.legend(frameon=False, fontsize=7.5, loc='center right')
    axes[0].set_ylabel('% of gold docs in prediction set')
    fig.suptitle('Oracle ceiling: perfect subtree scorer inside LATTICE search', color=INK)
    fig.tight_layout()
    fig.savefig(f'{LT}/figs/oracle_vs_N.png', dpi=200)


def ndcg_rows(s, first50=False):
    rows = []
    b = load(f'{LT}/results/part2/baselines_{s}.json')
    if b:
        key = 'first50' if first50 else 'all'
        rows += [('BM25 (Pyserini BoW)', b['bm25'][key]['nDCG@10'], b['bm25'][key]['Recall@100'], GRAY, None),
                 ('flat dense (Qwen3-Emb-0.6B)', b['flat_dense'][key]['nDCG@10'], b['flat_dense'][key]['Recall@100'], GRAY, None)]
    for ti, t in enumerate(TREES[s]):
        for k in ['desc', 'centroid']:
            d = load(f'{LT}/results/part2/walker_{s}_{t}_{k}.json')
            if not d:
                continue
            pq = d['per_query'][:50] if first50 else d['per_query']
            nd = np.mean([r['per_iter'][-1]['nDCG@10'] for r in pq])
            rc = np.mean([r['per_iter'][-1]['Recall@100'] for r in pq])
            rows.append((f'emb walker, {SHORT[t]}, {k}', nd, rc, TREE_COLORS[ti], '////' if k == 'desc' else None))
    p3 = load(f'{LT}/results/part3/summary.json')
    if p3 and first50:  # LLM runs used --num_eval_samples 50 (the first 50 queries), so they only belong in that table
        # released trees only (rounds 2-3 trees are reported in results/round{2,3}/tables.md)
        for r in sorted([r for r in p3['runs'] if r['subset'] == s and r['tree'] in TREES[s] and not r.get('tag')], key=lambda r: TREES[s].index(r['tree'])):
            if 'nDCG@10' in r and r['num_eval_samples'] == 50:
                ti = TREES[s].index(r['tree'])
                rows.append((f"LLM walker ({r['model'].split('/')[-1]}, n={r['num_eval_samples']}), {SHORT[r['tree']]}",
                             r['nDCG@10'], r['Recall@100'], TREE_COLORS[ti], 'xx'))
    return rows


def fig_ndcg():
    fig, axes = plt.subplots(3, 1, figsize=(8, 10.5))
    for ax, s in zip(axes, SUBSETS):
        rows = ndcg_rows(s, first50=True)
        y = np.arange(len(rows))[::-1]
        for yi, (name, nd, _, c, h) in zip(y, rows):
            ax.barh(yi, nd, 0.7, color=c if h is None else 'white', edgecolor=c, hatch=h, lw=1.2)
            ax.text(nd + 0.5, yi, f'{nd:.1f}', va='center', fontsize=7.5, color=INK)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
        ax.set_xlabel('nDCG@10 (first 50 queries)')
        ax.set_title(s)
        ax.grid(axis='y', visible=False)
    fig.suptitle('nDCG@10: baselines vs walkers (hatched = description vectors, x = LLM)', color=INK)
    fig.tight_layout()
    fig.savefig(f'{LT}/figs/ndcg_bars.png', dpi=200)


def tables():
    out = []
    out.append('### Tree shape\n\n| subset | tree | nodes | leaves | max depth | root branching | median branching (internal) | leaf-depth histogram | leaf-parent nodes |\n|---|---|---|---|---|---|---|---|---|')
    for s in SUBSETS:
        d = load(f'{LT}/results/part1/diag_{s}.json')
        for t in TREES[s]:
            x = d['trees'][t]['shape']
            out.append(f"| {s} | {t} | {x['num_nodes']} | {x['num_leaves']} | {x['max_depth']} | {x['root_branching']} | "
                       f"{x['branching_all_internal']['median']:g} | {x['leaf_depth_hist']} | {x['leaf_parent_nodes']} |")
    out.append('\n### Gold dispersion and structural bound\n\n| subset | tree | queries | gold (unmapped) | median d1 subtrees | mean d1 | median d2 | median LCA depth | median min expansions | share of queries reachable by bound at N=5/10/20 |\n|---|---|---|---|---|---|---|---|---|---|')
    for s in SUBSETS:
        d = load(f'{LT}/results/part1/diag_{s}.json')
        for t in TREES[s]:
            g = d['trees'][t]['gold']
            lb = g['share_queries_fully_reachable_lower_bound']
            out.append(f"| {s} | {t} | {g['num_queries']} | {g['gold_total']} ({g['gold_unmapped']}) | {g['d1_subtrees']['median']:g} | "
                       f"{g['d1_subtrees']['mean']:.2f} | {g['d2_subtrees']['median']:g} | {g['lca_depth']['median']:g} | "
                       f"{g['min_expansions']['median']:g} | {lb['5']*100:.0f}% / {lb['10']*100:.0f}% / {lb['20']*100:.0f}% |")
    out.append('\n### Oracle ceiling (share of gold docs in prediction set, micro)\n\n| subset | tree | N=5 | N=10 | N=20 | N=40 | nDCG@10 at N=20 |\n|---|---|---|---|---|---|---|')
    for s in SUBSETS:
        for t in TREES[s]:
            d = load(f'{LT}/results/part1/oracle_{s}_{t}.json')
            if d:
                sb = d['summary_by_iter']
                out.append(f"| {s} | {t} | " + ' | '.join(f"{sb[str(n)]['gold_found_micro']*100:.1f}" for n in [5, 10, 20, 40]) +
                           f" | {sb['20']['nDCG@10']:.1f} |")
    for first50 in [False, True]:
        out.append(f"\n### nDCG@10 / Recall@100 ({'first 50 queries' if first50 else 'all queries'})\n\n| subset | method | nDCG@10 | Recall@100 |\n|---|---|---|---|")
        for s in SUBSETS:
            for name, nd, rc, _, _ in ndcg_rows(s, first50):
                out.append(f'| {s} | {name} | {nd:.2f} | {rc:.2f} |')
    p3 = load(f'{LT}/results/part3/summary.json')
    if p3:
        out.append('\n### LATTICE run.py with the local LLM (iteration 20)\n\n| subset | tree | model | queries | nDCG@10 | Recall@100 | LLM calls | parse failures | wall time (min) | prompt tokens | generated tokens |\n|---|---|---|---|---|---|---|---|---|---|---|')
        for r in [r for r in p3['runs'] if not r.get('tag')]:  # Part 3 runs only; rounds 2-3 runs (tagged) are in results/round{2,3}/tables.md
            out.append(f"| {r['subset']} | {r['tree']} | {r['model']} | {r['num_eval_samples']} | {r['nDCG@10']:.2f} | {r['Recall@100']:.2f} | "
                       f"{r['llm_calls']} | {r['parse_failures']} ({r['parse_failure_rate']*100:.1f}%) | {r['wall_sec']/60:.0f} | "
                       f"{r['prompt_tokens']:,} | {r['generation_tokens']:,} |")
    open(f'{LT}/results/tables.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    os.makedirs(f'{LT}/figs', exist_ok=True)
    tables()
    fig_dispersion(); fig_oracle(); fig_ndcg()
