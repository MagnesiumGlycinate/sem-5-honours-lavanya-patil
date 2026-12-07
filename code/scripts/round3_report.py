"""Round 3 report (theoremqa_theorems, all 76 queries): LLM walker on trees B, C, C5, E, F with paired 95% CIs vs B,
the 2x2 contrasts (upper levels from A or k-means) x (leaf groups from A or k-means), Part 1/2 diagnostics, wrong turns,
and the description build cost. Writes results/round3/{tables.md,summary.json}, figs/round3_llm.png, figs/round3_trees.png.
B and C are the round-2 runs (same protocol: Qwen3.5-4B, temperature 0, structured outputs, --run_seed 0, Figure 13)."""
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
from make_report import INK, INK2

S = 'theoremqa_theorems'
R2, R3 = f'{LT}/results/round2', f'{LT}/results/round3'
# tag: (tree version, round dir of its diagnostics/walkers, upper levels, leaf groups, depth)
TREES = {'B': ('top-down-redesc', 'round2', 'A', 'A', 'A (2-5)'),
         'C': ('kmeans', 'round2', 'k-means', 'k-means', '4'),
         'C5': ('kmeans-d5', 'round3', 'k-means', 'k-means (= C)', '5'),
         'E': ('td-kmleaves', 'round3', 'A', 'k-means', 'A (2-5)'),
         'F': ('kmupper-tdleaves', 'round3', 'k-means', 'A', '5')}
DESC = {'B': "A's structure", 'C': 'k-means, depth 4', 'C5': "k-means, depth 5 (C's leaf groups)",
        'E': "A's upper levels, k-means leaf groups", 'F': "k-means upper levels (depth 5), A's leaf groups"}
# Reference palette (dataviz), categorical slots 1-5 in fixed order (A blue, B orange, C aqua, E yellow, F magenta);
# colour follows the tree across all figures; C5 is C rebuilt deeper, so it keeps C's hue with a hatch texture.
COLOR = {'A': '#2a78d6', 'B': '#eb6834', 'C': '#1baf7a', 'C5': '#1baf7a', 'E': '#eda100', 'F': '#e87ba4'}  # C5 = C's hue + hatch
HATCH = {'C5': '////'}
ORDER = list(TREES)
load = lambda p: json.load(open(p)) if os.path.exists(p) else None
fmt_ci = lambda r: f"{r['diff_b_minus_a']:+.2f} [{r['ci95_bootstrap'][0]:+.2f}, {r['ci95_bootstrap'][1]:+.2f}]" + ('*' if r['ci95_bootstrap'][0] > 0 or r['ci95_bootstrap'][1] < 0 else '')

runs = {r['tag']: r for r in load(f'{LT}/results/part3/summary.json')['runs'] if r.get('tag') in TREES and r['subset'] == S and r['num_eval_samples'] == 76}


def per_query(tag, metric):
    df = pd.read_pickle(runs[tag]['metrics_file'])
    return df[df.columns.get_level_values(0).unique()[-1]][metric].to_numpy(dtype=float)


diag = {}
for f in [f'{R2}/diag_{S}-top-down-redesc+kmeans.json', f'{R3}/diag_{S}-td-kmleaves+kmupper-tdleaves+kmeans-d5.json']:
    diag |= (load(f) or {}).get('trees', {})
walker = lambda tag, k: load(f"{LT}/results/{TREES[tag][1]}/walker_{S}_{TREES[tag][0]}_{k}.json")
oracle = lambda tag: load(f"{LT}/results/{TREES[tag][1]}/oracle_{S}_{TREES[tag][0]}.json")
wq = lambda w, m: np.array([q['per_iter'][-1][m] for q in w['per_query']], float)

out, summary = [], {'runs': {}, 'contrasts': {}, 'trees': {}, 'build': {}}
out.append(f'### LLM walker, {S}, all 76 queries (Qwen3.5-4B, temperature 0, structured outputs, --run_seed 0, iteration 20)\n')
out.append('| run | tree | upper levels | leaf groups | doc depth | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for tag in ORDER:
    t, _, up, lf, dep = TREES[tag]
    r = runs.get(tag)
    if not r or 'nDCG@10' not in r:
        out.append(f'| {tag} | {t} | {up} | {lf} | {dep} | not run | | | | | | | | |'); continue
    row = {k: r[k] for k in ['nDCG@10', 'Recall@100', 'llm_calls', 'parse_failures', 'prompt_tokens', 'generation_tokens', 'wall_sec', 'command']}
    if tag != 'B' and 'B' in runs:
        row['vs_B'] = {m: paired_diff(per_query('B', m), per_query(tag, m)) for m in ['nDCG@10', 'Recall@100']}
    d = row.get('vs_B')
    out.append(f"| {tag} | {t} | {up} | {lf} | {dep} | {r['nDCG@10']:.2f} | {r['Recall@100']:.2f} | {fmt_ci(d['nDCG@10']) if d else '—'} | "
               f"{fmt_ci(d['Recall@100']) if d else '—'} | {r['llm_calls']} | {r['parse_failures']} ({r['parse_failure_rate']*100:.1f}%) | "
               f"{r['prompt_tokens']:,} | {r['generation_tokens']:,} | {r['wall_sec']/60:.0f} |")
    summary['runs'][tag] = row
out.append('\n`*` = 95% CI excludes 0. Paired bootstrap over the 76 queries (seed 0, 10,000 resamples). B and C are the round-2 runs.')

# 2x2 contrasts (all on LLM nDCG@10 / Recall@100, paired over queries)
CONTRASTS = [('leaf groups, under A upper levels', 'B', 'E'), ('leaf groups, under k-means upper levels (depth 5)', 'F', 'C5'),
             ('upper levels, with A leaf groups', 'B', 'F'), ('upper levels, with k-means leaf groups', 'E', 'C5'),
             ('depth 4 → 5, same k-means leaf groups', 'C', 'C5')]
out.append('\n### 2×2 contrasts (LLM walker, paired 95% CI, second minus first)\n')
out.append('| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |\n|---|---|---|---|')
for name, x, y in CONTRASTS:
    if x in runs and y in runs and 'nDCG@10' in runs[x] and 'nDCG@10' in runs[y]:
        c = {m: paired_diff(per_query(x, m), per_query(y, m)) for m in ['nDCG@10', 'Recall@100']}
        summary['contrasts'][f'{y}-{x}'] = c | {'what': name}
        out.append(f"| {name} | {y} − {x} | {fmt_ci(c['nDCG@10'])} | {fmt_ci(c['Recall@100'])} |")
    else:
        out.append(f'| {name} | {y} − {x} | not run | |')

# 2x2 main effects and interaction. Per query q (all four runs share the 76 queries):
#   upper-levels effect = [(F + C5) - (B + E)] / 2   (k-means minus A upper levels, averaged over both leaf groupings)
#   leaf-groups effect  = [(E + C5) - (B + F)] / 2   (k-means minus A leaf groups, averaged over both upper levels)
#   interaction         = (C5 - F) - (E - B)         (how much the leaf-group effect changes when the upper levels are k-means)
# CI: paired bootstrap of the per-query contrast (seed 0, 10,000 resamples), computed as paired_diff(0, contrast).
EFFECTS = [('main effect: upper levels (k-means − A)', '[(F + C5) − (B + E)] / 2', lambda v: (v['F'] + v['C5'] - v['B'] - v['E']) / 2),
           ('main effect: leaf groups (k-means − A)', '[(E + C5) − (B + F)] / 2', lambda v: (v['E'] + v['C5'] - v['B'] - v['F']) / 2),
           ('interaction: upper × leaf groups', '(C5 − F) − (E − B)', lambda v: v['C5'] - v['F'] - v['E'] + v['B']),
           ('depth 4 → 5 (same k-means leaf groups)', 'C5 − C', lambda v: v['C5'] - v['C'])]
out.append('\n### 2×2 main effects, interaction, and depth (LLM walker, per-query contrasts, paired 95% CI)\n')
out.append('| effect | per-query contrast | nDCG@10 [95% CI] | Recall@100 [95% CI] |\n|---|---|---|---|')
if all(t in runs and 'nDCG@10' in runs[t] for t in ['B', 'C', 'C5', 'E', 'F']):
    for name, formula, f in EFFECTS:
        c = {m: paired_diff(np.zeros(76), f({t: per_query(t, m) for t in ['B', 'C', 'C5', 'E', 'F']})) for m in ['nDCG@10', 'Recall@100']}
        summary['contrasts'][name] = c | {'formula': formula}
        out.append(f"| {name} | {formula} | {fmt_ci(c['nDCG@10'])} | {fmt_ci(c['Recall@100'])} |")
    # Reading rule agreed for the summary: if |C5 - C| < ~4 nDCG@10 (the ThT seed-to-seed noise level, A2 - A CI ±~4),
    # depth/shape barely matters and the upper-level effect is read as grouping; otherwise it is flagged as mixed with shape.
    dc = summary['contrasts']['depth 4 → 5 (same k-means leaf groups)']['nDCG@10']['diff_b_minus_a']
    summary['upper_effect_reading'] = 'grouping' if abs(dc) < 4 else 'mixed with shape'
    out.append(f"\nReading rule (agreed before the results): C5 − C = {dc:+.2f} nDCG@10, "
               + ("under the ~4-point noise level, so the upper-levels main effect is read as an effect of **grouping**."
                  if abs(dc) < 4 else "at or above the ~4-point noise level, so the upper-levels main effect is flagged as **mixed with shape** (depth / branching), not grouping alone."))
else:
    out.append('| (needs B, C, C5, E, F) | | not run | |')
out.append("\nShape caveat: F and C5 do not only swap in k-means upper levels; they also change the *shape* of the upper levels. Their "
           "upper levels are regular, 22 / 252 / 738 / 2,162 (F) or 2,201 (C5) nodes at depths 1–4 with every document at depth 5, "
           "while A's (B, E) are irregular: 22 / 252 nodes at depths 1–2, then leaf-parents at depths 2, 3 and 4 (64 / 1,876 / 222) "
           "and documents at depths 3, 4 and 5 (1,139 / 20,588 / 2,112). The depth-3 count 738 is the geometric mean of 252 and 2,162, "
           "so F and C5 have ~2.9 children per node at depths 2→3 and 3→4, where A's depth-2 nodes have ~12 children and most of its depth-3 nodes are already leaf-parents. The 'upper levels' main effect therefore "
           "mixes how the upper levels group things with their shape and with narrower slates near the bottom.")

out.append(f'\n### Trees B, C, C5, E, F: structure (Part 1) and embedding walker (Part 2), {S}, all queries\n')
out.append('| tree | nodes | internal | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |')
out.append('|---|---|---|---|---|---|---|---|---|---|')
for tag in ORDER:
    t = TREES[tag][0]
    dg, o = diag.get(t), oracle(tag)
    cells = []
    for k in ['desc', 'centroid']:
        w, wb = walker(tag, k), walker('B', k)
        if not w:
            cells.append('not run'); continue
        nd = wq(w, 'nDCG@10').mean()
        cells.append(f'{nd:.2f}' + ('' if tag == 'B' or not wb else f" ({fmt_ci(paired_diff(wq(wb, 'nDCG@10'), wq(w, 'nDCG@10')))})"))
        summary['trees'].setdefault(tag, {})[f'walker_{k}'] = {'nDCG@10': float(nd), 'Recall@100': float(wq(w, 'Recall@100').mean()), 'command': w['command']}
    if dg:
        sh, g = dg['shape'], dg['gold']
        orc = ' / '.join(f"{o['summary_by_iter'][str(n)]['gold_found_micro']*100:.1f}" for n in [5, 10, 20]) if o else 'not run'
        n_int = sh['num_nodes'] - sh['num_leaves']
        out.append(f"| {tag} ({t}) | {sh['num_nodes']} | {n_int} | {sh['leaf_parent_nodes']} | {sh['max_depth']} | {g['d1_subtrees']['median']:g} | "
                   f"{g['lca_depth']['median']:g} | {orc} | {cells[0]} | {cells[1]} |")
    else:
        out.append(f'| {tag} ({t}) | not run | | | | | | | {cells[0]} | {cells[1]} |')

# Wrong turns (same definition as round 2)
have = [t for t in ORDER if t in runs and 'nDCG@10' in runs[t]]
if have:
    subprocess.run([sys.executable, 'wrong_turn.py', '--runs', *have, '--out', f'{R3}/wrong_turn', '--fig', f'{LT}/figs/round3_wrong_turn.png'], check=True,
                   stdout=subprocess.DEVNULL)
    out.append('\n### Wrong turns (shallowest depth where the walker opened no node on any gold path; definition in results/round2/wrong_turn.json)\n')
    out.append(open(f'{R3}/wrong_turn.md').read())

out.append('\n### Build cost of the node descriptions (Qwen3.5-4B, 1× RTX A4000, Figure 13 prompt)\n')
out.append('| tree | internal nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours | per 100K docs (scaled linearly) |')
out.append('|---|---|---|---|---|---|---|---|---|')
n_docs = 23839
for tag in ORDER:
    st = (load(f"{LT}/results/{TREES[tag][1]}/describe_{tag}.json") or {}).get('stats')
    if not st:
        out.append(f'| {tag} | not run | | | | | | | |'); continue
    gpu_h = st['wall_sec'] / 3600
    nodes = st['nodes'] + st.get('resumed_nodes', 0)
    out.append(f"| {tag} | {nodes} | {st['calls']} | {st['fallback_short_nodes'] + st.get('resumed_fallback_short_nodes', 0)} | {st['failed_nodes']} | "
               f"{st['prompt_tokens']:,} | {st['completion_tokens']:,} | {gpu_h:.2f} | {gpu_h * 100000 / n_docs:.1f} GPU-h, "
               f"{st['prompt_tokens'] * 100000 / n_docs / 1e6:.1f}M in / {st['completion_tokens'] * 100000 / n_docs / 1e6:.1f}M out |")
    summary['build'][tag] = {k: v for k, v in st.items()}
bt = load(f'{R3}/build_round3_trees.json')
if bt:
    out.append(f"\nk-means grouping for E, F, C5: {bt['cpu_sec']:.0f} s on CPU in total (C: 17 s). Paper reference: about 6 h per 100K documents for its top-down build.")
open(f'{R3}/tables.md', 'w').write('\n'.join(out) + '\n')
save_json(summary, f'{R3}/summary.json')
print('\n'.join(out))

# ---------------- figures ----------------
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e4e3df', 'axes.axisbelow': True, 'axes.edgecolor': INK2})
rng = np.random.default_rng(0)
if have:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    for ax, m in zip(axes, ['nDCG@10', 'Recall@100']):
        for i, tag in enumerate(have):
            x = per_query(tag, m)
            boot = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            ax.bar(i, x.mean(), 0.62, color='white' if tag in HATCH else COLOR[tag], edgecolor=COLOR[tag], hatch=HATCH.get(tag), lw=1.2)
            ax.errorbar(i, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], color=INK, capsize=4, lw=1)
            ax.text(i + 0.34, x.mean(), f'{x.mean():.1f}', va='center', fontsize=7.5, color=INK)
        ax.set_xticks(range(len(have)), [f'{t}\n{TREES[t][2]} upper\n{TREES[t][3].split(" ")[0]} leaves' for t in have], fontsize=7)
        ax.set_ylabel(f'{m} (76 queries)')
        ax.grid(axis='x', visible=False)
    fig.suptitle('LLM walker on theoremqa_theorems by tree (mean, bootstrap 95% CI; Qwen3.5-4B, T=0)', color=INK)
    fig.tight_layout(); fig.savefig(f'{LT}/figs/round3_llm.png', dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
for tag in ORDER:
    o = oracle(tag)
    if o:
        Ns = sorted(int(k) for k in o['summary_by_iter'])
        axes[0].plot(Ns, [o['summary_by_iter'][str(n)]['gold_found_micro'] * 100 for n in Ns], color=COLOR[tag], lw=1.8, ls='--' if tag in HATCH else '-', label=f'{tag}: {DESC[tag]}')
axes[0].axvline(20, color=INK2, lw=0.8, ls=':')
axes[0].set_xlim(0, 20.5)
axes[0].set_xlabel('iterations N'); axes[0].set_ylabel('% of gold docs in prediction set')
axes[0].set_title('Oracle ceiling'); axes[0].legend(frameon=False, fontsize=7, loc='lower right')
w = 0.38
for i, tag in enumerate(ORDER):
    for j, k in enumerate(['desc', 'centroid']):
        wk = walker(tag, k)
        if wk:
            v = wq(wk, 'nDCG@10').mean()
            axes[1].bar(i + (j - 0.5) * w, v, w - 0.04, color=COLOR[tag] if k == 'centroid' else 'white', edgecolor=COLOR[tag],
                        hatch='////' if k == 'desc' else None, lw=1.2)
            axes[1].text(i + (j - 0.5) * w, v + 0.4, f'{v:.1f}', ha='center', fontsize=7, color=INK)
axes[1].set_xticks(range(len(ORDER)), ORDER)
axes[1].set_ylabel('nDCG@10 (76 queries)'); axes[1].set_title('Embedding walker (hatched = desc vectors, solid = centroid)')
axes[1].grid(axis='x', visible=False)
fig.tight_layout(); fig.savefig(f'{LT}/figs/round3_trees.png', dpi=200)
