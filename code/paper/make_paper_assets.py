"""Figures (vector PDF, IEEE column widths) and LaTeX table bodies for paper/main.tex, generated from the project's result files.
Usage (from the project root): source env.sh && conda activate lattice && python paper/make_paper_assets.py
Writes paper/figs/*.pdf and paper/tables/*.tex. No number in these tables is typed by hand."""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

LT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
P = f'{LT}/paper'
os.makedirs(f'{P}/figs', exist_ok=True); os.makedirs(f'{P}/tables', exist_ok=True)
J = lambda p: json.load(open(f'{LT}/{p}'))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'lines.linewidth': 1.2, 'pdf.fonttype': 42,
                     'axes.grid': True, 'grid.color': '#e3e3e3', 'grid.linewidth': .5, 'axes.axisbelow': True,
                     'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02})
COL1, COL2 = 3.45, 7.1
os.makedirs(f'{P}/figs/preview', exist_ok=True)
def save(fig, name):
    fig.savefig(f'{P}/figs/{name}.pdf'); fig.savefig(f'{P}/figs/preview/{name}.png', dpi=220); plt.close(fig)
INK, INK2 = '#1a1a1a', '#555555'
TC = {'B': '#eb6834', 'G-cen': '#6250d6', 'H': '#008300', 'F': '#e87ba4', 'A': '#2a78d6', 'C': '#1baf7a', 'R': '#e34948', 'placebo': '#9aa3b8'}
LABC = {'established': '#c2185b', 'bounded': INK, 'suggestive': '#8a8a8a'}

summ = J('results/part3/summary.json')['runs']
def run(sub, tag, n):
    r = [x for x in summ if x['subset'] == sub and x.get('tag') == tag and x['num_eval_samples'] == n and x.get('exit_code') == 0 and 'nDCG@10' in x]
    assert len(r) == 1, (sub, tag, n)
    return r[0]
ev = J('results/robustness/evidence.json')
FAM = {f: {r['contrast']: r for r in rs} for f, rs in ev['families'].items() if isinstance(rs, list)}
kind = lambda lab: 'bounded' if lab.startswith('no difference') else lab
def short(s):  # label shorthand for tables: E, B (loss bound), S
    k = kind(s['label'])
    return r'\textbf{E}' if k == 'established' else (f"B$_{{{s['loss_bound']:.1f}}}$" if k == 'bounded' else 'S')
fmt = lambda x: f"{x:+.2f}".replace('-', '$-$')
ci = lambda s: f"[{fmt(s['ci95'][0])}, {fmt(s['ci95'][1])}]"

# ======================= Table: ThT master (family L, each tree - B) =======================
WHAT = [('A', 'A', 'released descriptions'), ('A2', 'A2', 'released descr., run seed 1'), ('D', 'D', 'released descr., calibrated beam'),
        ('E', 'E', 'k-means bottom groups'), ('G-cen', 'Gcen', 'k-means placement (centroids)'), ('G-cen2', 'Gcen2', 'G-cen, run seed 1'),
        ('H', 'H', "all k-means, A's shape and sizes"), ('F', 'F', 'k-means top, regular depth 5'), ('C5', 'C5', 'all k-means, regular depth 5'),
        ('G-desc', 'Gdesc', 'k-means placement (descr. emb.)'), ('C', 'C', 'all k-means, regular depth 4'), ('R', 'R', 'random placement')]
B = run('theoremqa_theorems', 'B', 76)
rows = [rf"B & reference (A's structure, 4B descr.) & {B['nDCG@10']:.2f} & {B['Recall@100']:.2f} & -- & -- & -- & -- & {B['prompt_tokens']/1e6:.1f} & {B['wall_sec']/60:.0f} \\ \midrule"]
for name, tag, what in WHAT:
    r = run('theoremqa_theorems', tag, 76); e = FAM['L'][f'{name} − B']['by_metric']
    rows.append(f"{name} & {what} & {r['nDCG@10']:.2f} & {r['Recall@100']:.2f} & {fmt(e['nDCG@10']['diff'])} {ci(e['nDCG@10'])} & {short(e['nDCG@10'])} & "
                f"{fmt(e['Recall@100']['diff'])} {ci(e['Recall@100'])} & {short(e['Recall@100'])} & {r['prompt_tokens']/1e6:.1f} & {r['wall_sec']/60:.0f} \\\\")
open(f'{P}/tables/tht_master.tex', 'w').write('\n'.join(rows) + '\n')

# ======================= Table: round-3 effects and targeted contrasts (family L) =======================
CON = [('upper levels, main effect', r'$(F{+}C5{-}B{-}E)/2$'), ('leaf groups, main effect', r'$(E{+}C5{-}B{-}F)/2$'),
       ('interaction', r'$C5{-}F{-}E{+}B$'), ('C5 − C', r'C5$-$C'), ('C − A', r'C$-$A'), ('D − A', r'D$-$A'), ('A2 − A', r'A2$-$A'),
       ('G-cen2 − G-cen', r'G-cen2$-$G-cen'), ('G-cen − F', r'G-cen$-$F'), ('G-desc − G-cen', r'G-desc$-$G-cen'),
       ('H − G-cen', r'H$-$G-cen'), ('R − G-cen', r'R$-$G-cen'), ('H − C5', r'H$-$C5')]
rows = []
for key, tex in CON:
    e = FAM['L'][key]
    DESC = {'upper levels, main effect': 'k-means vs.\\ A upper levels (main effect)', 'leaf groups, main effect': 'k-means vs.\\ A leaf groups (main effect)',
            'interaction': 'upper $\\times$ leaf-group interaction', 'C5 − C': 'depth 5 vs.\\ 4, regular k-means shape',
            'C − A': 'k-means tree vs.\\ released tree', 'D − A': 'calibrated vs.\\ raw-score beam', 'A2 − A': 'run seed 1 vs.\\ 0 (noise)',
            'G-cen2 − G-cen': 'run seed 1 vs.\\ 0 (noise)', 'G-cen − F': "A's shape vs.\\ regular, k-means top",
            'G-desc − G-cen': 'description embeddings vs.\\ centroids', 'H − G-cen': 'k-means vs.\\ A bottom groups, k-means top',
            'R − G-cen': 'random vs.\\ k-means placement', 'H − C5': "all k-means: A's shape vs.\\ regular"}
    rows.append(f"{tex} & {DESC[key]} & {fmt(e['by_metric']['nDCG@10']['diff'])} {ci(e['by_metric']['nDCG@10'])} & "
                f"{e['by_metric']['nDCG@10']['p_holm']:.3f} & {short(e['by_metric']['nDCG@10'])} & {fmt(e['by_metric']['Recall@100']['diff'])} & "
                f"{short(e['by_metric']['Recall@100'])} \\\\")
open(f'{P}/tables/contrasts.tex', 'w').write('\n'.join(rows).replace("'s", r"'s") + '\n')

# ======================= Table: biology round 6 =======================
rows = []
for t, tag, what, key, sign in [('HY', 'HY', 'released hybrid tree', 'B-bio − HY', -1), ('B-bio', 'HYB', "HY's structure, 4B upper descr. (ref.)", None, 0),
                                 ('G-cen-bio', 'HYG', 'k-means placement (centroids)', 'G-cen-bio − B-bio', 1),
                                 ('F-bio', 'HYF', 'regular shape, k-means placement', 'F-bio − B-bio', 1),
                                 ('R-bio', 'HYR', 'random placement', 'R-bio − B-bio', 1)]:
    r = run('biology', tag, 103)
    if key is None:
        rows.append(f"{t} & {what} & {r['nDCG@10']:.2f} & {r['Recall@100']:.2f} & -- & -- & -- & -- \\\\ \\midrule"); continue
    e = FAM['R6'][key]['by_metric']
    def sg(s):
        if sign > 0: return s
        return {**s, 'diff': -s['diff'], 'ci95': [-s['ci95'][1], -s['ci95'][0]]}
    n_, rc = sg(e['nDCG@10']), sg(e['Recall@100'])
    rows.append(f"{t} & {what} & {r['nDCG@10']:.2f} & {r['Recall@100']:.2f} & {fmt(n_['diff'])} {ci(n_)} & {short(e['nDCG@10'])} & {fmt(rc['diff'])} {ci(rc)} & {short(e['Recall@100'])} \\\\")
open(f'{P}/tables/bio.tex', 'w').write('\n'.join(rows) + '\n')

# ======================= Table: placement similarity =======================
ps = J('results/round6/placement_similarity.json')
pw = ps['pairwise']; gc = ps['gold_concentration']; sh = ps['shape']
def ari(a, b):
    v = pw.get(f'{a} vs {b}') or pw.get(f'{b} vs {a}')
    return v
def dr(s_):
    a, b = min(int(k) for k in s_['documents_per_depth']), max(int(k) for k in s_['documents_per_depth'])
    return str(a) if a == b else f'{a}--{b}'
rows = []
for tv, nm in [('bottom-up', 'bottom-up (released)'), ('hy-gcen', 'G-cen-bio'), ('hy-f', 'F-bio'), ('hy-r', 'R-bio')]:
    v = ari('hybrid', tv); s_ = sh[tv]
    rows.append(f"{nm} & {v['ari_depth1']:.3f} & {v['ari_depth2']:.3f} & {s_['root_branching']} & {s_['internal_nodes_per_depth'].get('2', s_['internal_nodes_per_depth'].get(2, 0))} & "
                f"{dr(s_)} & {gc[tv]['d2_subtrees']['mean']:.2f} \\\\")
s_ = sh['hybrid']
rows.insert(0, f"hybrid (released, = B-bio) & -- & -- & {s_['root_branching']} & {s_['internal_nodes_per_depth'].get('2', s_['internal_nodes_per_depth'].get(2, 0))} & "
               f"{dr(s_)} & {gc['hybrid']['d2_subtrees']['mean']:.2f} \\\\ \\midrule")
open(f'{P}/tables/ari.tex', 'w').write('\n'.join(rows) + '\n')

# ======================= Table: label counts per family =======================
FN = {'L': 'ThT, LLM walker (rounds 2--5)', 'X': 'LLM walker vs.\\ no-tree baselines', 'E': 'Embedding walkers', 'W': 'ThT first-level wrong turns',
      'P': 'Released trees (bio., rob.)', 'Q': "Ours vs.\\ paper's Table 2", 'R6': 'Biology replication, LLM',
      'E6': 'Biology replication, embedding', 'W6': 'Biology first-level wrong turns'}
rows, tot = [], [0, 0, 0, 0]
for f in ['L', 'X', 'E', 'W', 'P', 'Q', 'R6', 'E6', 'W6']:
    c = [0, 0, 0]
    for r in ev['families'][f]:
        for s_ in r['by_metric'].values():
            c[['established', 'bounded', 'suggestive'].index(kind(s_['label']))] += 1
    rows.append(f"{f} & {FN[f]} & {len(ev['families'][f])} & {c[0]} & {c[1]} & {c[2]} \\\\")
    tot = [tot[0] + len(ev['families'][f])] + [a + b for a, b in zip(tot[1:], c)]
rows.append(f"\\midrule & Total & {tot[0]} & {tot[1]} & {tot[2]} & {tot[3]} \\\\")
open(f'{P}/tables/labels.tex', 'w').write('\n'.join(rows) + '\n')
json.dump({'label_totals': tot}, open(f'{P}/tables/label_totals.json', 'w'))

# ======================= Table: description cost =======================
cost = list(csv.DictReader(open(f'{LT}/report_pack/tables/5_description_cost.csv')))
rows = []
for c in cost:
    rows.append(f"{c['tree']} & {c['nodes described'].replace('biology, ', 'bio, ')} & {c['nodes']} & {int(c['LLM calls']):,} & {int(c['prompt tokens'])/1e6:.2f} & "
                f"{int(c['generated tokens'])/1e6:.2f} & {float(c['GPU-hours (1 × A4000)']):.2f} \\\\")
open(f'{P}/tables/cost.tex', 'w').write('\n'.join(rows).replace(',', '{,}') + '\n')

# ======================= Table: datasets =======================
rows = []
for sub, nm, trees in [('biology', 'Biology', 'bottom-up, hybrid'), ('robotics', 'Robotics', 'bottom-up, hybrid'),
                       ('theoremqa_theorems', 'TheoremQA-Thm.', 'top-down (2 versions)')]:
    d = J(f'results/part1/diag_{sub}.json')['trees']
    t0 = d[list(d)[0]]
    g = t0['gold']
    rows.append(f"{nm} & {g['num_queries']} & {t0['shape']['corpus_size']:,} & {g['gold_total']} & {g['n_gold_per_query']['median']:g} & {trees} \\\\")
open(f'{P}/tables/datasets.tex', 'w').write('\n'.join(rows).replace(',', '{,}').replace('{,} ', ', ') + '\n')

# ======================= Figure: oracle ceiling =======================
fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.55), sharey=True)
ORA = [('ThT', [('A / B', 'results/part1/oracle_theoremqa_theorems_top-down.json', 'B'), ('C', 'results/round2/oracle_theoremqa_theorems_kmeans.json', 'C'),
                ('F', 'results/round3/oracle_theoremqa_theorems_kmupper-tdleaves.json', 'F'), ('G-cen', 'results/round4/oracle_theoremqa_theorems_g-cen.json', 'G-cen'),
                ('R', 'results/round5/oracle_theoremqa_theorems_r.json', 'R'), ('placebo', 'results/part1/oracle_theoremqa_theorems_placebo.json', 'placebo')]),
       ('Biology', [('HY / B-bio', 'results/part1/oracle_biology_hybrid.json', 'B'), ('G-cen-bio', 'results/round6/oracle_biology_hy-gcen.json', 'G-cen'),
                    ('F-bio', 'results/round6/oracle_biology_hy-f.json', 'F'), ('R-bio', 'results/round6/oracle_biology_hy-r.json', 'R'),
                    ('placebo', 'results/part1/oracle_biology_placebo.json', 'placebo')])]
for ax, (title, ser) in zip(axes, ORA):
    for nm, f, c in ser:
        o = J(f)['summary_by_iter']
        ax.plot(range(1, 21), [o[str(i)]['gold_found_micro'] * 100 for i in range(1, 21)], color=TC[c], lw=1.0 if c != 'placebo' else .9,
                ls='--' if c == 'placebo' else '-', label=nm)
    ax.set_title(title, loc='left', fontsize=8, fontweight='bold'); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(1, 20); ax.set_ylim(0, 102)
    ax.set_xlabel('iterations $N$')
axes[0].set_ylabel('gold found (%)')
hs = [Line2D([], [], color=TC[c], ls='--' if c == 'placebo' else '-', lw=1.1) for c in ['B', 'G-cen', 'F', 'C', 'R', 'placebo']]
fig.legend(hs, ['reference', 'G-cen(-bio)', 'F(-bio)', 'C', 'R(-bio)', 'placebo'], ncol=6, loc='upper center', bbox_to_anchor=(.5, -0.06),
           handlelength=1.4, columnspacing=.8, fontsize=6.5)
save(fig, 'oracle')

# ======================= Figure: forest (all trees vs reference) =======================
items = [('ThT (76 queries), reference B', None)]
for name, tag, what in WHAT:
    items.append((f'{name}: {what}', FAM['L'][f'{name} − B']['by_metric']['nDCG@10']))
items.append(('Biology (103 queries), reference B-bio', None))
hy = FAM['R6']['B-bio − HY']['by_metric']['nDCG@10']
items.append(('HY: released hybrid tree', {**hy, 'diff': -hy['diff'], 'ci95': [-hy['ci95'][1], -hy['ci95'][0]]}))
for nm, key, what in [('G-cen-bio', 'G-cen-bio − B-bio', 'k-means placement (centroids)'), ('F-bio', 'F-bio − B-bio', 'regular shape, k-means placement'),
                      ('R-bio', 'R-bio − B-bio', 'random placement')]:
    items.append((f'{nm}: {what}', FAM['R6'][key]['by_metric']['nDCG@10']))
fig, ax = plt.subplots(figsize=(COL2, 3.3))
n = len(items)
for i, (lab, s_) in enumerate(items):
    y = n - 1 - i
    if s_ is None:
        ax.text(-0.56, y, lab, transform=ax.get_yaxis_transform(), fontweight='bold', va='center', ha='left', fontsize=7.5, clip_on=False); continue
    k = kind(s_['label']); c = LABC[k]
    ax.plot(s_['ci95'], [y, y], color=c, lw=1.4, ls='-' if k != 'suggestive' else (0, (3, 1.5)), solid_capstyle='round')
    ax.plot(s_['diff'], y, 'o' if k != 'suggestive' else 'D', ms=4.6 if k != 'suggestive' else 4, mfc=c if k == 'established' else 'white', mec=c, mew=1.1)
    ax.text(-0.54, y, lab, transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=7, clip_on=False)
    ax.text(max(s_['ci95'][1], 0) + .8, y, f"{s_['diff']:+.2f}".replace('-', '−'), va='center', fontsize=6.5, color=INK2)
ax.axvline(0, color=INK2, lw=.7)
ax.set_xlim(-38, 15); ax.set_ylim(-.7, n - .3); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('change in nDCG@10 vs. reference (paired bootstrap 95% CI)')
ax.grid(axis='y', visible=False)
fig.subplots_adjust(left=.36)
hs = [Line2D([], [], marker='o', color=LABC['established'], mfc=LABC['established'], ls='-', lw=1.2, ms=4.5),
      Line2D([], [], marker='o', color=LABC['bounded'], mfc='white', ls='-', lw=1.2, ms=4.5),
      Line2D([], [], marker='D', color=LABC['suggestive'], mfc='white', ls=(0, (3, 1.5)), lw=1.2, ms=4)]
ax.legend(hs, ['established (survives Holm)', 'no difference, bounded', 'suggestive'], loc='upper center', bbox_to_anchor=(.5, -.13), ncol=3, fontsize=7)
for xpos, txt, ha in [(-.6, '← worse than reference', 'right'), (.6, 'better →', 'left')]:
    ax.text(xpos, n - .55, txt, fontsize=6.5, color=INK2, va='center', ha=ha)
save(fig, 'forest')

# ======================= Figure: wrong turns =======================
wt = J('report_pack/tables/7_wrong_turn.json')['runs']; wt6 = J('results/round6/wrong_turn.json')['runs']
cats = ['1', '2', '3', '4', 'none']
cols = ['#0d366b', '#2a78d6', '#7fb2ea', '#c6dcf5', '#e8e8e8']
groups = [('ThT', [('B', wt['B']), ('A', wt['A']), ('E', wt['E']), ('G-cen', wt['Gcen']), ('H', wt['H']), ('F', wt['F']), ('C5', wt['C5']),
                   ('G-desc', wt['Gdesc']), ('C', wt['C']), ('R', wt['R'])]),
          ('Biology', [('B-bio', wt6['HYB']), ('HY', wt6['HY']), ('G-cen-bio', wt6['HYG']), ('F-bio', wt6['HYF']), ('R-bio', wt6['HYR'])])]
fig, axes = plt.subplots(2, 1, figsize=(COL1, 3.0), sharex=True, gridspec_kw={'height_ratios': [10, 5], 'hspace': .28})
for ax, (title, rs) in zip(axes, groups):
    for i, (nm, w) in enumerate(rs):
        c = w['counts']; tot = sum(c.values()); left = 0; y = len(rs) - 1 - i
        for k, col in zip(cats, cols):
            v = c.get(k, 0) / tot * 100
            ax.barh(y, v, left=left, color=col, edgecolor='white', lw=.6, height=.78)
            if c.get(k, 0) and v > 5:
                ax.text(left + v / 2, y, str(c[k]), ha='center', va='center', fontsize=6, color='white' if k in ('1', '2') else INK)
            left += v
    ax.set_yticks(range(len(rs)), [nm for nm, _ in rs][::-1], fontsize=7); ax.set_xlim(0, 100); ax.grid(False)
    ax.set_title(f'{title} ({sum(rs[0][1]["counts"].values())} queries)', loc='left', fontsize=8, fontweight='bold')
axes[1].set_xlabel('share of queries (%); numbers are query counts')
fig.legend([Patch(color=c) for c in cols], ['depth 1', 'depth 2', 'depth 3', 'depth 4', 'no wrong turn'], ncol=5, loc='upper center',
           bbox_to_anchor=(.5, .01), fontsize=6.5, handlelength=1, columnspacing=.8)
save(fig, 'wrongturns')

# ======================= Figure: iteration curves =======================
ic = J('results/robustness/iteration_curves.json')['mean_by_iteration']
fig, ax = plt.subplots(figsize=(COL1, 2.0))
LBL = {'B': 'B', 'Gcen': 'G-cen', 'H': 'H', 'F': 'F', 'A': 'A', 'C': 'C', 'R': 'R'}
ends = []
for k in ['B', 'A', 'Gcen', 'H', 'F', 'C', 'R']:
    nm = LBL[k]; v = ic[k]['nDCG@10']
    ax.plot(range(1, 21), v, color=TC[nm], lw=1.6 if nm == 'B' else 1.0, zorder=3 if nm == 'B' else 2)
    ends.append([v[-1], nm])
ends.sort()
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < 2.7: ends[i][0] = ends[i - 1][0] + 2.7
for y, nm in ends:
    ax.text(20.4, y, nm, color=TC[nm], fontsize=6.5, va='center', fontweight='bold')
ax.set_xlim(1, 20); ax.set_ylim(0, 52); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel('iteration'); ax.set_ylabel('mean nDCG@10 (ThT)')
save(fig, 'iterations')

# ======================= Figure: replication =======================
REP = [('random vs. k-means\nplacement', 'R − G-cen', 'R-bio − G-cen-bio'), ('random vs. reference\nplacement', 'R − B', 'R-bio − B-bio'),
       ('k-means vs. reference\nplacement', 'G-cen − B', 'G-cen-bio − B-bio'), ('regular shape vs.\nreference', 'F − B', 'F-bio − B-bio'),
       ('reference vs. regular\nshape (k-means)', 'G-cen − F', 'G-cen-bio − F-bio')]
fig, ax = plt.subplots(figsize=(COL1, 2.25))
for i, (nm, lk, bk) in enumerate(REP):
    y = len(REP) - 1 - i
    for s_, dy, c, mk in [(FAM['L'][lk]['by_metric']['nDCG@10'], .14, TC['A'], 'o'), (FAM['R6'][bk]['by_metric']['nDCG@10'], -.14, TC['B'], 's')]:
        k = kind(s_['label'])
        ax.plot(s_['ci95'], [y + dy] * 2, color=c, lw=1.3)
        ax.plot(s_['diff'], y + dy, mk, color=c, mfc=c if k == 'established' else 'white', mew=1.1, ms=4.3)
ax.axvline(0, color=INK2, lw=.7); ax.set_yticks(range(len(REP)), [r[0] for r in REP][::-1], fontsize=6.8)
ax.set_xlabel('change in nDCG@10 (95% CI)'); ax.set_xlim(-38, 15); ax.grid(axis='y', visible=False)
ax.legend([Line2D([], [], marker='o', color=TC['A'], ls='-', ms=4), Line2D([], [], marker='s', color=TC['B'], ls='-', ms=4)],
          ['ThT (76 q.)', 'biology (103 q.)'], loc='upper right', fontsize=6.5)
save(fig, 'replication')

# ======================= Figure: B-description check =======================
cav = ev['b_caveat']
fig, ax = plt.subplots(figsize=(COL1, 1.75))
a = cav['llm']['A']; it = np.arange(1, 21)
ax.fill_between(it, [s_['ci95'][0] for s_ in a], [s_['ci95'][1] for s_ in a], color=TC['A'], alpha=.15, lw=0)
ax.plot(it, [s_['diff'] for s_ in a], color=TC['A'], lw=1.5, label='A − B (LLM walker)')
ax.plot(it, [s_['diff'] for s_ in cav['llm']['A2']], color=TC['A'], lw=.8, ls=(0, (3, 1.5)), label='A2 − B (LLM, seed 1)')
ax.plot(it, [s_['diff'] for s_ in cav['llm']['D']], color=INK2, lw=.8, label='D − B (LLM, calibrated beam)')
ax.plot(it, [-s_['diff'] for s_ in cav['embedding_desc_B_minus_A']], color='#8a8a8a', lw=1.3, ls=(0, (5, 2)), label='A − B (embedding walker)')
ax.axhline(0, color=INK, lw=.6); ax.set_xlim(1, 20); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_ylim(-10.5, 7)
ax.set_xlabel('iteration'); ax.set_ylabel('Δ nDCG@10')
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.3), fontsize=6.2, ncol=2, handlelength=1.8, columnspacing=1)
save(fig, 'bcheck')

# ======================= Figure: LLM walker vs baselines =======================
def wmean(f):
    w = J(f); return float(np.mean([q['per_iter'][-1]['nDCG@10'] for q in w['per_query']]))
BASE = []
for sub, nm, tag, n, tr in [('biology', 'Biology', 'HY', 103, 'hybrid'), ('robotics', 'Robotics', 'HY', 101, 'hybrid'), ('theoremqa_theorems', 'ThT', 'A', 76, 'top-down')]:
    bl = J(f'results/part2/baselines_{sub}.json')
    emb = max(wmean(f'results/part2/walker_{sub}_{tr}_desc.json'), wmean(f'results/part2/walker_{sub}_{tr}_centroid.json'))
    BASE.append((nm, [run(sub, tag, n)['nDCG@10'], emb, bl['flat_dense']['all']['nDCG@10'], bl['bm25']['all']['nDCG@10']]))
fig, ax = plt.subplots(figsize=(COL1, 1.8))
names = ['LLM walker (Qwen3.5-4B)', 'embedding walker (best)', 'flat dense', 'BM25']
cs = ['#c2185b', TC['A'], '#9aa3b8', '#5d6884']
w = .2
for j, (nm, cval) in enumerate(zip(names, cs)):
    xs = np.arange(len(BASE)) + (j - 1.5) * w
    vals = [b[1][j] for b in BASE]
    ax.bar(xs, vals, w * .92, color=cval, label=nm)
    for x_, v_ in zip(xs, vals):
        ax.text(x_, v_ + .8, f'{v_:.1f}', ha='center', fontsize=5.6, color=INK2)
ax.set_xticks(range(len(BASE)), [b[0] for b in BASE]); ax.set_ylabel('nDCG@10, all queries'); ax.set_ylim(0, 68); ax.grid(axis='x', visible=False)
ax.legend(loc='upper right', fontsize=6, ncol=2, handlelength=1, columnspacing=.8)
save(fig, 'baselines')
json.dump({'base': BASE}, open(f'{P}/tables/base.json', 'w'))
for f in os.listdir(f'{P}/tables'):
    if f.endswith('.tex'):
        t = open(f'{P}/tables/{f}').read()
        for a, b in [('−', '$-$'), ('×', r'$\times$'), ('→', r'$\rightarrow$'), ('≤', r'$\leq$'), ('’', "'"), ('–', '--')]:
            t = t.replace(a, b)
        assert all(ord(ch) < 128 for ch in t), (f, [ch for ch in t if ord(ch) >= 128][:5])
        open(f'{P}/tables/{f}', 'w').write(t)
print('figures:', sorted(os.listdir(f'{P}/figs'))); print('tables:', sorted(os.listdir(f'{P}/tables')))
