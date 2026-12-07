"""Evidence grading for every finding of the study (CPU only, no new runs). Writes results/robustness/ and two figures.

Every comparison is a per-query difference d (first − second) at iteration 20 unless stated. For each comparison and metric:
  95% / 90% CI  : bootstrap over queries (numpy default_rng(0), 10,000 resamples; the same resamples as common.paired_diff);
  p             : two-sided paired sign-flip permutation test of mean(d) = 0 (10,000 flips, default_rng(0), p = (1 + #extreme) / 10,001);
                  wrong turns: exact McNemar (binomial on discordant queries); comparisons with a published number: one-sample bootstrap;
  p Holm        : Holm step-down over the comparison's family (below), separately per metric;
  loss bound L  : -(lower limit of the 90% CI), i.e. a loss larger than L is ruled out by a one-sided test at 5% (non-inferiority).
Labels (fixed rules, applied per metric):
  established            : p Holm < 0.05 in the family;
  suggestive             : not established, but the 95% CI or the 90% CI excludes 0; or the analysis is post hoc / exploratory
                           (per-iteration analyses, the B-description check, pooled estimates);
  no difference, bounded : otherwise (90% CI includes 0); reported with L.
Families (fixed before grading; every inferential finding in STUDY_REPORT.md and report_pack/claims.md belongs to exactly one):
  L  ThT, LLM walker, iteration 20: the 25 contrasts of rounds 2-5 (12 trees − B, 2 seed checks, C − A, D − A, the round-3 2×2
     effects and C5 − C, and the 5 targeted contrasts of rounds 4-5);
  E  embedding walkers, iteration 20: 21 contrasts (real − placebo, desc − centroid on ThT, released pairs, rounds 2 and 5);
  P  released trees on biology/robotics, LLM walker, all queries: bottom-up − hybrid and hybrid seed 1 − seed 0 (4);
  Q  our all-query LLM means vs the paper's Table 2 Qwen3.5-4B values (biology 53.3, robotics 31.8): 6 one-sample tests;
  W  ThT wrong turns at depth 1, each k-means/random/description-placed tree vs B: 7 exact McNemar tests;
  X  LLM walker on the released tree vs flat dense and BM25, all queries, 3 subsets (6);
  R6 round 6, biology, LLM walker: 6 contrasts (once the runs exist);
  E6, W6 round 6, biology: embedding walkers vs B-bio (6) and first-level wrong turns vs B-bio (3), declared with round 6.
Outputs: results/robustness/{evidence.json, tht_contrasts.json, tht_contrasts.md, families.md, by_iteration_vs_B.json,
by_iteration_vs_B.md, b_caveat.md, iteration_curves.json}, figs/iteration_curves_tht.png, figs/b_caveat_by_iteration.png."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import LT, save_json
from make_report import INK, INK2, GRID

OUT = f'{LT}/results/robustness'
os.makedirs(OUT, exist_ok=True)
SUMM = json.load(open(f'{LT}/results/part3/summary.json'))['runs']
M = ['nDCG@10', 'Recall@100']
LAB = {'Gcen': 'G-cen', 'Gcen2': 'G-cen2', 'Gdesc': 'G-desc', 'HYB': 'B-bio', 'HYG': 'G-cen-bio', 'HYR': 'R-bio', 'HYF': 'F-bio'}
lab = lambda t: LAB.get(t, t)
run_dir = lambda r: f"results/part3/{r['subset']}_{r['tree']}_n{r['num_eval_samples']}_{r['model'].replace('/', '_')}_{r['tag']}"


def runs_for(subset, n):
    return {r['tag']: r for r in SUMM if r['subset'] == subset and r.get('tag') and r['num_eval_samples'] == n
            and r.get('exit_code') == 0 and 'nDCG@10' in r}


def per_iter(r, m):
    df = pd.read_pickle(r['metrics_file'])
    return np.stack([df[i][m].to_numpy(float) for i in df.columns.get_level_values(0).unique()])  # (iterations, queries)


def boot(d):
    return d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))].mean(1)


def signflip_p(d):
    null = np.abs((np.random.default_rng(0).choice([-1.0, 1.0], (10_000, len(d))) * d).mean(1))
    return (1 + int((null >= abs(d.mean()) - 1e-12).sum())) / 10_001


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (len(p) - rank) * p[i]); adj[i] = min(1.0, run_max)
    return adj


def stats(d, p=None):
    bs = boot(d)
    lo95, hi95 = np.percentile(bs, [2.5, 97.5]); lo90, hi90 = np.percentile(bs, [5, 95])
    sd = d.std(ddof=1)
    return {'n': len(d), 'diff': float(d.mean()), 'ci95': [float(lo95), float(hi95)], 'ci90': [float(lo90), float(hi90)],
            'loss_bound': float(max(0.0, -lo90)), 'sd_diff': float(sd), 'mde80': float(2.80 * sd / np.sqrt(len(d))),
            'p': float(signflip_p(d) if p is None else p), 'wins_losses_ties': [int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())]}


def label(s, posthoc=False):
    if not posthoc and s.get('p_holm') is not None and s['p_holm'] < 0.05:
        return 'established'
    if posthoc or s['ci95'][0] > 0 or s['ci95'][1] < 0 or s['ci90'][0] > 0 or s['ci90'][1] < 0:
        return 'suggestive'
    return 'no difference, bounded'


def grade_family(rows, posthoc=False):
    """rows: list of dicts with key 'by_metric': {metric: stats}. Adds p_holm and label in place (Holm per metric)."""
    for m in M:
        idx = [i for i, r in enumerate(rows) if m in r['by_metric']]
        if not idx:
            continue
        for i, ph in zip(idx, holm([rows[i]['by_metric'][m]['p'] for i in idx])):
            rows[i]['by_metric'][m]['p_holm'] = float(ph)
            rows[i]['by_metric'][m]['label'] = label(rows[i]['by_metric'][m], posthoc)
    return rows


EV = {'families': {}, 'definition': __doc__}

# ======================= L: ThT, LLM walker, iteration 20 =======================
S = 'theoremqa_theorems'
TH = runs_for(S, 76)
XT = {t: {m: per_iter(TH[t], m) for m in M} for t in TH}
last = lambda t, m: XT[t][m][-1]
pair = lambda a, b: (lambda m: last(a, m) - last(b, m))
L = [('A − B', 'released vs Qwen3.5-4B descriptions, A\'s structure', pair('A', 'B'), ['A', 'B']),
     ('A2 − B', 'released descriptions, run seed 1', pair('A2', 'B'), ['A2', 'B']),
     ('D − B', 'released descriptions, calibrated beam', pair('D', 'B'), ['D', 'B']),
     ('E − B', 'k-means bottom groups', pair('E', 'B'), ['E', 'B']),
     ('F − B', 'k-means top, regular depth-5 shape', pair('F', 'B'), ['F', 'B']),
     ('C5 − B', 'k-means everywhere, regular depth 5', pair('C5', 'B'), ['C5', 'B']),
     ('C − B', 'k-means everywhere, regular depth 4', pair('C', 'B'), ['C', 'B']),
     ('G-cen − B', 'k-means placement on centroids, A\'s shape', pair('Gcen', 'B'), ['Gcen', 'B']),
     ('G-cen2 − B', 'G-cen, run seed 1', pair('Gcen2', 'B'), ['Gcen2', 'B']),
     ('G-desc − B', 'k-means placement on description embeddings, A\'s shape', pair('Gdesc', 'B'), ['Gdesc', 'B']),
     ('H − B', 'k-means everywhere, A\'s shape and sizes', pair('H', 'B'), ['H', 'B']),
     ('R − B', 'random placement, A\'s shape', pair('R', 'B'), ['R', 'B']),
     ('A2 − A', 'run seed 1 vs 0 on A (noise)', pair('A2', 'A'), ['A2', 'A']),
     ('G-cen2 − G-cen', 'run seed 1 vs 0 on G-cen (noise)', pair('Gcen2', 'Gcen'), ['Gcen2', 'Gcen']),
     ('C − A', 'k-means tree vs released tree (round 2)', pair('C', 'A'), ['C', 'A']),
     ('D − A', 'calibrated vs raw beam (round 2)', pair('D', 'A'), ['D', 'A']),
     ('upper levels, main effect', 'k-means − A upper levels: (F + C5 − B − E) / 2',
      lambda m: (last('F', m) + last('C5', m) - last('B', m) - last('E', m)) / 2, ['B', 'E', 'F', 'C5']),
     ('leaf groups, main effect', 'k-means − A leaf groups: (E + C5 − B − F) / 2',
      lambda m: (last('E', m) + last('C5', m) - last('B', m) - last('F', m)) / 2, ['B', 'E', 'F', 'C5']),
     ('interaction', 'upper × leaf groups: C5 − F − E + B', lambda m: last('C5', m) - last('F', m) - last('E', m) + last('B', m), ['B', 'E', 'F', 'C5']),
     ('C5 − C', 'depth 5 vs 4 within the regular k-means shape', pair('C5', 'C'), ['C5', 'C']),
     ('G-cen − F', 'shape: A\'s vs regular depth 5, k-means top', pair('Gcen', 'F'), ['Gcen', 'F']),
     ('G-desc − G-cen', 'clustering vectors: description embeddings vs centroids', pair('Gdesc', 'Gcen'), ['Gdesc', 'Gcen']),
     ('H − G-cen', 'k-means bottom groups under a k-means top, A\'s shape', pair('H', 'Gcen'), ['H', 'Gcen']),
     ('R − G-cen', 'random vs k-means placement', pair('R', 'Gcen'), ['R', 'Gcen']),
     ('H − C5', 'all k-means: A\'s shape and sizes vs regular depth 5', pair('H', 'C5'), ['H', 'C5'])]
rows = [{'family': 'L', 'contrast': c, 'what': w, 'runs': [run_dir(TH[t]) for t in ts], 'by_metric': {m: stats(f(m)) for m in M}}
        for c, w, f, ts in L if all(t in TH for t in ts)]
EV['families']['L'] = grade_family(rows)

# ======================= E: embedding walkers, iteration 20 =======================
WF = {('biology', t, k): f'{LT}/results/part2/walker_biology_{t}_{k}.json' for t in ['bottom-up', 'hybrid', 'placebo'] for k in ['desc', 'centroid']}
WF |= {('robotics', t, k): f'{LT}/results/part2/walker_robotics_{t}_{k}.json' for t in ['bottom-up', 'hybrid', 'placebo'] for k in ['desc', 'centroid']}
WF |= {(S, t, k): f'{LT}/results/part2/walker_{S}_{t}_{k}.json' for t in ['top-down', 'top-down-after-dynamic-updates', 'placebo'] for k in ['desc', 'centroid']}
WF |= {(S, t, k): f'{LT}/results/round2/walker_{S}_{t}_{k}.json' for t in ['top-down-redesc', 'kmeans'] for k in ['desc', 'centroid']}
WF |= {(S, t, k): f'{LT}/results/round5/walker_{S}_{t}_{k}.json' for t in ['h', 'r'] for k in ['desc', 'centroid']}


def wvals(key, m, it=-1):
    w = json.load(open(WF[key]))
    return dict((q['qi'], q['per_iter'][it][m]) for q in w['per_query'])


def wdiff(k1, k2, m, it=-1):
    a, b = wvals(k1, m, it), wvals(k2, m, it)
    assert sorted(a) == sorted(b)
    return np.array([a[q] - b[q] for q in sorted(a)], float)


E = [(f'{s} {t} − placebo (centroid)', 'coherent vs shuffled leaves', (s, t, 'centroid'), (s, 'placebo', 'centroid'))
     for s, ts in [('biology', ['bottom-up', 'hybrid']), ('robotics', ['bottom-up', 'hybrid']), (S, ['top-down', 'top-down-after-dynamic-updates'])] for t in ts]
E += [(f'{S} {t}: desc − centroid', 'node vector: description embedding vs centroid', (S, t, 'desc'), (S, t, 'centroid'))
      for t in ['top-down', 'top-down-after-dynamic-updates']]
E += [(f'{s} {b} − {a} ({k})', 'released tree pair', (s, b, k), (s, a, k))
      for s, b, a in [('biology', 'hybrid', 'bottom-up'), ('robotics', 'hybrid', 'bottom-up'), (S, 'top-down-after-dynamic-updates', 'top-down')] for k in ['desc', 'centroid']]
E += [(f'{S} B − A (desc)', 'Qwen3.5-4B vs released descriptions', (S, 'top-down-redesc', 'desc'), (S, 'top-down', 'desc')),
      (f'{S} C − A (desc)', 'k-means tree vs released tree', (S, 'kmeans', 'desc'), (S, 'top-down', 'desc')),
      (f'{S} C − A (centroid)', 'k-means tree vs released tree', (S, 'kmeans', 'centroid'), (S, 'top-down', 'centroid'))]
E += [(f'{S} {n} − B ({k})', w, (S, t, k), (S, 'top-down-redesc', k))
      for n, t, w in [('H', 'h', "k-means everywhere, A's shape"), ('R', 'r', "random placement, A's shape")] for k in ['desc', 'centroid']]
rows = [{'family': 'E', 'contrast': c, 'what': w, 'runs': [os.path.relpath(WF[k1], LT), os.path.relpath(WF[k2], LT)],
         'by_metric': {m: stats(wdiff(k1, k2, m)) for m in M}} for c, w, k1, k2 in E]
EV['families']['E'] = grade_family(rows)

# ======================= P: released trees, biology / robotics, LLM walker =======================
BIO, ROB = runs_for('biology', 103), runs_for('robotics', 101)
rows = []
for sub, R_ in [('biology', BIO), ('robotics', ROB)]:
    for b, a, w in [('BU', 'HY', 'released bottom-up − hybrid'), ('HY2', 'HY', 'hybrid, run seed 1 − seed 0 (noise)')]:
        rows.append({'family': 'P', 'contrast': f'{sub} {b} − {a}', 'what': w, 'runs': [run_dir(R_[b]), run_dir(R_[a])],
                     'by_metric': {m: stats(per_iter(R_[b], m)[-1] - per_iter(R_[a], m)[-1]) for m in M}})
EV['families']['P'] = grade_family(rows)

# ======================= Q: our all-query means vs the paper's Table 2 (Qwen3.5-4B) =======================
PAPER = {'biology': 53.3, 'robotics': 31.8}
rows = []
for sub, R_ in [('biology', BIO), ('robotics', ROB)]:
    for t in ['HY', 'BU', 'HY2']:
        x = per_iter(R_[t], 'nDCG@10')[-1]
        d = x - PAPER[sub]
        bs = boot(d)
        p = min(1.0, 2 * min((1 + (bs <= 0).sum()) / 10_001, (1 + (bs >= 0).sum()) / 10_001))
        rows.append({'family': 'Q', 'contrast': f'{sub} {t} − paper ({PAPER[sub]})', 'what': 'our mean minus the paper\'s Table 2 value (treated as a constant)',
                     'runs': [run_dir(R_[t])], 'by_metric': {'nDCG@10': stats(d, p=p)}})
EV['families']['Q'] = grade_family(rows)

# ======================= X: LLM walker on the released tree vs the no-LLM baselines, all queries =======================
rows = []
for sub, R_, t in [('biology', BIO, 'HY'), ('robotics', ROB, 'HY'), (S, TH, 'A')]:
    bl = json.load(open(f'{LT}/results/part2/baselines_{sub}.json'))
    for b, bname in [('flat_dense', 'flat dense (Qwen3-Embedding-0.6B)'), ('bm25', 'BM25 (Pyserini BoW)')]:
        bm = {'nDCG@10': np.array(bl[b]['all']['per_query_ndcg10'], float), 'Recall@100': np.array(bl[b]['all']['per_query_recall100'], float)}
        llm = {m: per_iter(R_[t], m)[-1] for m in M}
        assert all(len(bm[m]) == len(llm[m]) for m in M), (sub, b)
        rows.append({'family': 'X', 'contrast': f'{sub} LLM walker ({t}) − {bname}', 'what': 'LLM walker on the released tree vs a no-tree baseline, all queries',
                     'runs': [run_dir(R_[t]), f'results/part2/baselines_{sub}.json'], 'by_metric': {m: stats(llm[m] - bm[m]) for m in M}})
EV['families']['X'] = grade_family(rows)

# ======================= W: wrong turns at depth 1 vs B (exact McNemar) =======================
WT = json.load(open(f'{LT}/report_pack/tables/7_wrong_turn.json'))['runs']
ind = lambda t: np.array([q['wrong_turn_depth'] == 1 for q in WT[t]['per_query']])
rows = []
for t in ['C', 'C5', 'F', 'Gcen', 'Gdesc', 'H', 'R']:
    if t not in WT:
        continue
    x, b = ind(t), ind('B')
    n01, n10 = int((x & ~b).sum()), int((~x & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    ci90 = np.percentile(boot(x.astype(float) - b.astype(float)), [5, 95]) * len(x)   # excess queries (tree − B), bootstrap 90% CI
    s = {'n': len(x), 'diff': int(x.sum()) - int(b.sum()), 'count_tree': int(x.sum()), 'count_B': int(b.sum()),
         'discordant': [n01, n10], 'p': float(p), 'excess_ci90_queries': [float(ci90[0]), float(ci90[1])],
         'excess_bound_queries': float(max(0.0, ci90[1]))}
    rows.append({'family': 'W', 'contrast': f'{lab(t)} − B: queries with a wrong turn at depth 1', 'what': 'exact McNemar test',
                 'runs': [run_dir(TH[t]), run_dir(TH['B'])], 'by_metric': {'wrong turns at depth 1': s}})
for r, ph in zip(rows, holm([r['by_metric']['wrong turns at depth 1']['p'] for r in rows])):
    s = r['by_metric']['wrong turns at depth 1']
    s['p_holm'] = float(ph)
    s['label'] = ('established' if ph < 0.05 else 'suggestive' if (s['p'] < 0.05 or s['excess_ci90_queries'][0] > 0)
                  else f"no difference, bounded (excess > {s['excess_bound_queries']:.1f} of 76 queries ruled out)")
EV['families']['W'] = rows

# ======================= R6: round 6, biology (if run) =======================
R6 = [('G-cen-bio − B-bio', 'placement: k-means on centroids vs HY\'s, HY\'s shape', 'HYG', 'HYB'),
      ('R-bio − G-cen-bio', 'random vs k-means placement, HY\'s shape', 'HYR', 'HYG'),
      ('R-bio − B-bio', 'random vs HY\'s placement, HY\'s shape', 'HYR', 'HYB'),
      ('G-cen-bio − F-bio', 'shape: HY\'s vs regular, both k-means on centroids', 'HYG', 'HYF'),
      ('F-bio − B-bio', 'regular shape with k-means placement vs reference', 'HYF', 'HYB'),
      ('B-bio − HY', 'upper descriptions: Qwen3.5-4B vs released', 'HYB', 'HY')]
rows = [{'family': 'R6', 'contrast': c, 'what': w, 'runs': [run_dir(BIO[b]), run_dir(BIO[a])],
         'by_metric': {m: stats(per_iter(BIO[b], m)[-1] - per_iter(BIO[a], m)[-1]) for m in M}}
        for c, w, b, a in R6 if b in BIO and a in BIO]
EV['families']['R6'] = grade_family(rows) if rows else []
EV['families']['R6_complete'] = len(rows) == len(R6)

# ---- round 6 extras (declared with round 6, graded by the same rules): embedding walkers (E6) and first-level wrong turns (W6) ----
R6D = f'{LT}/results/round6'
for tr in ['hy-b', 'hy-gcen', 'hy-r', 'hy-f']:
    for k in ['desc', 'centroid']:
        WF[('biology', tr, k)] = f'{R6D}/walker_biology_{tr}_{k}.json'
rows = []
for n, tr in [('G-cen-bio', 'hy-gcen'), ('R-bio', 'hy-r'), ('F-bio', 'hy-f')]:
    for k in ['desc', 'centroid']:
        k1, k2 = ('biology', tr, k), ('biology', 'hy-b', k)
        if os.path.exists(WF[k1]) and os.path.exists(WF[k2]):
            rows.append({'family': 'E6', 'contrast': f'biology {n} − B-bio ({k})', 'what': 'embedding walker, round-6 tree vs reference',
                         'runs': [os.path.relpath(WF[k1], LT), os.path.relpath(WF[k2], LT)], 'by_metric': {m: stats(wdiff(k1, k2, m)) for m in M}})
EV['families']['E6'] = grade_family(rows) if rows else []
rows = []
if os.path.exists(f'{R6D}/wrong_turn.json'):
    WT6 = json.load(open(f'{R6D}/wrong_turn.json'))['runs']
    ind6 = lambda t: np.array([q['wrong_turn_depth'] == 1 for q in WT6[t]['per_query']])
    for t in ['HYG', 'HYR', 'HYF']:
        if t not in WT6 or 'HYB' not in WT6:
            continue
        x, b = ind6(t), ind6('HYB')
        n01, n10 = int((x & ~b).sum()), int((~x & b).sum())
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        ci90 = np.percentile(boot(x.astype(float) - b.astype(float)), [5, 95]) * len(x)
        rows.append({'family': 'W6', 'contrast': f'{lab(t)} − B-bio: queries with a wrong turn at depth 1', 'what': 'exact McNemar test',
                     'runs': [run_dir(BIO[t]), run_dir(BIO['HYB'])],
                     'by_metric': {'wrong turns at depth 1': {'n': len(x), 'diff': int(x.sum()) - int(b.sum()), 'count_tree': int(x.sum()),
                                                              'count_B': int(b.sum()), 'discordant': [n01, n10], 'p': float(p),
                                                              'excess_ci90_queries': [float(ci90[0]), float(ci90[1])],
                                                              'excess_bound_queries': float(max(0.0, ci90[1]))}}})
    for r, ph in zip(rows, holm([r['by_metric']['wrong turns at depth 1']['p'] for r in rows])):
        s = r['by_metric']['wrong turns at depth 1']
        s['p_holm'] = float(ph)
        s['label'] = ('established' if ph < 0.05 else 'suggestive' if (s['p'] < 0.05 or s['excess_ci90_queries'][0] > 0)
                      else f"no difference, bounded (excess > {s['excess_bound_queries']:.1f} of {s['n']} queries ruled out)")
EV['families']['W6'] = rows

# ======================= post hoc: per-iteration analyses (always 'suggestive') =======================
BY, md2 = {}, ['### theoremqa_theorems: each tree − B after 5, 10 and 20 iterations (nDCG@10; post hoc, so every row is "suggestive")\n',
               '| tree | − B at iteration 5 | − B at iteration 10 | − B at iteration 20 | gap change 10 → 20 (positive = closes) |', '|---|---|---|---|---|']
z = lambda x: round(x, 2) + 0.0  # no '-0.00'
fmt = lambda s: f"{z(s['diff']):+.2f} [{z(s['ci95'][0]):+.2f}, {z(s['ci95'][1]):+.2f}]" + ('*' if s['ci95'][0] > 0 or s['ci95'][1] < 0 else '')
for t in ['A', 'A2', 'D', 'E', 'Gcen', 'H', 'F', 'C5', 'C', 'Gdesc', 'R']:
    if t not in TH:
        continue
    xb, xt = XT['B']['nDCG@10'], XT[t]['nDCG@10']
    BY[t] = {f'iter{i}': stats(xt[i - 1] - xb[i - 1]) for i in (5, 10, 20)}
    BY[t]['change_10_to_20'] = stats((xt[19] - xb[19]) - (xt[9] - xb[9]))
    for v in BY[t].values():
        v['label'] = 'suggestive'
    md2.append(f"| {lab(t)} | {fmt(BY[t]['iter5'])} | {fmt(BY[t]['iter10'])} | {fmt(BY[t]['iter20'])} | {fmt(BY[t]['change_10_to_20'])} |")
md2.append('\nPaired over the 76 queries (bootstrap seed 0, 10,000 resamples); `*` = 95% CI excludes 0. Gap change = per-query '
           '(tree − B at 20) − (tree − B at 10). Chosen after looking at the curves, so labelled suggestive regardless of the CIs.')
open(f'{OUT}/by_iteration_vs_B.md', 'w').write('\n'.join(md2) + '\n')
save_json({'subset': S, 'label': 'suggestive (post hoc)', 'contrasts_vs_B': BY}, f'{OUT}/by_iteration_vs_B.json', cmd='robustness.py')

# ---- the B-description check: does the 4B walker favour descriptions written by its own model? ----
CAV = {'llm': {}, 'embedding_desc_B_minus_A': {}}
for t in ['A', 'A2', 'D']:
    CAV['llm'][t] = [stats(XT[t]['nDCG@10'][i] - XT['B']['nDCG@10'][i]) for i in range(20)]
CAV['embedding_desc_B_minus_A'] = [stats(wdiff((S, 'top-down-redesc', 'desc'), (S, 'top-down', 'desc'), 'nDCG@10', it=i)) for i in range(20)]
md3 = ['### B-description check (post hoc, suggestive): released-description trees minus B at each iteration, LLM walker vs embedding walker\n',
       '| iteration | A − B (LLM) | A2 − B (LLM, seed 1) | D − B (LLM, calibrated beam) | A − B (embedding walker, desc vectors) |', '|---|---|---|---|---|']
for i in [3, 5, 8, 10, 12, 15, 20]:
    e = CAV['embedding_desc_B_minus_A'][i - 1]
    e_ab = {**e, 'diff': -e['diff'], 'ci95': [-e['ci95'][1], -e['ci95'][0]]}
    md3.append(f"| {i} | {fmt(CAV['llm']['A'][i - 1])} | {fmt(CAV['llm']['A2'][i - 1])} | {fmt(CAV['llm']['D'][i - 1])} | {fmt(e_ab)} |")
n_neg = {t: sum(s['ci95'][1] < 0 for s in CAV['llm'][t]) for t in ['A', 'A2', 'D']}
md3.append(f"\nIterations (of 20) at which the 95% CI is entirely below 0: A {n_neg['A']}, A2 {n_neg['A2']}, D {n_neg['D']}; embedding walker "
           f"{sum(s['ci95'][0] > 0 for s in CAV['embedding_desc_B_minus_A'])}. The embedding walker reads the same descriptions with a different "
           'model (Qwen3-Embedding-0.6B), so it is a check for whether B\'s descriptions are better for any reader or only for the 4B walker.')
open(f'{OUT}/b_caveat.md', 'w').write('\n'.join(md3) + '\n')
EV['b_caveat'] = CAV

fig, ax = plt.subplots(figsize=(8.2, 3.8))
it = np.arange(1, 21)
for t, c, lw in [('A', '#2a78d6', 2.2), ('A2', '#8ab8ec', 1.6), ('D', '#52514e', 1.6)]:
    s = CAV['llm'][t]
    ax.plot(it, [x['diff'] for x in s], color=c, lw=lw, marker='o', ms=3.5, mec='white', mew=0.6, label=f'{t} − B (LLM walker)')
    if t == 'A':
        ax.fill_between(it, [x['ci95'][0] for x in s], [x['ci95'][1] for x in s], color=c, alpha=0.15, lw=0)
e = CAV['embedding_desc_B_minus_A']
ax.plot(it, [-x['diff'] for x in e], color='#eda100', lw=2, ls='--', label='A − B (embedding walker, desc vectors)')
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0.5, 20.5); ax.grid(axis='x', visible=False)
ax.set_xlabel('iteration'); ax.set_ylabel('nDCG@10 difference vs B (76 queries)')
ax.set_title('Released descriptions vs Qwen3.5-4B descriptions (B), by iteration; band = 95% CI for A − B', color=INK, fontsize=9.5)
ax.legend(frameon=False, fontsize=7.5, loc='lower right')
fig.tight_layout(); fig.savefig(f'{LT}/figs/b_caveat_by_iteration.png', dpi=200); plt.close(fig)

# ---- iteration curves (as before) ----
CURVE = [t for t in ['B', 'Gcen', 'H', 'F', 'C', 'R'] if t in TH]
COL = {'B': '#eb6834', 'Gcen': '#6250d6', 'H': '#008300', 'F': '#e87ba4', 'C': '#1baf7a', 'R': '#e34948'}
WHAT = {'B': "A's structure", 'Gcen': "A's shape, k-means top", 'H': "A's shape, all k-means", 'F': 'regular d5, k-means top',
        'C': 'regular d4, all k-means', 'R': "A's shape, random top"}
curves = {t: {m: XT[t][m].mean(1).tolist() for m in M} for t in TH}
save_json({'subset': S, 'iterations': list(range(1, 21)), 'mean_by_iteration': curves}, f'{OUT}/iteration_curves.json', cmd='robustness.py')
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
for ax, m in zip(axes, M):
    for t in CURVE:
        ax.plot(it, curves[t][m], color=COL[t], lw=2, marker='o', ms=3.5, mec='white', mew=0.6, label=f'{lab(t)}: {WHAT[t]}')
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0.5, 20.5)
    ax.set_xlabel('iteration (B = 2 expansions each)'); ax.set_ylabel(f'mean {m} (76 queries)')
    ax.grid(axis='x', visible=False)
axes[1].legend(frameon=False, fontsize=7.5, loc='lower right')
fig.suptitle('theoremqa_theorems: LLM walker quality after each iteration (Qwen3.5-4B, T=0, seed 0)', color=INK)
fig.tight_layout(); fig.savefig(f'{LT}/figs/iteration_curves_tht.png', dpi=200); plt.close(fig)

# ======================= tables =======================
f2 = lambda x: f'{round(x, 2) + 0.0:+.2f}'
hdr = ('| contrast | what changes | nDCG@10 diff [95% CI] | 90% CI | loss ruled out beyond | MDE (80%) | p | p Holm | label (nDCG@10) | '
       'Recall@100 diff [95% CI] | p Holm (R@100) | label (Recall@100) | better / worse / tied |')
md = [f"### theoremqa_theorems, LLM walker, iteration 20: family L ({len(EV['families']['L'])} contrasts, 76 queries)\n", hdr, '|' + '---|' * 13]
for r in EV['families']['L']:
    n, rc = r['by_metric']['nDCG@10'], r['by_metric']['Recall@100']
    md.append(f"| {r['contrast']} | {r['what']} | {f2(n['diff'])} [{f2(n['ci95'][0])}, {f2(n['ci95'][1])}] | [{f2(n['ci90'][0])}, {f2(n['ci90'][1])}] | "
              f"{n['loss_bound']:.1f} | {n['mde80']:.1f} | {n['p']:.4f} | {n['p_holm']:.4f} | **{n['label']}** | "
              f"{f2(rc['diff'])} [{f2(rc['ci95'][0])}, {f2(rc['ci95'][1])}] | {rc['p_holm']:.4f} | **{rc['label']}** | {' / '.join(map(str, n['wins_losses_ties']))} |")
md.append('\nLabels: established = Holm p < 0.05 over the family; suggestive = not established but the 95% or 90% CI excludes 0; '
          'no difference, bounded = the 90% CI includes 0, and a loss larger than "loss ruled out beyond" is rejected by a one-sided '
          'test at 5%. p: paired sign-flip permutation test (10,000 flips, seed 0). MDE = 2.80 × SD / √76.')
open(f'{OUT}/tht_contrasts.md', 'w').write('\n'.join(md) + '\n')
save_json({'subset': S, 'n_queries': 76, 'family_size': len(EV['families']['L']), 'contrasts': EV['families']['L']}, f'{OUT}/tht_contrasts.json', cmd='robustness.py')

md4 = []
NAMES = {'E6': 'round 6, biology, embedding walkers vs B-bio', 'W6': 'round 6, biology wrong turns at depth 1 vs B-bio (exact McNemar)', 'X': 'LLM walker on the released tree vs no-tree baselines, all queries', 'E': 'embedding walkers, iteration 20', 'P': 'released trees on biology and robotics, LLM walker, all queries',
         'Q': "our all-query means vs the paper's Table 2 (Qwen3.5-4B; the paper's value treated as a constant)",
         'W': 'ThT wrong turns at depth 1 vs B (exact McNemar)', 'R6': 'round 6, biology, LLM walker, all 103 queries'}
for fam in ['X', 'E', 'P', 'Q', 'R6', 'E6', 'W', 'W6']:
    rows = EV['families'][fam]
    if not rows:
        md4 += [f'\n### Family {fam}: {NAMES[fam]} — not run yet\n']
        continue
    md4 += [f'\n### Family {fam}: {NAMES[fam]} ({len(rows)} comparisons)\n']
    if fam in ('W', 'W6'):
        md4 += ['| comparison | queries with a depth-1 wrong turn (tree / B) | discordant (tree only / B only) | p | p Holm | label |', '|---|---|---|---|---|---|']
        for r in rows:
            s = r['by_metric']['wrong turns at depth 1']
            md4.append(f"| {r['contrast']} | {s['count_tree']} / {s['count_B']} | {s['discordant'][0]} / {s['discordant'][1]} | {s['p']:.5f} | {s['p_holm']:.5f} | **{s['label']}** |")
        continue
    md4 += ['| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |', '|---|---|---|---|---|---|---|---|']
    for r in rows:
        for m, s in r['by_metric'].items():
            md4.append(f"| {r['contrast']} | {r['what']} | {m} | {f2(s['diff'])} [{f2(s['ci95'][0])}, {f2(s['ci95'][1])}] | {s['loss_bound']:.1f} | "
                       f"{s['p']:.4f} | {s['p_holm']:.4f} | **{s['label']}** |")
open(f'{OUT}/families.md', 'w').write('\n'.join(md4).strip() + '\n')
save_json(EV, f'{OUT}/evidence.json', cmd='robustness.py')
print('\n'.join(md))
print('\n'.join(md4))
print('\n'.join(md3))
