"""Build report_pack/: tables (Markdown + CSV), figures (plain matplotlib, 200 dpi) and claims.md for the write-up.
Numbers only, no prose. Every number is recomputed here from the per-query metric files of the runs listed in
results/part3/summary.json (paired bootstrap: common.paired_diff, seed 0, 10,000 resamples) and cross-checked against the
round reports where those reported it. Round-5 runs (H, R, Gcen2) are included automatically once they exist.
Usage: cd scripts && python build_report_pack.py
"""
import csv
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
P = f'{LT}/report_pack'
os.makedirs(f'{P}/tables', exist_ok=True); os.makedirs(f'{P}/figs', exist_ok=True)
REL = lambda f: os.path.relpath(f, LT)

# ---------------- runs ----------------
summ = json.load(open(f'{LT}/results/part3/summary.json'))['runs']
RUN = {(r['subset'], r['tag']): r for r in summ if r.get('tag') and r.get('exit_code') == 0 and 'nDCG@10' in r}
run_dir = lambda r: f"results/part3/{r['subset']}_{r['tree']}_n{r['num_eval_samples']}_{r['model'].replace('/', '_')}_{r['tag']}"
seed_of = lambda r: int(r['extra_args'].split('--run_seed')[1].split()[0]) if '--run_seed' in (r.get('extra_args') or '') else None


def pq(subset, tag, metric):
    r = RUN[(subset, tag)]
    df = pd.read_pickle(r['metrics_file'])
    return df[df.columns.get_level_values(0).unique()[-1]][metric].to_numpy(dtype=float)


# ThT trees: tag -> (tree version, round dir of its oracle/walker files, what changed vs B, factor flags vs B)
# flags: descriptions = description writer differs from B (released vs Qwen3.5-4B); bottom groups = leaf-parent groups differ from A's;
# top placement = which leaf-parent sits where above differs from A's; shape = topology above the documents differs from A's.
FACT = ['descriptions', 'bottom groups', 'top placement', 'shape', 'other']
THT = {
    'A':      ('top-down', 'part1', 'released descriptions', ['released', '', '', '', '']),
    'A2':     ('top-down', 'part1', 'released descriptions, run seed 1', ['released', '', '', '', 'seed 1']),
    'D':      ('top-down', 'part1', 'released descriptions, calibrated beam', ['released', '', '', '', 'calibrated beam']),
    'B':      ('top-down-redesc', 'round2', 'reference: A structure, Qwen3.5-4B descriptions', ['', '', '', '', '']),
    'E':      ('td-kmleaves', 'round3', 'bottom groups by k-means (inside A\'s grandparents)', ['', 'k-means', '', '', '']),
    'F':      ('kmupper-tdleaves', 'round3', 'top by k-means + regular depth-5 shape', ['', '', 'k-means', 'regular d5', '']),
    'C5':     ('kmeans-d5', 'round3', 'bottom + top by k-means, regular depth-5 shape', ['', 'k-means', 'k-means', 'regular d5', '']),
    'C':      ('kmeans', 'round2', 'bottom + top by k-means, regular depth-4 shape', ['', 'k-means', 'k-means', 'regular d4', '']),
    'Gcen':   ('g-cen', 'round4', 'top placement by k-means on centroids, A\'s shape', ['', '', 'k-means (centroids)', '', '']),
    'Gcen2':  ('g-cen', 'round4', 'G-cen, run seed 1', ['', '', 'k-means (centroids)', '', 'seed 1']),
    'Gdesc':  ('g-desc', 'round4', 'top placement by k-means on description embeddings, A\'s shape', ['', '', 'k-means (desc. emb.)', '', '']),
    'H':      ('h', 'round5', 'bottom + top by k-means, A\'s shape and sizes', ['', 'k-means', 'k-means', '', '']),
    'R':      ('r', 'round5', 'top placement random, A\'s shape', ['', '', 'random', '', '']),
}
ORDER = [t for t in ['A', 'A2', 'D', 'B', 'E', 'F', 'C5', 'C', 'Gcen', 'Gcen2', 'Gdesc', 'H', 'R'] if (S, t) in RUN]
LABEL = {'Gcen': 'G-cen', 'Gcen2': 'G-cen2', 'Gdesc': 'G-desc'}
lab = lambda t: LABEL.get(t, t)
fmt = lambda d: f"{d['diff_b_minus_a']:+.2f} [{d['ci95_bootstrap'][0]:+.2f}, {d['ci95_bootstrap'][1]:+.2f}]"
star = lambda d: '*' if d['ci95_bootstrap'][0] > 0 or d['ci95_bootstrap'][1] < 0 else ''


def write_table(name, header, rows, note=''):
    with open(f'{P}/tables/{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    open(f'{P}/tables/{name}.md', 'w').write('\n'.join(md) + ('\n\n' + note if note else '') + '\n')


# ---------------- evidence grades (scripts/robustness.py, rerun here so the labels always match the current runs) ----------------
subprocess.run([sys.executable, 'robustness.py'], check=True, stdout=subprocess.DEVNULL, cwd=os.path.dirname(os.path.abspath(__file__)))
EV = json.load(open(f'{LT}/results/robustness/evidence.json'))
GR = {(fam, r['contrast']): r for fam, rs in EV['families'].items() if isinstance(rs, list) for r in rs}
FSIZE = {fam: len(rs) for fam, rs in EV['families'].items() if isinstance(rs, list)}


def tag(s):
    return s['label'] if s['label'] != 'no difference, bounded' else f"no difference, bounded (loss > {s['loss_bound']:.1f} ruled out)"


def grade(fam, contrast, m='nDCG@10'):
    r = GR.get((fam, contrast))
    return tag(r['by_metric'][m]) if r and m in r['by_metric'] else '—'


MEAS, POSTHOC = [], []   # measurement lines (no label) and post-hoc lines (always 'suggestive') for claims.md


def claim(*_):  # comparison claims are written from the graded evidence (claims.md section below)
    pass


# ---------------- (1) master ThT table ----------------
B = {m: pq(S, 'B', m) for m in ['nDCG@10', 'Recall@100']}
rows, DIFF = [], {}
for t in ORDER:
    r = RUN[(S, t)]
    d = {m: paired_diff(B[m], pq(S, t, m)) for m in B} if t != 'B' else None
    DIFF[t] = d
    rows.append([lab(t), THT[t][0], THT[t][2], seed_of(r), r['num_eval_samples'], f"{r['nDCG@10']:.2f}", f"{r['Recall@100']:.2f}",
                 (fmt(d['nDCG@10']) + star(d['nDCG@10'])) if d else '—', (fmt(d['Recall@100']) + star(d['Recall@100'])) if d else '—',
                 grade('L', f'{lab(t)} − B') if d else '—', grade('L', f'{lab(t)} − B', 'Recall@100') if d else '—',
                 r['llm_calls'], r['parse_failures'], f"{r['parse_failure_rate'] * 100:.2f}", r['prompt_tokens'], r['generation_tokens'],
                 f"{r['wall_sec'] / 60:.0f}", run_dir(r)])
write_table('1_tht_master', ['run', 'tree version', 'what changed vs B', 'run seed', 'n queries', 'nDCG@10', 'Recall@100',
                             'nDCG@10 − B [95% CI]', 'Recall@100 − B [95% CI]', 'label (nDCG@10)', 'label (Recall@100)', 'LLM calls',
                             'parse failures', 'parse failure %', 'prompt tokens', 'generated tokens', 'wall min', 'run dir'], rows,
            '`*` = 95% CI excludes 0. Paired bootstrap over queries (common.paired_diff, seed 0, 10,000 resamples); difference = run − B. '
            'Protocol: Qwen3.5-4B, T=0, structured outputs, iteration 20, all 76 queries (table 6). Labels: family L of '
            'results/robustness/evidence.json (Holm over 25 ThT contrasts; rules in report_pack/claims.md).')
for t in ORDER:
    if t != 'B':
        claim(f'ThT LLM walker nDCG@10, {lab(t)} − B ({THT[t][2]})', DIFF[t]['nDCG@10'], 76, [run_dir(RUN[(S, t)]), run_dir(RUN[(S, 'B')])],
              'report_pack/tables/1_tht_master.csv')

# cross-check against the round reports
r3 = json.load(open(f'{LT}/results/round3/summary.json'))['contrasts']
r4 = json.load(open(f'{LT}/results/round4/summary.json'))['contrasts']
assert abs(r3['E-B']['nDCG@10']['diff_b_minus_a'] - DIFF['E']['nDCG@10']['diff_b_minus_a']) < 1e-9
assert abs(r4['Gcen-B']['nDCG@10']['diff_b_minus_a'] - DIFF['Gcen']['nDCG@10']['diff_b_minus_a']) < 1e-9

for t, what in [('A2', 'run seed 1 vs 0 on the released tree (seed-to-seed noise)'), ('B', 'descriptions rewritten by Qwen3.5-4B vs released'),
                ('D', 'calibrated beam vs raw-score beam')]:
    claim(f'ThT {lab(t)} − A ({what}), nDCG@10', paired_diff(pq(S, 'A', 'nDCG@10'), pq(S, t, 'nDCG@10')), 76,
          [run_dir(RUN[(S, t)]), run_dir(RUN[(S, 'A')])], 'results/round2/summary.json; recomputed in build_report_pack.py')

# ---------------- (2) round-3 2x2 effects and C5 - C ----------------
X = {t: {m: pq(S, t, m) for m in B} for t in ORDER}
EFF = [('main effect: upper levels (k-means − A)', '(F + C5 − B − E) / 2', lambda m: (X['F'][m] + X['C5'][m] - X['B'][m] - X['E'][m]) / 2,
        'main effect: upper levels (k-means − A)'),
       ('main effect: leaf groups (k-means − A)', '(E + C5 − B − F) / 2', lambda m: (X['E'][m] + X['C5'][m] - X['B'][m] - X['F'][m]) / 2,
        'main effect: leaf groups (k-means − A)'),
       ('interaction: upper × leaf groups', 'C5 − F − E + B', lambda m: X['C5'][m] - X['F'][m] - X['E'][m] + X['B'][m],
        'interaction: upper × leaf groups'),
       ('depth 4 → 5, same k-means leaf groups', 'C5 − C', lambda m: X['C5'][m] - X['C'][m], 'C5-C')]
rows = []
for name, formula, f, key in EFF:
    d = {m: paired_diff(np.zeros(76), f(m)) for m in B}
    assert abs(d['nDCG@10']['diff_b_minus_a'] - r3[key]['nDCG@10']['diff_b_minus_a']) < 1e-9, key
    assert np.allclose(d['nDCG@10']['ci95_bootstrap'], r3[key]['nDCG@10']['ci95_bootstrap']), key
    ek = {'main effect: upper levels (k-means − A)': 'upper levels, main effect', 'main effect: leaf groups (k-means − A)': 'leaf groups, main effect',
          'interaction: upper × leaf groups': 'interaction', 'depth 4 → 5, same k-means leaf groups': 'C5 − C'}[name]
    rows.append([name, formula, fmt(d['nDCG@10']) + star(d['nDCG@10']), fmt(d['Recall@100']) + star(d['Recall@100']), grade('L', ek),
                 grade('L', ek, 'Recall@100'), 76, 'B, E, F, C5, C'])
    claim(f'ThT round-3 {name} ({formula}), nDCG@10', d['nDCG@10'], 76, [run_dir(RUN[(S, t)]) for t in ['B', 'E', 'F', 'C5', 'C'] if t in formula or t == 'B'],
          'report_pack/tables/2_round3_effects.csv')
write_table('2_round3_effects', ['effect', 'per-query contrast', 'nDCG@10 [95% CI]', 'Recall@100 [95% CI]', 'label (nDCG@10)', 'label (Recall@100)', 'n', 'runs'], rows,
            'Per-query contrast vector bootstrapped (paired_diff(zeros, contrast)); identical to results/round3/summary.json (asserted). '
            'Caveat (round 3): F and C5 also change the upper-level shape (22/252/738/2,162 nodes per level vs A\'s irregular shape).')

# ---------------- (3) round-4 (and round-5) contrasts ----------------
CON = [('G-cen − B', 'Gcen', 'B', 'placement by k-means on centroids, A\'s shape kept'),
       ('G-cen − F', 'Gcen', 'F', 'shape with a k-means top: A\'s irregular shape vs regular depth-5'),
       ('G-desc − G-cen', 'Gdesc', 'Gcen', 'clustering vectors: description embeddings vs centroids'),
       ('G-cen2 − G-cen', 'Gcen2', 'Gcen', 'run seed 1 vs 0 on the same tree (noise)'),
       ('H − B', 'H', 'B', 'every grouping by k-means, A\'s shape and sizes'),
       ('H − G-cen', 'H', 'Gcen', 'k-means bottom groups (vs A\'s) under a k-means top, A\'s shape'),
       ('R − B', 'R', 'B', 'random top placement, A\'s shape'),
       ('R − G-cen', 'R', 'Gcen', 'random vs k-means top placement, A\'s shape'),
       ('H − C5', 'H', 'C5', 'every grouping by k-means: A\'s shape and sizes vs regular depth-5 shape')]
rows = []
for name, b, a, what in CON:
    if (S, a) not in RUN or (S, b) not in RUN:
        continue
    d = {m: paired_diff(X[a][m], X[b][m]) for m in B}
    key = f"{b}-{a}"
    if key in r4:
        assert abs(d['nDCG@10']['diff_b_minus_a'] - r4[key]['nDCG@10']['diff_b_minus_a']) < 1e-9, key
    rows.append([name, what, fmt(d['nDCG@10']) + star(d['nDCG@10']), fmt(d['Recall@100']) + star(d['Recall@100']), grade('L', name),
                 grade('L', name, 'Recall@100'), 76, f"{run_dir(RUN[(S, b)])}; {run_dir(RUN[(S, a)])}"])
    claim(f'ThT {name} ({what}), nDCG@10', d['nDCG@10'], 76, [run_dir(RUN[(S, b)]), run_dir(RUN[(S, a)])], 'report_pack/tables/3_contrasts_round4_5.csv')
    if name in ('G-cen − F', 'G-desc − G-cen', 'H − C5', 'R − G-cen'):
        claim(f'ThT {name} ({what}), Recall@100', d['Recall@100'], 76, [run_dir(RUN[(S, b)]), run_dir(RUN[(S, a)])], 'report_pack/tables/3_contrasts_round4_5.csv')
write_table('3_contrasts_round4_5', ['contrast', 'what changes', 'nDCG@10 [95% CI]', 'Recall@100 [95% CI]', 'label (nDCG@10)', 'label (Recall@100)', 'n', 'runs (second; first)'], rows,
            'Second minus first, paired bootstrap (seed 0, 10,000 resamples). Rows with round-5 runs appear once those runs exist.')

# ---------------- (4) biology / robotics ----------------
rows = []
for sub, n in [('biology', 103), ('robotics', 101)]:
    hy = {m: pq(sub, 'HY', m) for m in B}
    for t in ['HY', 'BU', 'HY2']:
        r = RUN[(sub, t)]
        d = {m: paired_diff(hy[m], pq(sub, t, m)) for m in B} if t != 'HY' else None
        rows.append([sub, t, r['tree'], seed_of(r), n, f"{r['nDCG@10']:.2f}", f"{r['Recall@100']:.2f}",
                     (fmt(d['nDCG@10']) + star(d['nDCG@10'])) if d else '—', (fmt(d['Recall@100']) + star(d['Recall@100'])) if d else '—',
                     grade('P', f'{sub} {t} − HY') if d else '—', grade('P', f'{sub} {t} − HY', 'Recall@100') if d else '—',
                     r['llm_calls'], f"{r['parse_failure_rate'] * 100:.2f}", r['prompt_tokens'], r['generation_tokens'], f"{r['wall_sec'] / 60:.0f}", run_dir(r)])
        if d:
            claim(f"{sub} LLM walker nDCG@10, {'bottom-up' if t == 'BU' else 'hybrid seed 1'} − hybrid seed 0", d['nDCG@10'], n,
                  [run_dir(r), run_dir(RUN[(sub, 'HY')])], 'report_pack/tables/4_bio_rob.csv')
write_table('4_bio_rob', ['subset', 'run', 'tree', 'run seed', 'n queries', 'nDCG@10', 'Recall@100', 'nDCG@10 − HY [95% CI]',
                          'Recall@100 − HY [95% CI]', 'label (nDCG@10)', 'label (Recall@100)', 'LLM calls', 'parse failure %', 'prompt tokens',
                          'generated tokens', 'wall min', 'run dir'], rows,
            'Released trees, all queries, round-2 protocol. HY2 was added by the seed-1 rule fixed in NEXT.md before the runs '
            '(results/round4/seed1_rule_<subset>.json). Paper Table 2 (Qwen3.5-4B): biology 53.3, robotics 31.8.')

# ---------------- (5) description build cost ----------------
DESC = [('B', 'round2/describe_B.json', 'all internal'), ('C', 'round2/describe_C.json', 'all internal'),
        ('E', 'round3/describe_E.json', 'all internal'), ('F', 'round3/describe_F.json', 'all internal'),
        ('C5', 'round3/describe_C5.json', 'all internal'), ('Gcen', 'round4/describe_Gcen.json', 'upper only'),
        ('Gdesc', 'round4/describe_Gdesc.json', 'upper only'), ('H', 'round5/describe_H.json', 'all internal'),
        ('R', 'round5/describe_R.json', 'upper only'), ('B-bio', 'round6/describe_HYB.json', 'biology, upper only'),
        ('G-cen-bio', 'round6/describe_HYG.json', 'biology, upper only'), ('R-bio', 'round6/describe_HYR.json', 'biology, upper only'),
        ('F-bio', 'round6/describe_HYF.json', 'biology, upper only')]
rows = []
for t, f, scope in DESC:
    f = f'{LT}/results/{f}'
    if not os.path.exists(f):
        continue
    d = json.load(open(f))['stats']
    rows.append([lab(t), scope, d['nodes'], d['calls'], d['first_try_ok'], d['fallback_short_nodes'], d['failed_nodes'],
                 d['prompt_tokens'], d['completion_tokens'], f"{d['wall_sec'] / 3600:.2f}", REL(f)])
write_table('5_description_cost', ['tree', 'nodes described', 'nodes', 'LLM calls', 'first try valid', 'fallback (short prompt)', 'failed',
                                   'prompt tokens', 'generated tokens', 'GPU-hours (1 × A4000)', 'source'], rows,
            'Figure 13 prompt, Qwen3.5-4B, T=0, child text cut to 300 tokens, max_tokens 6144, 24 concurrent requests. B excludes the crashed '
            'first attempt (70.6 min, logs/round2_attempt1.log). "upper only" = leaf-parent descriptions reused from B (ThT) or from the released hybrid '
            'tree (biology); the two biology trees on one GPU were described concurrently, so their GPU-hours include sharing the GPU.')

# ---------------- (6) protocol and deviations ----------------
PROTO = [
    ('search LLM', 'Gemini-3-Flash (§3.1) / Gemini-2.5-Flash (App. B.1.2); Table 2 open models incl. Qwen3.5-4B', 'Qwen/Qwen3.5-4B @ 851bf6e8, bf16, non-thinking, vLLM 0.19.0 on one RTX A4000', 'RESULTS.md Provenance; versions/'),
    ('decoding', 'not stated', 'temperature 0 (repo sends none → vLLM default T=1 in Part 3 only)', 'versions/lattice_round2.patch'),
    ('output format', 'JSON with response schema', 'structured outputs via vLLM `structured_outputs` (repo key `guided_json` is silently ignored by vLLM 0.19)', 'versions/lattice_round2.patch'),
    ('search hyper-parameters', 'B=2, N=20, ℓ=10, α=0.5, τ=5', 'same (repo defaults); iteration 20 reported', 'repo/src/run.py'),
    ('beam ranking', 'calibrated latent scores along the path', 'raw local scores (code); calibrated beam only in run D', 'RESULTS.md mismatch 5'),
    ('calibration', 'least squares', 'weighted least squares with per-slate offsets, AdamW (PL term weight 0)', 'RESULTS.md mismatch 6'),
    ('seeds', 'not stated', 'run.py np.random.seed(42), then --run_seed s re-seeds numpy+torch; s=0 unless noted (A2, G-cen2, HY2: s=1)', 'versions/seeds.md'),
    ('queries', 'all', 'ThT all 76; biology all 103; robotics all 101 (Part 3: first 50)', 'results/part3/summary.json'),
    ('trees, biology/robotics', 'bottom-up vs top-down', 'released bottom-up vs hybrid (top-down not released)', 'RESULTS.md mismatch 1'),
    ('trees, ThT', 'top-down vs bottom-up', 'released top-down (A); bottom-up not released; all other trees built here', 'RESULTS.md mismatch 1'),
    ('description writer', 'Gemini-3.1-Flash-Lite / Qwen3-4B (§2.1) vs Gemini-2.5-Flash (§3.1, B.1.1)', 'Qwen3.5-4B, Figure 13 prompt verbatim, schema-enforced; 3 retries then 150-word fallback prompt', 'RESULTS.md Round 2'),
    ('description input', 'not stated', 'each child text cut to 300 tokens; max_tokens 6144; 24 concurrent requests', 'scripts/describe_tree.py'),
    ('embedding model (built trees, walkers)', 'not stated for trees', 'Qwen3-Embedding-0.6B, fp16, last-token pooling, L2-normalised, docs ≤ 1024 tokens', 'scripts/embed.py'),
    ('k-means', '—', 'sklearn KMeans(n_init=4, random_state=0); exact-size variants via linear assignment / LP (rounds 4–5)', 'scripts/build_*'),
    ('tree C depth', '—', 'depth 4 (A is depth 5); C5 adds a level', 'RESULTS.md Round 2'),
    ('G-cen / G-desc sizes', '—', 'subtree sizes matched in leaf-parents, not documents (doc depths 3/4/5 shift)', 'results/round4/build_round4_trees.json'),
    ('H sizes', '—', 'A\'s document count matched at every node (asserted); doc depths identical to A', 'results/round5/build_round5_trees.json'),
    ('R placement', '—', 'uniform random permutation of A\'s leaf-parents into A\'s slots, np.random.default_rng(0)', 'results/round5/build_round5_trees.json'),
    ('recall denominator', 'all gold', 'mapped gold only (code); 0 unmapped ids in every subset × tree, so no effect', 'RESULTS.md mismatch 9'),
    ('token counts', 'not reported', 'from vLLM /metrics deltas per run (run.py records none)', 'scripts/part3_run.sh'),
    ('vLLM server flags', '—', '--max-num-seqs 64 --max-num-batched-tokens 4096 --seed 0 (OOM at start-up otherwise); cap concurrency only', 'RESULTS.md Deviations'),
    ('statistics', '—', 'paired bootstrap over queries, 10,000 resamples, seed 0, 95% percentile CI', 'scripts/common.py paired_diff'),
    ('harness check', '—', 'sim_walker equivalence to run.py argued from code; 2-query joint run not done; seeds per query 42+qi', 'RESULTS.md mismatch 12'),
]
write_table('6_protocol_deviations', ['item', 'paper', 'this pilot', 'source'], [list(r) for r in PROTO])

# ---------------- figures ----------------
plt.rcParams.update({'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})

# fig 1: nDCG@10 − B with 95% CI, one row per tree, factor columns on the left
fo = [t for t in ORDER if t != 'B']
fig, (axm, ax) = plt.subplots(1, 2, figsize=(11, 0.42 * len(fo) + 1.4), gridspec_kw={'width_ratios': [1.25, 1]}, sharey=True)
y = np.arange(len(fo))[::-1]
for yi, t in zip(y, fo):
    d = DIFF[t]['nDCG@10']; lo, hi = d['ci95_bootstrap']
    ax.plot([lo, hi], [yi, yi], color=INK2, lw=1.6, solid_capstyle='round')
    ax.plot(d['diff_b_minus_a'], yi, 'o', color=INK, ms=6)
    ax.text(hi + 0.6, yi, f"{d['diff_b_minus_a']:+.1f}", va='center', fontsize=8, color=INK)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel('nDCG@10 − B (paired bootstrap 95% CI, 76 queries)')
ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
xs = np.arange(len(FACT) + 1)
for yi, t in zip(y, fo):
    axm.text(-0.1, yi, lab(t), ha='right', va='center', fontsize=9, color=INK, fontweight='bold')
    for j, v in enumerate(THT[t][3]):
        axm.text(j + 0.5, yi, v if v else '·', ha='center', va='center', fontsize=7.5, color=INK if v else GRID)
for j, f in enumerate(FACT):
    axm.text(j + 0.5, y.max() + 0.9, f, ha='center', va='bottom', fontsize=8, color=INK2)
axm.set_xlim(-0.9, len(FACT)); axm.axis('off')
ax.set_ylim(-0.7, y.max() + 1.4)
fig.suptitle('theoremqa_theorems: LLM walker nDCG@10 relative to B (A\'s structure, Qwen3.5-4B descriptions); "·" = same as B', fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f'{P}/figs/fig1_ndcg_vs_B.png', dpi=200); plt.close(fig)

# fig 2: wrong-turn distribution for every ThT tree (wrong_turn.py does the analysis; stacked 100% bars here)
wt_runs = [t for t in ['A', 'A2', 'D', 'B', 'E', 'F', 'C5', 'C', 'Gcen', 'Gcen2', 'Gdesc', 'H', 'R'] if (S, t) in RUN]
subprocess.run([sys.executable, 'wrong_turn.py', '--runs', *wt_runs, '--out', f'{P}/tables/7_wrong_turn',
                '--fig', f'{P}/figs/_wrong_turn_grouped.png'], check=True, stdout=subprocess.DEVNULL)
wt = json.load(open(f'{P}/tables/7_wrong_turn.json'))['runs']
cats = ['1', '2', '3', '4', 'none']
cols = ['#0d366b', '#2a78d6', '#7fb2ea', '#c6dcf5', '#e4e3df']   # sequential blue (earliest wrong turn darkest), none = neutral
fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(wt_runs) + 1.5))
yy = np.arange(len(wt_runs))[::-1]
for yi, t in zip(yy, wt_runs):
    c = wt[t]['counts']; n = sum(c.values()); left = 0
    for k, col in zip(cats, cols):
        v = c.get(k, 0) / n * 100
        ax.barh(yi, v, left=left, color=col, edgecolor='white', lw=1.5, height=0.72)
        if c.get(k, 0):
            ax.text(left + v / 2, yi, str(c[k]), ha='center', va='center', fontsize=7, color='white' if k in ('1', '2') else INK)
        left += v
ax.set_yticks(yy, [lab(t) for t in wt_runs])
ax.set_xlim(0, 100); ax.set_xlabel('% of 76 queries (labels = query counts)')
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
ax.legend(handles, [f'wrong turn at depth {k}' for k in cats[:4]] + ['none (all gold leaf-parents opened)'], frameon=False, fontsize=7.5,
          ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.12 - 0.02 * (12 - len(wt_runs))))
ax.set_title('Shallowest depth where the LLM walker opened no gold-path node (theoremqa_theorems, iteration 20)', fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f'{P}/figs/fig2_wrong_turn.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# fig 3: oracle ceiling vs iterations for A, C, F, G-cen
OR = [('A', f'{LT}/results/part1/oracle_{S}_top-down.json', '#2a78d6', '-'), ('C', f'{LT}/results/round2/oracle_{S}_kmeans.json', '#1baf7a', '-'),
      ('F', f'{LT}/results/round3/oracle_{S}_kmupper-tdleaves.json', '#e87ba4', '-'), ('G-cen', f'{LT}/results/round4/oracle_{S}_g-cen.json', '#6250d6', '--')]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ocsv = []
for name, f, col, ls in OR:
    o = json.load(open(f)); Ns = sorted(int(k) for k in o['summary_by_iter'] if int(k) <= 20)
    v = [o['summary_by_iter'][str(n)]['gold_found_micro'] * 100 for n in Ns]
    ax.plot(Ns, v, color=col, lw=2, ls=ls, marker='o', ms=3.5, label=name)
    ocsv += [[name, n, f'{x:.2f}', REL(f)] for n, x in zip(Ns, v)]
ax.axvline(20, color=INK2, lw=0.8, ls=':')
ax.set_xlabel('iterations N (B=2 expansions per iteration)'); ax.set_ylabel('% of gold documents in the prediction set')
ax.set_title('Oracle ceiling on theoremqa_theorems (perfect scorer, 76 queries)', fontsize=10, color=INK)
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc='lower right')
ax.set_xlim(0.5, 20.5); ax.set_ylim(0, 102); ax.set_xticks(range(1, 21))
fig.tight_layout(); fig.savefig(f'{P}/figs/fig3_oracle_ceiling.png', dpi=200); plt.close(fig)
write_table('8_oracle_ceiling', ['tree', 'N', 'gold found % (micro)', 'source'], ocsv)
for name, f, _, _ in OR:
    o = json.load(open(f))
    MEAS.append(f"- ThT oracle ceiling, {name}: % of gold docs found at N=5 / 10 / 20 | " +
                  ' / '.join(f"{o['summary_by_iter'][str(n)]['gold_found_micro'] * 100:.1f}" for n in (5, 10, 20)) + f" | n=76 | — | {REL(f)}")
# embedding walkers (no LLM), round-5 trees vs B
_wf = lambda tree, rd, k: f'{LT}/results/{rd}/walker_{S}_{tree}_{k}.json'
_wq = lambda f: np.array([q['per_iter'][-1]['nDCG@10'] for q in json.load(open(f))['per_query']], float)
for t, tree in [('H', 'h'), ('R', 'r')]:
    for k in ['desc', 'centroid']:
        f, fb = _wf(tree, 'round5', k), _wf('top-down-redesc', 'round2', k)
        if os.path.exists(f):
            claim(f'ThT embedding walker ({k} vectors, N=20) nDCG@10, {t} − B', paired_diff(_wq(fb), _wq(f)), 76, ['(no LLM run)'],
                  f'{REL(f)}; {REL(fb)}')
for t in wt_runs:
    c = wt[t]['counts']
    MEAS.append(f"- ThT wrong turn at depth 1 / 2 / 3 / 4 / none, {lab(t)} | " + ' / '.join(str(c.get(k, 0)) for k in cats) +
                  f" | n=76 | {run_dir(RUN[(S, t)])} | report_pack/tables/7_wrong_turn.json")

# ---------------- (9) graded ThT contrasts, family L; (9b) the other families; (13) the B-description check ----------------
import shutil
f2 = lambda x: f'{round(x, 2) + 0.0:+.2f}'
rows = []
for r in EV['families']['L']:
    n_, rc = r['by_metric']['nDCG@10'], r['by_metric']['Recall@100']
    rows.append([r['contrast'], r['what'], f2(n_['diff']), f"[{f2(n_['ci95'][0])}, {f2(n_['ci95'][1])}]", f"[{f2(n_['ci90'][0])}, {f2(n_['ci90'][1])}]",
                 f"{n_['loss_bound']:.1f}", f"{n_['sd_diff']:.1f}", f"{n_['mde80']:.1f}", f"{n_['p']:.4f}", f"{n_['p_holm']:.4f}", tag(n_),
                 f2(rc['diff']), f"[{f2(rc['ci95'][0])}, {f2(rc['ci95'][1])}]", f"{rc['p_holm']:.4f}", tag(rc), ' / '.join(map(str, n_['wins_losses_ties']))])
write_table('9_robustness', ['contrast', 'what changes', 'nDCG@10 diff', '95% CI', '90% CI', 'loss ruled out beyond (one-sided, 5%)',
                             'SD of per-query diff', 'MDE (80% power)', 'p sign-flip', f"p Holm ({FSIZE['L']} tests)", 'label (nDCG@10)',
                             'Recall@100 diff', 'Recall@100 95% CI', 'p Holm (Recall@100)', 'label (Recall@100)', 'queries better / worse / tied'], rows,
            'Family L of results/robustness/evidence.json (scripts/robustness.py): every ThT LLM-walker contrast reported in rounds 2–5. '
            '95% / 90% CI: bootstrap over the 76 queries (seed 0, 10,000 resamples). p: paired sign-flip permutation test (10,000 flips, seed 0); '
            'Holm step-down over the family, separately per metric. Labels: established = Holm p < 0.05; suggestive = not established but the '
            '95% or 90% CI excludes 0; no difference, bounded = the 90% CI includes 0, and a loss larger than the bound is rejected by a '
            'one-sided test at 5%. MDE = 2.80 × SD / √76.')
rows = []
for fam in ['X', 'E', 'P', 'Q', 'W', 'R6', 'E6', 'W6']:
    for r in EV['families'][fam]:
        for m, s_ in r['by_metric'].items():
            if fam in ('W', 'W6'):
                rows.append([fam, r['contrast'], m, f"{s_['count_tree']} vs {s_['count_B']} queries (discordant {s_['discordant'][0]} / {s_['discordant'][1]})",
                             '', '', f"{s_['p']:.5f}", f"{s_['p_holm']:.5f}", s_['label'], '; '.join(r['runs'])])
            else:
                rows.append([fam, r['contrast'], m, f2(s_['diff']), f"[{f2(s_['ci95'][0])}, {f2(s_['ci95'][1])}]", f"{s_['loss_bound']:.1f}",
                             f"{s_['p']:.4f}", f"{s_['p_holm']:.4f}", tag(s_), '; '.join(r['runs'])])
write_table('9b_families', ['family', 'comparison', 'metric', 'difference', '95% CI', 'loss ruled out beyond', 'p', 'p Holm (within family)',
                            'label', 'runs / files'], rows,
            'Families (results/robustness/evidence.json): X = LLM walker on the released tree vs flat dense / BM25 (all queries); E = embedding walkers; P = released trees on biology/robotics (LLM, all queries); '
            "Q = our all-query means vs the paper's Table 2 Qwen3.5-4B values (one-sample bootstrap; the paper's value treated as a constant); "
            'W = ThT wrong turns at depth 1 vs B (exact McNemar); R6 = round 6, biology (LLM, all queries); E6 / W6 = round 6, biology embedding '
            'walkers and first-level wrong turns vs B-bio. Labels as in table 9.')
shutil.copy(f'{LT}/results/robustness/b_caveat.md', f'{P}/tables/13_B_description_check.md')
cav = EV['b_caveat']
rows = [[i + 1] + [f"{f2(cav['llm'][t][i]['diff'])} [{f2(cav['llm'][t][i]['ci95'][0])}, {f2(cav['llm'][t][i]['ci95'][1])}]" for t in ['A', 'A2', 'D']]
        + [f"{f2(-cav['embedding_desc_B_minus_A'][i]['diff'])} [{f2(-cav['embedding_desc_B_minus_A'][i]['ci95'][1])}, {f2(-cav['embedding_desc_B_minus_A'][i]['ci95'][0])}]"]
        for i in range(20)]
with open(f'{P}/tables/13_B_description_check.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['iteration', 'A − B (LLM)', 'A2 − B (LLM)', 'D − B (LLM)', 'A − B (embedding walker, desc vectors)']); w.writerows(rows)
shutil.copy(f'{LT}/figs/b_caveat_by_iteration.png', f'{P}/figs/fig6_B_description_check.png')
s_ = cav['embedding_desc_B_minus_A'][9]   # (the LLM-walker A, A2, D − B lines are in the per-iteration block below)
POSTHOC.append(f"- [suggestive] ThT A − B after 10 iterations, embedding walker on description vectors (a reader that is not the 4B model; post hoc) | "
               f"{f2(-s_['diff'])} [{f2(-s_['ci95'][1])}, {f2(-s_['ci95'][0])}] | n=76 | results/part2/walker_theoremqa_theorems_top-down_desc.json, "
               f"results/round2/walker_theoremqa_theorems_top-down-redesc_desc.json | report_pack/tables/13_B_description_check.csv")

# ---------------- (10) LLM walker quality per iteration (ThT) ----------------
IC = f'{LT}/results/robustness/iteration_curves.json'
if os.path.exists(IC):
    ic = json.load(open(IC))['mean_by_iteration']
    rows = [[lab(t), m] + [f'{v:.2f}' for v in ic[t][m]] for t in ORDER if t in ic for m in ['nDCG@10', 'Recall@100']]
    write_table('10_iteration_curves', ['run', 'metric'] + [f'iter {i}' for i in range(1, 21)], rows,
                'Mean over the 76 ThT queries after each iteration (run.py all_eval_metrics pickles); iteration 20 = the reported value.')
    shutil.copy(f'{LT}/figs/iteration_curves_tht.png', f'{P}/figs/fig4_iteration_curves.png')
    for t in ['B', 'Gcen', 'H', 'F', 'C', 'R']:
        if t in ic:
            c = ic[t]['nDCG@10']
            MEAS.append(f"- ThT LLM walker mean nDCG@10 after iteration 5 / 10 / 15 / 20, {lab(t)} | {c[4]:.1f} / {c[9]:.1f} / {c[14]:.1f} / {c[19]:.1f} | "
                          f"n=76 | {run_dir(RUN[(S, t)])} | report_pack/tables/10_iteration_curves.csv")
BYI = f'{LT}/results/robustness/by_iteration_vs_B.json'
if os.path.exists(BYI):
    byi = json.load(open(BYI))['contrasts_vs_B']
    rows = []
    sfmt = lambda s_: f"{f2(s_['diff'])} [{f2(s_['ci95'][0])}, {f2(s_['ci95'][1])}]" + ('*' if s_['ci95'][0] > 0 or s_['ci95'][1] < 0 else '')
    for t, d in byi.items():
        rows.append([lab(t)] + [sfmt(d[k]) for k in ['iter5', 'iter10', 'iter20', 'change_10_to_20']] + ['suggestive (post hoc)', run_dir(RUN[(S, t)])])
        for k, w_ in [('iter10', 'nDCG@10 after 10 iterations'), ('change_10_to_20', 'gap change from iteration 10 to 20 (positive = closes the gap)')]:
            POSTHOC.append(f"- [suggestive] ThT {lab(t)} − B, {w_} (post hoc) | {sfmt(d[k]).rstrip('*')} | n=76 | {run_dir(RUN[(S, t)])}, "
                           f"{run_dir(RUN[(S, 'B')])} | report_pack/tables/10b_vs_B_by_iteration.csv")
    write_table('10b_vs_B_by_iteration', ['tree', '− B at iteration 5', '− B at iteration 10', '− B at iteration 20',
                                          'gap change 10 → 20 (positive = closes)', 'label', 'run dir'], rows,
                'nDCG@10, paired bootstrap over the 76 queries (seed 0, 10,000 resamples); `*` = 95% CI excludes 0. Gap change = per-query '
                '(tree − B at 20) − (tree − B at 10). Chosen after looking at the curves, so every row is labelled suggestive '
                '(results/robustness/by_iteration_vs_B.json).')

# ---------------- (11, 12) biology replication (round 6) ----------------
SB, NB = 'biology', 103
BNAME = {'HY': 'HY', 'HY2': 'HY seed 1', 'HYB': 'B-bio', 'HYG': 'G-cen-bio', 'HYR': 'R-bio', 'HYF': 'F-bio'}
if any((SB, t) in RUN for t in ['HYB', 'HYG', 'HYR', 'HYF']):
    rows = []
    for t in ['HY', 'HY2', 'HYB', 'HYG', 'HYR', 'HYF']:
        if (SB, t) not in RUN:
            rows.append([BNAME[t], '', '', 'not run'] + [''] * 11); continue
        r = RUN[(SB, t)]
        dh = paired_diff(pq(SB, 'HY', 'nDCG@10'), pq(SB, t, 'nDCG@10')) if t != 'HY' else None
        db = {m: paired_diff(pq(SB, 'HYB', m), pq(SB, t, m)) for m in B} if (SB, 'HYB') in RUN and t != 'HYB' else None
        gk = {'HYG': 'G-cen-bio − B-bio', 'HYR': 'R-bio − B-bio', 'HYF': 'F-bio − B-bio', 'HY': 'B-bio − HY'}.get(t)
        rows.append([BNAME[t], r['tree'], seed_of(r), f"{r['nDCG@10']:.2f}", f"{r['Recall@100']:.2f}", (fmt(dh) + star(dh)) if dh else '—',
                     (fmt(db['nDCG@10']) + star(db['nDCG@10'])) if db else '—', (fmt(db['Recall@100']) + star(db['Recall@100'])) if db else '—',
                     grade('R6', gk) if (db and gk) else '—', grade('R6', gk, 'Recall@100') if (db and gk) else '—',
                     f"{r['parse_failure_rate'] * 100:.2f}", r['prompt_tokens'], r['generation_tokens'], f"{r['wall_sec'] / 60:.0f}", run_dir(r)])
        if db:
            claim(f'biology LLM walker nDCG@10, {BNAME[t]} − B-bio', db['nDCG@10'], NB, [run_dir(r), run_dir(RUN[(SB, 'HYB')])],
                  'report_pack/tables/11_bio_replication_runs.csv')
    write_table('11_bio_replication_runs', ['run', 'tree', 'run seed', 'nDCG@10', 'Recall@100', 'nDCG@10 − HY [95% CI]', 'nDCG@10 − B-bio [95% CI]',
                                            'Recall@100 − B-bio [95% CI]', 'label (nDCG@10, vs B-bio)', 'label (Recall@100, vs B-bio)', 'parse failure %',
                                            'prompt tokens', 'generated tokens', 'wall min', 'run dir'], rows,
                "Round 6, biology, all 103 queries, round-2 protocol. All round-6 trees keep HY's 2,055 leaf-parent groups and their released "
                'descriptions; upper nodes described by Qwen3.5-4B (Figure 13). B-bio = HY placement; G-cen-bio = k-means on centroids; R-bio = random; '
                'F-bio = regular shape (results/round6/build_round6_bio_trees.json).')
    REP = [('G-cen − B', ('HYG', 'HYB'), ('Gcen', 'B')), ('R − G-cen', ('HYR', 'HYG'), ('R', 'Gcen')), ('R − B', ('HYR', 'HYB'), ('R', 'B')),
           ('G-cen − F', ('HYG', 'HYF'), ('Gcen', 'F')), ('F − B', ('HYF', 'HYB'), ('F', 'B')),
           ('B − released descriptions', ('HYB', 'HY'), ('B', 'A')), ('seed 1 − seed 0', ('HY2', 'HY'), ('Gcen2', 'Gcen'))]
    rows = []
    for name, (bb, ba), (tb, ta) in REP:
        dt = {m: paired_diff(pq(S, ta, m), pq(S, tb, m)) for m in B} if (S, ta) in RUN and (S, tb) in RUN else None
        dbio = {m: paired_diff(pq(SB, ba, m), pq(SB, bb, m)) for m in B} if (SB, ba) in RUN and (SB, bb) in RUN else None
        pooled = '—'
        if dt and dbio:
            w = np.array([1 / dt['nDCG@10']['se'] ** 2, 1 / dbio['nDCG@10']['se'] ** 2])
            e = np.array([dt['nDCG@10']['diff_b_minus_a'], dbio['nDCG@10']['diff_b_minus_a']])
            est, se = (w * e).sum() / w.sum(), 1 / np.sqrt(w.sum())
            qh = float((w * (e - est) ** 2).sum())
            pooled = f'{est:+.2f} [{est - 1.96 * se:+.2f}, {est + 1.96 * se:+.2f}]' + ('*' if abs(est) > 1.96 * se else '') + f'; Q={qh:.2f}'
            POSTHOC.append(f'- [suggestive] pooled ThT + biology (fixed effect, exploratory) nDCG@10, {name} | {est:+.2f} [{est - 1.96 * se:+.2f}, {est + 1.96 * se:+.2f}], Cochran Q={qh:.2f} | '
                          f'n=76+103 | {run_dir(RUN[(SB, bb)])}, {run_dir(RUN[(SB, ba)])}, {run_dir(RUN[(S, tb)])}, {run_dir(RUN[(S, ta)])} | report_pack/tables/12_replication.csv')
        if dbio:
            claim(f'biology {name} ({BNAME[bb]} − {BNAME[ba]}), nDCG@10', dbio['nDCG@10'], NB, [run_dir(RUN[(SB, bb)]), run_dir(RUN[(SB, ba)])],
                  'report_pack/tables/12_replication.csv')
        c = lambda d, m: (fmt(d[m]) + star(d[m])) if d else 'not run'
        lk = {'B − released descriptions': 'A − B', 'seed 1 − seed 0': 'G-cen2 − G-cen'}.get(name, name)
        bk = {'G-cen − B': 'G-cen-bio − B-bio', 'R − G-cen': 'R-bio − G-cen-bio', 'R − B': 'R-bio − B-bio', 'G-cen − F': 'G-cen-bio − F-bio',
              'F − B': 'F-bio − B-bio', 'B − released descriptions': 'B-bio − HY'}.get(name)
        blab = grade('R6', bk) if bk else grade('P', 'biology HY2 − HY')
        rows.append([name, f'{lab(tb)} − {lab(ta)}', c(dt, 'nDCG@10'), grade('L', lk), c(dt, 'Recall@100'), f'{BNAME[bb]} − {BNAME[ba]}',
                     c(dbio, 'nDCG@10'), blab if dbio else '—', c(dbio, 'Recall@100'), pooled, 'suggestive (exploratory)' if pooled != '—' else '—'])
    write_table('12_replication', ['contrast', 'ThT runs', 'ThT nDCG@10 [95% CI]', 'ThT label', 'ThT Recall@100 [95% CI]', 'biology runs',
                                   'biology nDCG@10 [95% CI]', 'biology label', 'biology Recall@100 [95% CI]', 'pooled nDCG@10 [95% CI]; Cochran Q',
                                   'pooled label'], rows,
                'Second minus first, paired bootstrap (seed 0, 10,000 resamples). Pooled: inverse-variance fixed effect of the two subsets (normal '
                'SEs); Q > 3.84 = the subsets disagree at the 5% level. ThT B − A changes every internal description, biology B-bio − HY only the upper ones.')
    if os.path.exists(f'{LT}/figs/round6_replication.png'):
        shutil.copy(f'{LT}/figs/round6_replication.png', f'{P}/figs/fig5_replication.png')

# ---------------- claims.md (every finding graded) ----------------
SRC = {'L': 'report_pack/tables/9_robustness.csv', 'X': 'report_pack/tables/9b_families.csv', 'E': 'report_pack/tables/9b_families.csv', 'P': 'report_pack/tables/4_bio_rob.csv',
       'Q': 'report_pack/tables/9b_families.csv', 'W': 'report_pack/tables/9b_families.csv', 'R6': 'report_pack/tables/12_replication.csv',
       'E6': 'report_pack/tables/9b_families.csv', 'W6': 'report_pack/tables/9b_families.csv'}
TOPIC = {'L': 'ThT, LLM walker (Qwen3.5-4B), iteration 20, 76 queries', 'X': 'LLM walker vs no-tree baselines (flat dense, BM25), all queries', 'E': 'embedding walkers (Qwen3-Embedding-0.6B), iteration 20',
         'W': 'ThT wrong turns at depth 1 vs B', 'P': 'released trees on biology (103 q) and robotics (101 q), LLM walker',
         'Q': "our all-query LLM results vs the paper's Table 2 (Qwen3.5-4B)", 'R6': 'round 6: biology replication, LLM walker, 103 queries',
         'E6': 'round 6: biology, embedding walkers vs B-bio', 'W6': 'round 6: biology wrong turns at depth 1 vs B-bio'}
claims = []
for fam in ['L', 'X', 'E', 'W', 'P', 'Q', 'R6', 'E6', 'W6']:
    rs = EV['families'][fam]
    if not rs:
        continue
    claims += ['', f'## {TOPIC[fam]} (family {fam}, {len(rs)} comparisons; Holm within the family)', '']
    for r in rs:
        for m, s_ in r['by_metric'].items():
            if fam in ('W', 'W6'):
                claims.append(f"- [{s_['label']}] {r['contrast']} | {s_['count_tree']} vs {s_['count_B']} of {s_['n']} (discordant {s_['discordant'][0]} / "
                              f"{s_['discordant'][1]}); exact McNemar p {s_['p']:.5f}, Holm {s_['p_holm']:.5f} | n={s_['n']} | {', '.join(r['runs'])} | {SRC[fam]}")
                continue
            claims.append(f"- [{tag(s_)}] {r['contrast']} ({r['what']}), {m} | {f2(s_['diff'])} [{f2(s_['ci95'][0])}, {f2(s_['ci95'][1])}]; "
                          f"p Holm {s_['p_holm']:.4f} | n={s_['n']} | {', '.join(r['runs'])} | {SRC[fam]}")
claims += ['', '## Deterministic structure (no sampling: exact for these trees and queries)', '']
orc = {}
for sub, trees in [('biology', ['bottom-up', 'hybrid']), ('robotics', ['bottom-up', 'hybrid']), (S, ['top-down', 'top-down-after-dynamic-updates'])]:
    for tr in trees:
        o = json.load(open(f'{LT}/results/part1/oracle_{sub}_{tr}.json'))
        orc[(sub, tr)] = o['summary_by_iter']['10']['gold_found_micro']
claims.append('- [established] oracle (perfect scorer inside LATTICE search): every released tree puts all gold documents into the prediction set '
              f"by N=10 | gold found at N=10: {', '.join(f'{s_} {t} {v * 100:.1f}%' for (s_, t), v in orc.items())} | 103 / 101 / 76 queries | — | "
              'results/part1/oracle_*.json')
built = {'C': 'round2/oracle_theoremqa_theorems_kmeans.json', 'E': 'round3/oracle_theoremqa_theorems_td-kmleaves.json',
         'F': 'round3/oracle_theoremqa_theorems_kmupper-tdleaves.json', 'C5': 'round3/oracle_theoremqa_theorems_kmeans-d5.json',
         'G-cen': 'round4/oracle_theoremqa_theorems_g-cen.json', 'G-desc': 'round4/oracle_theoremqa_theorems_g-desc.json',
         'H': 'round5/oracle_theoremqa_theorems_h.json', 'R': 'round5/oracle_theoremqa_theorems_r.json',
         'B-bio': 'round6/oracle_biology_hy-b.json', 'G-cen-bio': 'round6/oracle_biology_hy-gcen.json',
         'R-bio': 'round6/oracle_biology_hy-r.json', 'F-bio': 'round6/oracle_biology_hy-f.json'}
first100 = {}
for t, f in built.items():
    f = f'{LT}/results/{f}'
    if os.path.exists(f):
        o = json.load(open(f))['summary_by_iter']
        first100[t] = min((int(k) for k, v in o.items() if v['gold_found_micro'] >= 1 - 1e-12), default=None)
late = [t for t, n in first100.items() if n is None or n > 20]
claims.append(f"- [established] oracle: {'every tree built in this study' if not late else 'every built tree except ' + ', '.join(late)} puts all gold "
              f"documents into the prediction set within N=20 | first N with 100% of gold (oracle run to N=40): "
              f"{', '.join(f'{t} {n if n is not None else (chr(62) + str(40))}' for t, n in first100.items())} | — | — | results/round*/oracle_*.json")
claims += ['', '## Post hoc and exploratory (always "suggestive", whatever the CI)', ''] + POSTHOC
claims += ['', '## Measurements (values behind the findings; not comparisons, so not labelled)', ''] + MEAS
hdr = ['# claims (generated by scripts/build_report_pack.py from results/robustness/evidence.json; do not edit by hand)', '',
       'Every finding carries one label, assigned by fixed rules per metric (scripts/robustness.py):',
       '- **established**: Holm-adjusted p < 0.05 within its family (paired sign-flip permutation test, 10,000 flips; exact McNemar for wrong turns); '
       'deterministic structural facts (oracle) are also marked established;',
       '- **no difference, bounded (loss > X ruled out)**: the 90% bootstrap CI includes 0; a loss larger than X points is rejected by a one-sided test at 5%;',
       '- **suggestive**: not established, but the 95% or the 90% CI excludes 0; or the analysis is post hoc / exploratory.',
       '', 'Families (fixed before grading): L = 25 ThT LLM-walker contrasts of rounds 2–5; X = 6 LLM-walker vs no-tree baseline contrasts; E = 21 embedding-walker contrasts; W = 7 wrong-turn tests; '
       'P = 4 released-tree contrasts on biology/robotics; Q = 6 comparisons with the paper\'s Table 2; R6 = 6 round-6 biology contrasts; '
       'E6 / W6 = round-6 biology embedding walkers (6) and first-level wrong turns (3), declared with round 6.',
       'Format: [label] claim | difference [95% CI]; p Holm | n | run IDs (results/part3/<run dir>) or walker files | source file. '
       'Differences are first − second, paired by query (bootstrap seed 0, 10,000 resamples).']
open(f'{P}/claims.md', 'w').write('\n'.join(hdr + claims) + '\n')
open(f'{P}/README.md', 'w').write('\n'.join([
    '# report_pack', '', 'Generated by `cd scripts && python build_report_pack.py` (CPU only; reads results/part3/summary.json, the per-query',
    'metric pickles and results/round*/). Re-run after any new run. Numbers only.', '',
    '- tables/1_tht_master: every ThT tree vs B', '- tables/2_round3_effects: 2×2 effects and C5 − C', '- tables/3_contrasts_round4_5',
    '- tables/4_bio_rob', '- tables/5_description_cost', '- tables/6_protocol_deviations', '- tables/7_wrong_turn (+ .json per query)',
    '- tables/8_oracle_ceiling (data behind fig 3)', '- tables/9_robustness: family L graded (Holm p, loss bound, MDE, label)',
    '- tables/9b_families: the other graded families (E, P, Q, W, R6)', '- tables/13_B_description_check (+ fig 6): A, A2, D − B by iteration, LLM vs embedding walker',
    '- tables/10_iteration_curves (data behind fig 4)', '- tables/10b_vs_B_by_iteration: each tree − B after 5 / 10 / 20 iterations (exploratory)', '- tables/11_bio_replication_runs, 12_replication (round 6, biology; once run)',
    '- figs/fig1_ndcg_vs_B.png, fig2_wrong_turn.png, fig3_oracle_ceiling.png, fig4_iteration_curves.png, fig5_replication.png (round 6), fig6_B_description_check.png',
    '- claims.md: every finding with its label (established / no difference, bounded / suggestive)', '', f'Runs included: ThT {", ".join(lab(t) for t in ORDER)}; biology/robotics HY, BU, HY2; biology round 6: '
    f'{", ".join(BNAME[t] for t in ["HYB", "HYG", "HYR", "HYF"] if (SB, t) in RUN) or "none yet"}.']) + '\n')
save_json({'tht_runs': ORDER, 'bio_round6_runs': [t for t in ['HYB', 'HYG', 'HYR', 'HYF'] if (SB, t) in RUN], 'n_labelled_claims': sum(c.startswith('- [') for c in claims), 'n_measurements': len(MEAS)}, f'{P}/build_info.json')
print('report_pack:', len(ORDER), 'ThT runs,', sum(c.startswith('- [') for c in claims), 'labelled claims,', len(MEAS), 'measurements')
