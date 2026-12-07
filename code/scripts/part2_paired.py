"""Paired 95% bootstrap CIs for the Part 2 comparisons (and the Part 3 LLM walker vs flat dense), per subset, on the
first 50 queries (the ones run.py --num_eval_samples 50 uses) and on all queries."""
import json

import pandas as pd

from common import LT, SUBSETS, TREES, paired_diff, save_json

METRICS = {'nDCG@10': ('per_query_ndcg10', 'nDCG@10'), 'Recall@100': ('per_query_recall100', 'Recall@100')}
p3 = {(r['subset'], r['tree']): r for r in json.load(open(f'{LT}/results/part3/summary.json'))['runs'] if r['num_eval_samples'] == 50}


def per_query(s, metric):
    """method name -> per-query scores over all queries (LLM runs: first 50 only)."""
    bkey, wkey = METRICS[metric]
    b = json.load(open(f'{LT}/results/part2/baselines_{s}.json'))
    out = {'BM25 (Pyserini BoW)': b['bm25']['all'][bkey], 'flat dense': b['flat_dense']['all'][bkey]}
    for t in TREES[s]:
        for k in (['centroid'] if t == 'placebo' else ['desc', 'centroid']):
            w = json.load(open(f'{LT}/results/part2/walker_{s}_{t}_{k}.json'))
            out[f'walker {t} {k}'] = [r['per_iter'][-1][wkey] for r in w['per_query']]
    for t in TREES[s]:
        if (s, t) in p3:
            df = pd.read_pickle(p3[(s, t)]['metrics_file'])
            out[f'LLM {t}'] = df[df.columns.get_level_values(0).unique()[-1]][wkey].tolist()
    return out


def comparisons(s, names):
    real = [t for t in TREES[s] if t != 'placebo']
    c = [(f'walker {t} {k}', 'flat dense') for t in real for k in ['desc', 'centroid']]
    c += [(f'walker {t} desc', f'walker {t} centroid') for t in real]
    c += [(f'walker {real[1]} {k}', f'walker {real[0]} {k}') for k in ['desc', 'centroid']]
    c += [(f'walker {t} centroid', 'walker placebo centroid') for t in real]
    c += [(f'LLM {t}', 'flat dense') for t in real if f'LLM {t}' in names]
    return c


rows = []
for s in SUBSETS:
    for metric in METRICS:
        pq = per_query(s, metric)
        for b_name, a_name in comparisons(s, pq):
            for scope in ['first50', 'all']:
                if b_name.startswith('LLM') and scope == 'all':
                    continue
                n = 50 if scope == 'first50' else len(pq[a_name])
                rows.append({'subset': s, 'metric': metric, 'scope': scope, 'b': b_name, 'a': a_name,
                             **paired_diff(pq[a_name][:n], pq[b_name][:n])})
save_json({'bootstrap_seed': 0, 'bootstrap_samples': 10000, 'rows': rows}, f'{LT}/results/part2/paired_ci.json')

lines = ['| subset | scope | B − A | nDCG@10 B − A [95% CI] | Recall@100 B − A [95% CI] |', '|---|---|---|---|---|']
key = lambda r: (r['subset'], r['scope'], r['b'], r['a'])
by = {}
for r in rows:
    by.setdefault(key(r), {})[r['metric']] = r
fmt = lambda r: f"{r['diff_b_minus_a']:+.2f} [{r['ci95_bootstrap'][0]:+.2f}, {r['ci95_bootstrap'][1]:+.2f}]{'' if r['ci95_bootstrap'][0] <= 0 <= r['ci95_bootstrap'][1] else ' *'}"
for (s, scope, b, a), m in by.items():
    lines.append(f"| {s} | {scope} | {b} − {a} | {fmt(m['nDCG@10'])} | {fmt(m['Recall@100'])} |")
open(f'{LT}/results/part2/paired_ci.md', 'w').write('\n'.join(lines) + '\n\n`*` = 95% CI excludes 0.\n')
print('\n'.join(lines))
