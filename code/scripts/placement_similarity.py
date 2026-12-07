"""Reconcile rounds 4 and 6 on biology (CPU only, no LLM): how similar are the top-level placements of the released bottom-up and
hybrid trees and of the round-6 trees, and how do their shapes compare?

For every pair of trees: adjusted Rand index (ARI, sklearn) between the partitions of the 57,359 documents by depth-1 subtree, and by
depth-2 node (documents sitting at depth <= 2 form their own singleton part at depth 2), plus the share of document pairs that share
a depth-1 subtree in the first tree and still do in the second. Shape: nodes per depth, root branching, median branching of internal
nodes, documents per depth. Gold concentration per query (distinct depth-1 / depth-2 subtrees holding a query's gold) is read from the
Part 1 / round-6 diagnostics. Writes results/round6/placement_similarity.{json,md}.
"""
import itertools
import json
from collections import Counter

import numpy as np
from sklearn.metrics import adjusted_rand_score

from common import LT, load_bright, load_tree, save_json
from utils import get_node_id

S = 'biology'
TREES = [('bottom-up', 'bottom-up (released)'), ('hybrid', 'hybrid = HY (released; B-bio has the same structure)'),
         ('hy-gcen', 'G-cen-bio'), ('hy-f', 'F-bio'), ('hy-r', 'R-bio')]
docs_df, _ = load_bright(S)
doc_ids = sorted(docs_df.id)
assign, shape = {}, {}
for tv, _ in TREES:
    root, reg, leaves, _ = load_tree(S, tv, docs_df)
    d1, d2, depth = {}, {}, {}
    for leaf, path in leaves:
        d = get_node_id(leaf.id, docs_df)
        d1[d] = path[0]
        d2[d] = tuple(path[:2]) if len(path) > 2 else ('doc',) + tuple(path)   # docs at depth <= 2: own part
        depth[d] = len(path)
    assert len(d1) == len(doc_ids)
    assign[tv] = {'d1': np.array([hash(d1[d]) for d in doc_ids]), 'd2': np.array([hash(d2[d]) for d in doc_ids])}
    per_depth, branching = Counter(), []
    def walk(n, k=0):
        if n.child:
            per_depth[k] += 1; branching.append(len(n.child))
            for c in n.child:
                walk(c, k + 1)
    walk(root)
    shape[tv] = {'root_branching': len(root.child), 'internal_nodes_per_depth': dict(sorted(per_depth.items())),
                 'median_branching': float(np.median(branching)), 'max_depth_of_documents': max(depth.values()),
                 'documents_per_depth': dict(sorted(Counter(depth.values()).items()))}

pairs = Counter
def kept(a, b):  # share of document pairs sharing a part in a that also share one in b
    ca = Counter(a); cab = Counter(zip(a, b))
    tot = sum(v * (v - 1) // 2 for v in ca.values())
    return sum(v * (v - 1) // 2 for v in cab.values()) / tot

ari = {}
for (a, _), (b, _) in itertools.combinations(TREES, 2):
    ari[f'{a} vs {b}'] = {'ari_depth1': float(adjusted_rand_score(assign[a]['d1'], assign[b]['d1'])),
                          'ari_depth2': float(adjusted_rand_score(assign[a]['d2'], assign[b]['d2'])),
                          'depth1_pairs_kept_a_to_b': float(kept(assign[a]['d1'], assign[b]['d1']))}

gold = {}
P1 = json.load(open(f'{LT}/results/part1/diag_{S}.json'))['trees']
for tv, _ in TREES:
    g = (P1.get(tv) or json.load(open(f'{LT}/results/round6/diag_{S}-{tv}.json'))['trees'][tv])['gold']
    gold[tv] = {k: {'mean': g[k]['mean'], 'median': g[k]['median']} for k in ['d1_subtrees', 'd2_subtrees', 'lca_depth', 'min_expansions']}

out = {'subset': S, 'trees': dict(TREES), 'pairwise': ari, 'shape': shape, 'gold_concentration': gold}
save_json(out, f'{LT}/results/round6/placement_similarity.json', cmd='placement_similarity.py')
name = dict(TREES)
md = ['### biology: similarity of top-level placements (adjusted Rand index over the 57,359 documents)\n',
      '| tree pair | ARI, depth-1 subtree | ARI, depth-2 node | document pairs sharing a depth-1 subtree in the first that still do in the second |',
      '|---|---|---|---|']
for k, v in ari.items():
    a, b = k.split(' vs ')
    md.append(f"| {name[a].split(' (')[0].split(' =')[0]} vs {name[b].split(' (')[0].split(' =')[0]} | {v['ari_depth1']:.3f} | {v['ari_depth2']:.3f} | {v['depth1_pairs_kept_a_to_b'] * 100:.1f}% |")
md += ['', '### biology: shape and gold concentration\n',
       '| tree | root branching | internal nodes at depths 0 / 1 / 2 / 3 / 4 / 5 | median branching | documents per depth | gold: mean depth-1 subtrees / depth-2 subtrees per query | mean min. expansions to reach all gold |',
       '|---|---|---|---|---|---|---|']
for tv, nm in TREES:
    sh, g = shape[tv], gold[tv]
    md.append(f"| {nm} | {sh['root_branching']} | {' / '.join(str(sh['internal_nodes_per_depth'].get(i, 0)) for i in range(6))} | "
              f"{sh['median_branching']:g} | {', '.join(f'{d}: {n:,}' for d, n in sh['documents_per_depth'].items())} | "
              f"{g['d1_subtrees']['mean']:.2f} / {g['d2_subtrees']['mean']:.2f} | {g['min_expansions']['mean']:.2f} |")
md.append('\nARI = 1 for identical partitions, ≈ 0 for unrelated ones. B-bio has exactly HY\'s structure (asserted in round 6), so HY stands for both.')
open(f'{LT}/results/round6/placement_similarity.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
