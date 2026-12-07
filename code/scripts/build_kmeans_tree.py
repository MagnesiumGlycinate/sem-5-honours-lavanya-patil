"""Tree C: hierarchical k-means on the Qwen3-Embedding doc vectors (Part 2), matched to a released tree's shape:
the same number of nodes at depth 1 and 2 and the same number of leaf-parent clusters; documents sit at depth 4.
Child counts are allocated to parents in proportion to their size; leaf clusters larger than the reference tree's
largest branching are split again with k-means. Internal descriptions are left empty (written by describe_tree.py)."""
import argparse
import json
import math
import pickle
import time

import numpy as np
from sklearn.cluster import KMeans

from common import LT, load_bright, load_tree, save_json, tree_path

ap = argparse.ArgumentParser()
ap.add_argument('--subset', default='theoremqa_theorems')
ap.add_argument('--ref_tree', default='top-down')
ap.add_argument('--out_version', default='kmeans-nodesc')
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
t0 = time.time()

docs_df, _ = load_bright(a.subset)
root, reg, leaves, _ = load_tree(a.subset, a.ref_tree, docs_df)
def walk(n, d=0):
    yield n, d
    for c in n.child:
        yield from walk(c, d + 1)
nodes = list(walk(root))
n_d1 = sum(1 for n, d in nodes if d == 1)
n_d2 = sum(1 for n, d in nodes if d == 2)
leaf_parents = [n for n, _ in nodes if n.child and all(not c.child for c in n.child)]
n_lp, max_branch = len(leaf_parents), max(len(n.child) for n, _ in nodes if n.child)

from utils import get_node_id
doc_ids = json.load(open(f'{LT}/data/emb/{a.subset}/doc_ids.json'))
X = np.load(f'{LT}/data/emb/{a.subset}/docs.npy').astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
leaf_by_doc = {get_node_id(l.id, docs_df): l for l, _ in leaves}
assert set(leaf_by_doc) == set(doc_ids), 'embedding rows and tree leaves must cover the same documents'


def kmeans(idx, k, seed):
    k = min(k, len(idx))
    if k <= 1:
        return [idx]
    lab = KMeans(n_clusters=k, random_state=seed, n_init=4).fit_predict(X[idx])
    return [idx[lab == j] for j in range(k) if (lab == j).any()]


def allocate(sizes, total, lo):
    """Split `total` children across groups in proportion to size (largest remainder), at least `lo` each, at most the size."""
    sizes = np.asarray(sizes)
    k = np.maximum(lo, np.floor(sizes / sizes.sum() * total)).astype(int)
    while k.sum() < total:
        k[np.argmax(sizes / sizes.sum() * total - k)] += 1
    return np.minimum(k, sizes)


all_idx = np.arange(len(doc_ids))
level1 = kmeans(all_idx, n_d1, a.seed)
level2 = [kmeans(g, k, a.seed) for g, k in zip(level1, allocate([len(g) for g in level1], n_d2, 2))]
flat2 = [g for gs in level2 for g in gs]
k3 = allocate([len(g) for g in flat2], n_lp, 1)
splits = 0
median_branch = np.median([len(n.child) for n in leaf_parents])


def cap(c):
    """Split a leaf cluster until no slate is larger than the reference tree's largest branching."""
    global splits
    if len(c) <= max_branch:
        return [c]
    splits += 1
    return [x for part in kmeans(c, max(2, math.ceil(len(c) / median_branch)), a.seed) for x in cap(part)]


level3 = [[x for c in kmeans(g, k, a.seed) for x in cap(c)] for g, k in zip(flat2, k3)]

leaf_dict = lambda i: {k: v for k, v in leaf_by_doc[doc_ids[i]].to_dict().items() if k in ('desc', 'id', 'embs')} | {'child': None}
node = lambda nid, child: {'desc': '', 'id': nid, 'embs': None, 'child': child}
it3 = iter(level3)
tree = node('root', [])
for i, gs in enumerate(level2):
    d1 = node(f'km{i}', [])
    for j, _ in enumerate(gs):
        d2 = node(f'km{i}.{j}', [node(f'km{i}.{j}.{m}', [leaf_dict(x) for x in c]) for m, c in enumerate(next(it3))])
        d1['child'].append(d2)
    tree['child'].append(d1)
pickle.dump(tree, open(tree_path(a.subset, a.out_version), 'wb'))

lp_sizes = [len(c) for cs in level3 for c in cs]
stats = {'subset': a.subset, 'ref_tree': a.ref_tree, 'seed': a.seed, 'kmeans': 'sklearn KMeans(n_init=4, random_state=seed) on L2-normalised Qwen3-Embedding-0.6B doc vectors',
         'ref_counts': {'depth1': n_d1, 'depth2': n_d2, 'leaf_parents': n_lp, 'max_branching': max_branch},
         'built_counts': {'depth1': len(level1), 'depth2': len(flat2), 'leaf_parents': len(lp_sizes), 'oversize_leaf_clusters_split': splits},
         'leaf_parent_size': {'mean': float(np.mean(lp_sizes)), 'median': float(np.median(lp_sizes)), 'max': int(max(lp_sizes)), 'min': int(min(lp_sizes))},
         'cpu_sec': time.time() - t0, 'out': tree_path(a.subset, a.out_version)}
save_json(stats, f'{LT}/results/round2/build_kmeans_tree.json')
print(stats)
