"""Round 3 trees on theoremqa_theorems (internal descriptions left empty; describe_tree.py writes them with Figure 13).

E  (td-kmleaves-nodesc): A's upper levels kept. Inside every node of A that is a grandparent of leaves, the documents
   under its leaf-parent children are regrouped with k-means into the same number of leaf-parents A had there
   (children of that node that are not leaf-parents are kept as they are).
F  (kmupper-tdleaves-nodesc): A's leaf-parent groups kept (same documents per group). The upper levels are rebuilt
   with hierarchical k-means on the leaf-parent centroids: 22 nodes at depth 1 and 252 at depth 2 (as in A), then
   one more level of DEPTH3 nodes, so every leaf-parent is at depth 4 and every document at depth 5 (A's max depth).
C5 (kmeans-d5-nodesc): C's leaf-parent groups kept, upper levels rebuilt exactly as for F.

A has no single depth-3 count to copy (its depth-3 nodes are mostly leaf-parents, with leaves at depths 3, 4 and 5),
so DEPTH3 = round(sqrt(252 * 2162)) = 738: the geometric mean of A's depth-2 and leaf-parent counts, i.e. ~2.9
children per node at depths 2->3 and 3->4.
Every k-means call: sklearn KMeans(n_init=4, random_state=0) on L2-normalised vectors (docs: Qwen3-Embedding-0.6B
vectors from Part 2; groups: normalised mean of their doc vectors). Assignment to the k-means centroids is
capacity-constrained (greedy by descending cosine) so that no node gets more children than A's largest branching (31);
when no capacity binds, this is the plain nearest-centroid assignment. Child counts per parent are allocated in
proportion to parent size (largest remainder), at most 31 each.
"""
import json
import math
import pickle
import time

import numpy as np
from sklearn.cluster import KMeans

from common import LT, load_bright, safe_pickle_load, save_json, tree_path
from utils import get_node_id

S, SEED, CAP = 'theoremqa_theorems', 0, 31
t0 = time.time()
docs_df, _ = load_bright(S)
doc_ids = json.load(open(f'{LT}/data/emb/{S}/doc_ids.json'))
row = {d: i for i, d in enumerate(doc_ids)}
X = np.load(f'{LT}/data/emb/{S}/docs.npy').astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)

A = safe_pickle_load(tree_path(S, 'top-down'))
C = safe_pickle_load(tree_path(S, 'kmeans'))
is_leaf = lambda n: not n.get('child')
is_lp = lambda n: not is_leaf(n) and all(is_leaf(c) for c in n['child'])
leaf_row = lambda n: row[get_node_id(n['id'], docs_df)]
leaf_copy = lambda n: {'desc': n['desc'], 'id': n['id'], 'embs': n.get('embs'), 'child': None}
node = lambda nid, child: {'desc': '', 'id': nid, 'embs': None, 'child': child}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def kmeans_cap(V, k, cap=CAP):
    """k-means labels for rows of V with at most `cap` rows per cluster (greedy capacity-constrained assignment)."""
    n = len(V)
    k = min(k, n)
    if k <= 1:
        return np.zeros(n, int)
    cent = unit(KMeans(n_clusters=k, random_state=SEED, n_init=4).fit(V).cluster_centers_)
    sim = V @ cent.T
    lab, load = -np.ones(n, int), np.zeros(k, int)
    for flat in np.argsort(-sim, axis=None):
        i, j = divmod(flat, k)
        if lab[i] < 0 and load[j] < cap:
            lab[i], load[j] = j, load[j] + 1
    for j in np.where(load == 0)[0]:  # never seen in practice; keep k clusters non-empty
        big = np.argmax(np.bincount(lab, minlength=k))
        i = np.where(lab == big)[0][np.argmax(sim[lab == big, j])]
        lab[i] = j
    return lab


def allocate(sizes, total, lo):
    sizes = np.asarray(sizes, float)
    k = np.minimum(np.maximum(lo, np.floor(sizes / sizes.sum() * total)), np.minimum(sizes, CAP)).astype(int)
    while k.sum() < total:
        room = (k < np.minimum(sizes, CAP))
        if not room.any():
            break
        gap = np.where(room, sizes / sizes.sum() * total - k, -np.inf)
        k[np.argmax(gap)] += 1
    return k


def depth_stats(root):
    out, lp_depth, branch = {}, {}, []
    def walk(n, d):
        out[d] = out.get(d, 0) + 1
        if not is_leaf(n):
            branch.append(len(n['child']))
            if is_lp(n):
                lp_depth[d] = lp_depth.get(d, 0) + 1
            for c in n['child']:
                walk(c, d + 1)
    walk(root, 0)
    lp_sizes = []
    def lps(n):
        if is_lp(n):
            lp_sizes.append(len(n['child']))
        elif not is_leaf(n):
            for c in n['child']:
                lps(c)
    lps(root)
    return {'nodes_per_depth': out, 'leaf_parents_per_depth': lp_depth, 'num_leaf_parents': len(lp_sizes),
            'num_internal': len(branch), 'max_branching': max(branch), 'median_branching': float(np.median(branch)),
            'leaf_parent_size': {'mean': float(np.mean(lp_sizes)), 'median': float(np.median(lp_sizes)),
                                 'min': int(min(lp_sizes)), 'max': int(max(lp_sizes))}}


def count_leaves(n):
    return 1 if is_leaf(n) else sum(count_leaves(c) for c in n['child'])


# ---------------- E: A's upper levels, k-means leaf groups inside each grandparent of leaves ----------------
def build_E(n, nid='root'):
    if is_leaf(n):
        return leaf_copy(n)
    lp_kids = [c for c in n['child'] if is_lp(c)]
    if not lp_kids:
        return node(n['id'] if n['id'] is not None else nid, [build_E(c, f'{nid}.{i}') for i, c in enumerate(n['child'])])
    leaves = [l for c in lp_kids for l in c['child']]
    rows = np.array([leaf_row(l) for l in leaves])
    lab = kmeans_cap(X[rows], len(lp_kids))
    new_lp = [node(f'{nid}.kml{j}', [leaf_copy(leaves[i]) for i in np.where(lab == j)[0]]) for j in range(len(lp_kids))]
    other = [build_E(c, f'{nid}.{i}') for i, c in enumerate(n['child']) if not is_lp(c)]
    return node(n['id'] if n['id'] is not None else nid, other + new_lp)


E = build_E(A)
E['id'], E['desc'] = 'root', ''


# ---------------- F and C5: keep a tree's leaf-parent groups, rebuild upper levels to depth 5 ----------------
def leaf_parents(n):
    if is_lp(n):
        return [n]
    return [] if is_leaf(n) else [x for c in n['child'] for x in leaf_parents(c)]


DEPTH1, DEPTH2 = 22, 252
DEPTH3 = round(math.sqrt(DEPTH2 * len(leaf_parents(A))))


def build_upper(lps, tag):
    cent = unit(np.stack([X[[leaf_row(l) for l in lp['child']]].mean(0) for lp in lps]))
    idx = np.arange(len(lps))
    lab1 = kmeans_cap(cent, DEPTH1, cap=len(lps))  # no capacity at the top: cluster sizes are not branching
    g1 = [idx[lab1 == j] for j in range(DEPTH1)]
    k2 = allocate([len(g) for g in g1], DEPTH2, 2)
    g2 = [[g[lab == j] for j in range(k)] for g, k in zip(g1, k2) for lab in [kmeans_cap(cent[g], k, cap=len(g))]]
    flat2 = [g for gs in g2 for g in gs]
    k3 = allocate([len(g) for g in flat2], DEPTH3, 1)
    g3 = [[g[lab == j] for j in range(k)] for g, k in zip(flat2, k3) for lab in [kmeans_cap(cent[g], k)]]
    lp_copy = lambda i, nid: node(nid, [leaf_copy(l) for l in lps[i]['child']])
    root, it3 = node('root', []), iter(g3)
    for a, gs in enumerate(g2):
        d1 = node(f'{tag}{a}', [])
        for b, _ in enumerate(gs):
            d2 = node(f'{tag}{a}.{b}', [])
            for c, g in enumerate(next(it3)):
                d2['child'].append(node(f'{tag}{a}.{b}.{c}', [lp_copy(i, f'{tag}{a}.{b}.{c}.{m}') for m, i in enumerate(g)]))
            d1['child'].append(d2)
        root['child'].append(d1)
    return root


F = build_upper(leaf_parents(A), 'fu')
C5 = build_upper(leaf_parents(C), 'c5u')

stats = {'subset': S, 'seed': SEED, 'cap_children': CAP, 'depth1': DEPTH1, 'depth2': DEPTH2, 'depth3_F_C5': DEPTH3,
         'kmeans': 'sklearn KMeans(n_init=4, random_state=0) on L2-normalised Qwen3-Embedding-0.6B vectors, capacity-constrained assignment',
         'A': depth_stats(A), 'C': depth_stats(C)}
for name, version, t in [('E', 'td-kmleaves-nodesc', E), ('F', 'kmupper-tdleaves-nodesc', F), ('C5', 'kmeans-d5-nodesc', C5)]:
    assert count_leaves(t) == len(doc_ids), (name, count_leaves(t))
    pickle.dump(t, open(tree_path(S, version), 'wb'))
    stats[name] = depth_stats(t) | {'version': version}
# sanity: F keeps exactly A's leaf groups, C5 exactly C's
grp = lambda t: sorted(tuple(sorted(leaf_row(l) for l in lp['child'])) for lp in leaf_parents(t))
assert grp(F) == grp(A) and grp(C5) == grp(C)
stats['checks'] = 'all documents present once per tree; F leaf groups == A leaf groups; C5 leaf groups == C leaf groups'
stats['cpu_sec'] = time.time() - t0
save_json(stats, f'{LT}/results/round3/build_round3_trees.json')
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'leaf_parent_size'}) for k, v in stats.items()}, indent=1, default=str))
