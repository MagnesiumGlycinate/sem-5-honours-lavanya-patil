"""Round 4 shape-control trees on theoremqa_theorems: A's exact topology, k-means placement of A's leaf-parents.

G-cen (g-cen-nodesc) and G-desc (g-desc-nodesc) keep, node for node, the topology of A (= B) above the documents: every upper
node's number of children and depth, the leaf-parent slots (64 / 1,876 / 222 at depths 2 / 3 / 4), and A's 2,162 leaf-parent groups (same documents, B's leaf-parent descriptions). Only *which*
leaf-parent sits in which leaf-parent slot changes. A leaf-parent keeps its own size, so a slot's document count (and the
document-depth histogram) can differ slightly from A's; both are reported. Placement is top-down: at every upper node, the leaf-parents assigned to it
are split among its children with size-constrained k-means, where child j must receive exactly s_j leaf-parents, s_j = the
number of leaf-parent slots in A's subtree under that child (1 if the child is itself a leaf-parent slot). Subtree sizes are
therefore matched in leaf-parents at every node (document counts per subtree follow from which groups land there; reported).
Vectors (L2-normalised, cosine):
  G-cen : centroid of the leaf-parent's document vectors (Qwen3-Embedding-0.6B, Part 2), as for F;
  G-desc: Qwen3-Embedding-0.6B embedding of the leaf-parent's B description (data/emb/.../nodevec-top-down-redesc-desc.npy,
          written in round 2 by embed.py from the same descriptions).
Size-constrained k-means: init sklearn KMeans(n_init=4, random_state=0) centroids, then alternate (a) exact-size assignment
(min-cost transportation solved as a linear assignment with child j's column repeated s_j times; cost = −cosine) and
(b) centroid update, until labels stop changing (max 50 rounds). Upper-node descriptions are left empty (describe_tree.py
--keep_height1 writes them with Figure 13); leaf-parent descriptions are B's.
"""
import json
import pickle
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from common import LT, load_bright, load_tree, save_json, tree_path
from utils import get_node_id

S, SEED = 'theoremqa_theorems', 0
t0 = time.time()
docs_df, _ = load_bright(S)
doc_ids = json.load(open(f'{LT}/data/emb/{S}/doc_ids.json'))
row = {d: i for i, d in enumerate(doc_ids)}
X = np.load(f'{LT}/data/emb/{S}/docs.npy').astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)

root, reg, leaves, _ = load_tree(S, 'top-down-redesc', docs_df)   # B: A's topology + 4B descriptions
is_lp = lambda n: bool(n.child) and all(not c.child for c in n.child)


def lps_under(n):
    return [n] if is_lp(n) else [x for c in n.child for x in lps_under(c)]


LPS = lps_under(root)
lp_index = {id(n): i for i, n in enumerate(LPS)}
slots = lambda n: 1 if is_lp(n) else sum(slots(c) for c in n.child)
desc_vec = np.load(f'{LT}/data/emb/{S}/nodevec-top-down-redesc-desc.npy')
VEC = {'cen': unit(np.stack([X[[row[get_node_id(l.id, docs_df)] for l in lp.child]].mean(0) for lp in LPS])),
       'desc': unit(np.stack([np.asarray(desc_vec[lp.registry_idx], dtype=np.float32) for lp in LPS]))}
strip = lambda n: {'desc': n.desc, 'id': n.id, 'embs': getattr(n, 'embs', None), 'child': [strip(c) for c in n.child] if n.child else None}


def constrained_kmeans(V, sizes, log):
    k = len(sizes)
    if k == 1:
        return np.zeros(len(V), int)
    cent = unit(KMeans(n_clusters=k, random_state=SEED, n_init=4).fit(V).cluster_centers_)
    cols = np.repeat(np.arange(k), sizes)
    lab = None
    for it in range(50):
        r, c = linear_sum_assignment(-(V @ cent.T)[:, cols])
        new = np.empty(len(V), int); new[r] = cols[c]
        if lab is not None and (new == lab).all():
            break
        lab = new
        cent = unit(np.stack([V[lab == j].mean(0) for j in range(k)]))
    log.append(it + 1)
    return lab


def place(tmpl, idx, V, tag, path, log):
    """Rebuild template node `tmpl` holding the leaf-parents `idx` (indices into LPS)."""
    if is_lp(tmpl):
        assert len(idx) == 1
        return strip(LPS[idx[0]])
    sizes = [slots(c) for c in tmpl.child]
    assert sum(sizes) == len(idx)
    lab = constrained_kmeans(V[idx], sizes, log)
    kids = [place(c, idx[lab == j], V, tag, f'{path}.{j}', log) for j, c in enumerate(tmpl.child)]
    return {'desc': '', 'id': f'{tag}{path}', 'embs': None, 'child': kids}


def signature(n):  # topology above the documents: child counts in DFS order, every leaf-parent slot marked 'LP'
    if n.get('child') and all(not c.get('child') for c in n['child']):
        return ['LP']
    return [len(n['child'])] + [x for c in n['child'] for x in signature(c)]


def doc_depths(n, d=0, out=None):
    out = {} if out is None else out
    if not n.get('child'):
        out[d] = out.get(d, 0) + 1
    else:
        for c in n['child']:
            doc_depths(c, d + 1, out)
    return out


ref = strip(root)
stats = {'subset': S, 'seed': SEED, 'leaf_parents': len(LPS), 'upper_nodes': sum(1 for n in reg if n.child and not is_lp(n)) - 1}
for name in ['cen', 'desc']:
    log = []
    t = place(root, np.arange(len(LPS)), VEC[name], f'g{name}', '', log)
    t['id'], t['desc'] = 'root', ''
    assert signature(t) == signature(ref), 'topology must equal A'
    pickle.dump(t, open(tree_path(S, f'g-{name}-nodesc'), 'wb'))
    stats[f'G-{name}'] = {'version': f'g-{name}', 'kmeans_calls': len(log), 'rounds_mean': float(np.mean(log)), 'rounds_max': int(max(log))}

# ---- checks and how far the placement moved from A ----
def walk_lp(t, d=0, out=None, top=None):
    out = [] if out is None else out
    if t.get('child') and all(not c.get('child') for c in t['child']):
        out.append((t, d, top))
    else:
        for i, c in enumerate(t.get('child') or []):
            walk_lp(c, d + 1, out, i if d == 0 else top)
    return out


A_lp = {tuple(sorted(l['id'] for l in n['child'])): (d, top, n) for n, d, top in walk_lp(ref)}
for name in ['cen', 'desc']:
    t = pickle.load(open(tree_path(S, f'g-{name}-nodesc'), 'rb'))
    G_lp = {tuple(sorted(l['id'] for l in n['child'])): (d, top, n) for n, d, top in walk_lp(t)}
    assert set(G_lp) == set(A_lp), 'leaf-parent groups must equal A'
    assert all(G_lp[g][2]['desc'] == A_lp[g][2]['desc'] for g in G_lp), "leaf-parent descriptions must be B's"
    # pairs of leaf-parents under the same depth-1 node in A that are still together in G
    keys = list(A_lp)
    a1 = np.array([A_lp[g][1] for g in keys]); g1 = np.array([G_lp[g][1] for g in keys])
    same_a = a1[:, None] == a1[None, :]; same_g = g1[:, None] == g1[None, :]
    iu = np.triu_indices(len(keys), 1)
    docs_d1 = lambda lp, k: np.bincount([lp[g][1] for g in keys for _ in g], minlength=22)
    stats[f'G-{name}'].update({
        'depth1_pairs_kept_together_share': float(same_g[iu][same_a[iu]].mean()),
        'leaf_parents_at_same_depth_as_in_A': float(np.mean([G_lp[g][0] == A_lp[g][0] for g in keys])),
        'doc_depth_hist_A': dict(sorted(doc_depths(ref).items())), 'doc_depth_hist_G': dict(sorted(doc_depths(t).items())),
        'docs_per_depth1_subtree_A': docs_d1(A_lp, 22).tolist(), 'docs_per_depth1_subtree_G': docs_d1(G_lp, 22).tolist()})
stats['checks'] = 'topology above the documents (every upper node\'s child count and depth; leaf-parent slots per depth) == A; leaf-parent groups == A; leaf-parent descriptions == B'
stats['cpu_sec'] = time.time() - t0
save_json(stats, f'{LT}/results/round4/build_round4_trees.json')
print(json.dumps({k: v for k, v in stats.items()}, indent=1, default=str)[:3000])
