"""Round 5 trees on theoremqa_theorems (CPU only; numpy seed 0).

H (h-nodesc, "fully cheap, A's shape"): A's exact topology above the documents (every upper node's child count and depth, the
  leaf-parent slots 64 / 1,876 / 222 at depths 2 / 3 / 4) AND A's document count in every subtree and every leaf-parent slot.
  Every grouping is made by top-down size-constrained k-means on the document vectors (Qwen3-Embedding-0.6B, Part 2,
  L2-normalised): at each internal node, its documents are split among its children so that child j receives exactly d_j
  documents, d_j = the number of documents under that child in A. This goes down to the leaf-parent groups: a leaf-parent
  slot's children are the d_j documents assigned to it. No LLM-made grouping is used anywhere. All internal descriptions are
  empty here; describe_tree.py (Figure 13, all heights) writes them.
R (r-nodesc, placebo): A's topology and A's 2,162 leaf-parent groups with B's leaf-parent descriptions; the leaf-parents are
  placed into A's leaf-parent slots by a uniformly random permutation (np.random.default_rng(0)), so every subtree has the same
  number of leaf-parents as in A and in G-cen. The 258 upper nodes are described with Figure 13 (describe_tree.py --keep_height1).

Size-constrained k-means (as round 4, with exact sizes): init sklearn KMeans(n_init=4, random_state=0) centroids, then alternate
  (a) exact-size assignment maximising total cosine and (b) centroid update, until labels stop changing (max 30 rounds).
  (a) is a transportation problem: for n <= 4000 it is solved as a linear assignment with child j's column repeated d_j times
  (scipy linear_sum_assignment); for larger n as a linear program (scipy linprog, HiGHS dual simplex), whose vertex solution is
  integral for integer sizes (asserted).
Checks (asserted): every document appears exactly once; topology above the documents == A; H: document count of every node == A's
  (DFS order); R: leaf-parent count of every node == G-cen's and == A's, leaf-parent groups == A's, leaf-parent descriptions == B's.
"""
import json
import pickle
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment, linprog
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
strip = lambda n: {'desc': n.desc, 'id': n.id, 'embs': getattr(n, 'embs', None), 'child': [strip(c) for c in n.child] if n.child else None}

A, regA, _, _ = load_tree(S, 'top-down', docs_df)
Bt, _, _, _ = load_tree(S, 'top-down-redesc', docs_df)   # A's structure + B's (4B) descriptions
is_lp = lambda n: bool(n.child) and all(not c.child for c in n.child)
assert not any(n.child and any(c.child for c in n.child) and any(not c.child for c in n.child) for n in regA), 'mixed node in A'


def leaves(n):
    return [n] if not n.child else [x for c in n.child for x in leaves(c)]


def lps(n):
    return [n] if is_lp(n) else [x for c in n.child for x in lps(c)]


# ---------- exact-size assignment ----------
def exact_assign(V, cent, sizes):
    n, k = len(V), len(sizes)
    sim = V @ cent.T
    if n <= 4000:
        cols = np.repeat(np.arange(k), sizes)
        r, c = linear_sum_assignment(-sim[:, cols])
        lab = np.empty(n, int); lab[r] = cols[c]
        return lab
    # transportation LP: x[i, j] >= 0, sum_j x[i, j] = 1, sum_i x[i, j] = sizes[j]; maximise sum sim * x
    idx = np.arange(n * k)
    A_rows = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx)), shape=(n, n * k))
    A_cols = sp.csr_matrix((np.ones(n * k), (np.tile(np.arange(k), n), idx)), shape=(k, n * k))
    res = linprog(-sim.ravel(), A_eq=sp.vstack([A_rows, A_cols]).tocsr(), b_eq=np.r_[np.ones(n), sizes],
                  bounds=(0, 1), method='highs-ds')
    assert res.status == 0, res.message
    x = res.x.reshape(n, k)
    assert np.all((x < 1e-6) | (x > 1 - 1e-6)), 'LP solution not integral'
    return x.argmax(1)


def constrained_kmeans(V, sizes, log):
    k = len(sizes)
    if k == 1:
        return np.zeros(len(V), int)
    cent = unit(KMeans(n_clusters=k, random_state=SEED, n_init=4).fit(V).cluster_centers_)
    lab = None
    for it in range(30):
        new = exact_assign(V, cent, np.asarray(sizes))
        if lab is not None and (new == lab).all():
            break
        lab = new
        cent = unit(np.stack([V[lab == j].mean(0) for j in range(k)]))
    assert (np.bincount(lab, minlength=k) == np.asarray(sizes)).all()
    log.append((len(V), k, it + 1))
    return lab


# ---------- H ----------
A_leaf = {get_node_id(l.id, docs_df): l for l in leaves(A)}
assert len(A_leaf) == len(leaves(A)) == len(doc_ids), 'A must hold every document exactly once'
DOC = np.array(sorted(A_leaf, key=lambda d: row[d]))          # document ids, row order of X
ndocs = lambda n: 1 if not n.child else sum(ndocs(c) for c in n.child)


def place_docs(tmpl, idx, path, log):
    """Rebuild internal template node `tmpl` holding documents idx (rows of X)."""
    if is_lp(tmpl):
        assert len(idx) == len(tmpl.child)
        kids = [strip(A_leaf[d]) for d in DOC[idx]]
    else:
        sizes = [ndocs(c) for c in tmpl.child]
        assert sum(sizes) == len(idx)
        lab = constrained_kmeans(X[idx], sizes, log)
        kids = [place_docs(c, idx[lab == j], f'{path}.{j}', log) for j, c in enumerate(tmpl.child)]
    return {'desc': '', 'id': f'h{path}', 'embs': None, 'child': kids}


# ---------- R ----------
LPS = lps(Bt)


def place_random(tmpl, it):
    if is_lp(tmpl):
        return strip(LPS[next(it)])
    return {'desc': '', 'id': None, 'embs': None, 'child': [place_random(c, it) for c in tmpl.child]}


def set_ids(t, tag, path=''):
    if t.get('child') and not all(not c.get('child') for c in t['child']):
        t['id'] = f'{tag}{path}'
        for j, c in enumerate(t['child']):
            set_ids(c, tag, f'{path}.{j}')


# ---------- checks ----------
def signature(n):  # child counts in DFS order, every leaf-parent slot marked 'LP'
    if n.get('child') and all(not c.get('child') for c in n['child']):
        return ['LP']
    return [len(n['child'])] + [x for c in n['child'] for x in signature(c)]


def counts(n, kind):  # per internal node (DFS order): number of documents or of leaf-parents below it
    if n.get('child') and all(not c.get('child') for c in n['child']):
        return [len(n['child']) if kind == 'docs' else 1]
    sub = [counts(c, kind) for c in n['child']]
    return [sum(s[0] for s in sub)] + [x for s in sub for x in s]


def doc_list(n):
    return [n['id']] if not n.get('child') else [x for c in n['child'] for x in doc_list(c)]


def lp_groups(t):
    out = []
    def walk(n, d):
        if n.get('child') and all(not c.get('child') for c in n['child']):
            out.append((tuple(sorted(c['id'] for c in n['child'])), n['desc'], d))
        else:
            for c in n.get('child') or []:
                walk(c, d + 1)
    walk(t, 0)
    return out


def doc_depths(n, d=0, out=None):
    out = {} if out is None else out
    if not n.get('child'):
        out[d] = out.get(d, 0) + 1
    else:
        for c in n['child']:
            doc_depths(c, d + 1, out)
    return out


ref = strip(A)
refB = strip(Bt)
stats = {'subset': S, 'seed': SEED, 'documents': len(DOC), 'leaf_parents': len(LPS)}

log = []
tH = place_docs(A, np.arange(len(DOC)), '', log)
tH['id'], tH['desc'] = 'root', ''
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(LPS))
tR = place_random(Bt, iter(perm))
set_ids(tR, 'r'); tR['id'], tR['desc'] = 'root', ''
gcen = pickle.load(open(tree_path(S, 'g-cen-nodesc'), 'rb'))

ref_docs = sorted(doc_list(ref))
for name, t in [('H', tH), ('R', tR)]:
    d = doc_list(t)
    assert len(d) == len(set(d)) == len(ref_docs) and sorted(d) == ref_docs, f'{name}: every document exactly once'
    assert signature(t) == signature(ref), f'{name}: topology must equal A'
assert counts(tH, 'docs') == counts(ref, 'docs'), 'H: document count of every node must equal A'
assert counts(tR, 'lps') == counts(gcen, 'lps') == counts(ref, 'lps'), 'R: leaf-parent count of every node must equal G-cen / A'
gB = {g: desc for g, desc, _ in lp_groups(refB)}
gR = lp_groups(tR)
assert {g for g, _, _ in gR} == set(gB), 'R: leaf-parent groups must equal A'
assert all(desc == gB[g] for g, desc, _ in gR), "R: leaf-parent descriptions must be B's"

pickle.dump(tH, open(tree_path(S, 'h-nodesc'), 'wb'))
pickle.dump(tR, open(tree_path(S, 'r-nodesc'), 'wb'))

# how far each tree is from A
A_groups = {g for g, _, _ in lp_groups(ref)}
H_groups = [g for g, _, _ in lp_groups(tH)]
A_doc2g = {d: i for i, (g, _, _) in enumerate(lp_groups(ref)) for d in g}
H_doc2g = {d: i for i, g in enumerate(H_groups) for d in g}
keys = ref_docs
a = np.array([A_doc2g[d] for d in keys]); h = np.array([H_doc2g[d] for d in keys])
# share of document pairs sharing a leaf-parent in A that still share one in H (exact, via group contingency counts)
from collections import Counter
pairs = lambda c: sum(v * (v - 1) // 2 for v in c.values())
kept = pairs(Counter(zip(a, h))) / pairs(Counter(a))


def top_of(t):
    out = {}
    for i, c in enumerate(t['child']):
        for d in doc_list(c):
            out[d] = i
    return out


def depth1_pairs_kept(t):
    ta, tt = top_of(ref), top_of(t)
    xa = np.array([ta[d] for d in keys]); xt = np.array([tt[d] for d in keys])
    return pairs(Counter(zip(xa, xt))) / pairs(Counter(xa))


R_lp_depth = {g: dd for g, _, dd in gR}
A_lp_depth = {g: dd for g, _, dd in lp_groups(ref)}
stats['H'] = {'version': 'h', 'kmeans_calls': len(log), 'kmeans_rounds_mean': float(np.mean([r for _, _, r in log])),
              'kmeans_rounds_max': int(max(r for _, _, r in log)), 'largest_split_n_k': list(max(log)[:2]),
              'leaf_parent_groups_identical_to_A': int(sum(g in A_groups for g in H_groups)),
              'doc_pairs_sharing_leaf_parent_in_A_kept_in_H': float(kept),
              'doc_pairs_sharing_depth1_subtree_in_A_kept': float(depth1_pairs_kept(tH)),
              'doc_depth_hist': dict(sorted(doc_depths(tH).items()))}
stats['R'] = {'version': 'r', 'permutation_seed': SEED,
              'doc_pairs_sharing_depth1_subtree_in_A_kept': float(depth1_pairs_kept(tR)),
              'leaf_parents_at_same_depth_as_in_A': float(np.mean([R_lp_depth[g] == A_lp_depth[g] for g in A_lp_depth])),
              'doc_depth_hist': dict(sorted(doc_depths(tR).items()))}
stats['G-cen_doc_pairs_sharing_depth1_subtree_in_A_kept'] = float(depth1_pairs_kept(gcen))
stats['A_doc_depth_hist'] = dict(sorted(doc_depths(ref).items()))
stats['checks'] = ('every document exactly once (H, R); topology above the documents == A (H, R); H: document count of every '
                   'internal node == A; R: leaf-parent count of every internal node == G-cen == A; R: leaf-parent groups == A, '
                   "leaf-parent descriptions == B's")
stats['cpu_sec'] = time.time() - t0
save_json(stats, f'{LT}/results/round5/build_round5_trees.json')
print(json.dumps(stats, indent=1, default=str))
