"""Round 6 (biology replication of rounds 4-5) trees, CPU only, numpy seed 0. Reference: the released biology `hybrid` tree (HY).

All four trees keep HY's 2,055 leaf-parent groups (same documents, same leaf objects) and HY's released leaf-parent descriptions.
Only the upper levels change; their descriptions are left empty and written with Figure 13 by describe_tree.py --keep_height1
(Qwen3.5-4B), so the four trees share one description author for the upper nodes and differ only in structure:
  hy-b    (B-bio)    : HY's own topology and placement. Reference for the other three (the biology analogue of B).
  hy-gcen (G-cen-bio): HY's topology node for node; leaf-parents placed top-down by size-constrained k-means on their document
                       centroids, child j receiving exactly as many leaf-parents as HY has slots under it (round-4 G-cen recipe:
                       KMeans(n_init=4, random_state=0) init, exact-size linear assignment, max 50 rounds).
  hy-r    (R-bio)    : HY's topology; leaf-parents placed into HY's slots by np.random.default_rng(0).permutation, DFS order
                       (round-5 R recipe). Leaf-parent count of every node == G-cen-bio's == HY's.
  hy-f    (F-bio)    : regular shape (round-3 F recipe): DEPTH1 / DEPTH2 = HY's node counts at depths 1 / 2 (16 / 280), then one level of
                       DEPTH3 = round(sqrt(DEPTH2 * #leaf-parents)) nodes, every leaf-parent at depth 4; hierarchical k-means on the
                       leaf-parent centroids with capacity-constrained assignment (at most CAP = HY's largest branching children per node).
                       Deviation from round-3 F: F's leaf-parents were re-described; here they keep HY's descriptions, as in the other three.
Vectors: Qwen3-Embedding-0.6B document vectors from Part 2 (data/emb/biology/docs.npy), L2-normalised; a leaf-parent's vector is
the normalised mean of its documents' vectors.
Checks (asserted): every document exactly once per tree; leaf-parent groups == HY's; leaf-parent descriptions == HY's;
hy-b / hy-gcen / hy-r: topology above the documents == HY (child counts in DFS order, leaf-parent slots marked) and leaf-parent
count of every internal node == HY's; hy-b: every upper description empty, otherwise identical to HY; hy-f: every leaf-parent at depth 4.
"""
import json
import math
import pickle
import time
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from common import LT, load_bright, load_tree, save_json, tree_path
from utils import get_node_id

S, SEED = 'biology', 0
t0 = time.time()
docs_df, _ = load_bright(S)
doc_ids = json.load(open(f'{LT}/data/emb/{S}/doc_ids.json'))
row = {d: i for i, d in enumerate(doc_ids)}
X = np.load(f'{LT}/data/emb/{S}/docs.npy').astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
strip = lambda n: {'desc': n.desc, 'id': n.id, 'embs': getattr(n, 'embs', None), 'child': [strip(c) for c in n.child] if n.child else None}

HY, regHY, _, _ = load_tree(S, 'hybrid', docs_df)
is_lp = lambda n: bool(n.child) and all(not c.child for c in n.child)
assert not any(n.child and any(c.child for c in n.child) and any(not c.child for c in n.child) for n in regHY), 'mixed node in HY'


def lps(n):
    return [n] if is_lp(n) else [x for c in n.child for x in lps(c)]


LPS = lps(HY)
slots = lambda n: 1 if is_lp(n) else sum(slots(c) for c in n.child)
leaf_row = lambda l: row[get_node_id(l.id, docs_df)]
CEN = unit(np.stack([X[[leaf_row(l) for l in lp.child]].mean(0) for lp in LPS]))
CAP = max(len(n.child) for n in regHY if n.child)


# ---------- B-bio: HY with every upper description emptied ----------
def blank_upper(n):
    if not n.get('child') or all(not c.get('child') for c in n['child']):
        return n
    n['desc'] = ''
    for c in n['child']:
        blank_upper(c)
    return n


# ---------- G-cen-bio (round-4 recipe) ----------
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
    assert (np.bincount(lab, minlength=k) == np.asarray(sizes)).all()
    log.append((len(V), k, it + 1))
    return lab


def place(tmpl, idx, path, log):
    if is_lp(tmpl):
        assert len(idx) == 1
        return strip(LPS[idx[0]])
    sizes = [slots(c) for c in tmpl.child]
    assert sum(sizes) == len(idx)
    lab = constrained_kmeans(CEN[idx], sizes, log)
    return {'desc': '', 'id': f'hyg{path}', 'embs': None,
            'child': [place(c, idx[lab == j], f'{path}.{j}', log) for j, c in enumerate(tmpl.child)]}


# ---------- R-bio (round-5 recipe) ----------
def place_random(tmpl, it, path=''):
    if is_lp(tmpl):
        return strip(LPS[next(it)])
    return {'desc': '', 'id': f'hyr{path}', 'embs': None, 'child': [place_random(c, it, f'{path}.{j}') for j, c in enumerate(tmpl.child)]}


# ---------- F-bio (round-3 F recipe) ----------
def kmeans_cap(V, k, cap):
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
    for j in np.where(load == 0)[0]:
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


depth_count = Counter()
def _walk(n, d=0):
    if n.child:
        depth_count[d] += 1
        for c in n.child:
            _walk(c, d + 1)
_walk(HY)
DEPTH1, DEPTH2 = depth_count[1], depth_count[2]
DEPTH3 = round(math.sqrt(DEPTH2 * len(LPS)))


def build_upper(tag='hyf'):
    idx = np.arange(len(LPS))
    lab1 = kmeans_cap(CEN, DEPTH1, cap=len(LPS))  # no capacity at the top (as round 3)
    g1 = [idx[lab1 == j] for j in range(DEPTH1)]
    k2 = allocate([len(g) for g in g1], DEPTH2, 2)
    g2 = [[g[lab == j] for j in range(k)] for g, k in zip(g1, k2) for lab in [kmeans_cap(CEN[g], k, cap=len(g))]]
    flat2 = [g for gs in g2 for g in gs]
    k3 = allocate([len(g) for g in flat2], DEPTH3, 1)
    g3 = [[g[lab == j] for j in range(k)] for g, k in zip(flat2, k3) for lab in [kmeans_cap(CEN[g], k, cap=CAP)]]
    node = lambda nid, child: {'desc': '', 'id': nid, 'embs': None, 'child': child}
    root, it3 = node('root', []), iter(g3)
    for a, gs in enumerate(g2):
        d1 = node(f'{tag}{a}', [])
        for b, _ in enumerate(gs):
            d2 = node(f'{tag}{a}.{b}', [])
            for c, g in enumerate(next(it3)):
                d2['child'].append(node(f'{tag}{a}.{b}.{c}', [strip(LPS[i]) for i in g]))
            d1['child'].append(d2)
        root['child'].append(d1)
    return root


# ---------- checks ----------
def signature(n):
    if n.get('child') and all(not c.get('child') for c in n['child']):
        return ['LP']
    return [len(n['child'])] + [x for c in n['child'] for x in signature(c)]


def counts_lps(n):
    if n.get('child') and all(not c.get('child') for c in n['child']):
        return [1]
    sub = [counts_lps(c) for c in n['child']]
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


def upper_descs(n):
    if not n.get('child') or all(not c.get('child') for c in n['child']):
        return []
    return [n['desc']] + [x for c in n['child'] for x in upper_descs(c)]


def max_branching(n):
    return 0 if not n.get('child') else max([len(n['child'])] + [max_branching(c) for c in n['child']])


ref = strip(HY)
pairs = lambda c: sum(v * (v - 1) // 2 for v in c.values())
ref_docs = sorted(doc_list(ref))


def top_of(t):
    return {d: i for i, c in enumerate(t['child']) for d in doc_list(c)}


def depth1_pairs_kept(t):
    ta, tt = top_of(ref), top_of(t)
    xa = np.array([ta[d] for d in ref_docs]); xt = np.array([tt[d] for d in ref_docs])
    return pairs(Counter(zip(xa, xt))) / pairs(Counter(xa))


stats = {'subset': S, 'seed': SEED, 'reference': 'hybrid (released)', 'documents': len(ref_docs), 'leaf_parents': len(LPS),
         'upper_nodes_HY': sum(1 for n in regHY if n.child and not is_lp(n)), 'cap_children_F': CAP,
         'F_depths': {'depth1': DEPTH1, 'depth2': DEPTH2, 'depth3': DEPTH3}}
trees = {}
trees['B-bio'] = blank_upper(strip(HY))
trees['B-bio']['id'] = 'root'
log = []
trees['G-cen-bio'] = place(HY, np.arange(len(LPS)), '', log)
trees['G-cen-bio']['id'], trees['G-cen-bio']['desc'] = 'root', ''
perm = np.random.default_rng(SEED).permutation(len(LPS))
trees['R-bio'] = place_random(HY, iter(perm))
trees['R-bio']['id'], trees['R-bio']['desc'] = 'root', ''
trees['F-bio'] = build_upper()

gHY = {g: desc for g, desc, _ in lp_groups(ref)}
lpd_HY = {g: d for g, _, d in lp_groups(ref)}
for name, t in trees.items():
    d = doc_list(t)
    assert len(d) == len(set(d)) == len(ref_docs) and sorted(d) == ref_docs, f'{name}: every document exactly once'
    g = lp_groups(t)
    assert {x for x, _, _ in g} == set(gHY), f'{name}: leaf-parent groups must equal HY'
    assert all(desc == gHY[x] for x, desc, _ in g), f"{name}: leaf-parent descriptions must be HY's"
    assert all(x == '' for x in upper_descs(t)), f'{name}: upper descriptions must be empty'
    if name != 'F-bio':
        assert signature(t) == signature(ref), f'{name}: topology must equal HY'
        assert counts_lps(t) == counts_lps(ref), f'{name}: leaf-parent count of every node must equal HY'
    else:
        assert {dd for _, _, dd in g} == {4}, 'F-bio: every leaf-parent at depth 4'
    s = {'leaf_parents_at_same_depth_as_in_HY': float(np.mean([dd == lpd_HY[x] for x, _, dd in g])),
         'doc_pairs_sharing_depth1_subtree_in_HY_kept': float(depth1_pairs_kept(t)),
         'doc_depth_hist': dict(sorted(doc_depths(t).items())), 'upper_nodes': len(upper_descs(t)),
         'max_branching': max_branching(t)}
    stats[name] = s
# B-bio is HY with the upper descriptions removed: same ids, leaf descriptions, structure
assert json.dumps(signature(trees['B-bio'])) == json.dumps(signature(ref)) and doc_list(trees['B-bio']) == doc_list(ref)
stats['G-cen-bio'].update({'kmeans_calls': len(log), 'kmeans_rounds_mean': float(np.mean([r for _, _, r in log])),
                           'kmeans_rounds_max': int(max(r for _, _, r in log)),
                           'kmeans_calls_at_round_cap_50': int(sum(r == 50 for _, _, r in log)),
                           'kmeans_cap_hits_n_k': [[n, k] for n, k, r in log if r == 50]})
stats['R-bio']['permutation'] = 'np.random.default_rng(0).permutation(2055), slots filled in DFS order'
stats['HY_doc_depth_hist'] = dict(sorted(doc_depths(ref).items()))
VERS = {'B-bio': 'hy-b', 'G-cen-bio': 'hy-gcen', 'R-bio': 'hy-r', 'F-bio': 'hy-f'}
for name, t in trees.items():
    pickle.dump(t, open(tree_path(S, f'{VERS[name]}-nodesc'), 'wb'))
    stats[name]['version'] = VERS[name]
stats['checks'] = ('every document exactly once; leaf-parent groups == HY; leaf-parent descriptions == HY (released); upper '
                   'descriptions empty (written later with Figure 13); B-bio / G-cen-bio / R-bio: topology above the documents == HY '
                   'and leaf-parent count of every node == HY; F-bio: every leaf-parent at depth 4')
stats['cpu_sec'] = time.time() - t0
save_json(stats, f'{LT}/results/round6/build_round6_bio_trees.json')
print(json.dumps(stats, indent=1, default=str))
