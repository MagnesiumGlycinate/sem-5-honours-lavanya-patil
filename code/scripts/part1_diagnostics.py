"""Part 1: shape, gold dispersion and structural bounds for each tree (CPU, no LLM).

Also builds the placebo tree: same shape as PLACEBO_SOURCE[subset], leaves permuted across
leaf slots with np.random.default_rng(PLACEBO_SEED). The oracle ceiling is run separately
with sim_walker.py --scorer oracle.
"""
import argparse
import math
import os
import pickle
from collections import Counter

import numpy as np

from common import (LT, PLACEBO_SEED, PLACEBO_SOURCE, TREES, SemanticNode, gold_paths_for, load_bright,
                    load_tree, safe_pickle_load, save_json, tree_path)
from utils import get_node_id


def shape_signature(node, depth=0, out=None):
    out = [] if out is None else out
    out.append((depth, len(node.child)))
    for c in node.child:
        shape_signature(c, depth + 1, out)
    return out


def build_placebo(subset):
    src = safe_pickle_load(tree_path(subset, PLACEBO_SOURCE[subset]))
    root = SemanticNode().load_dict(src) if isinstance(src, dict) else src
    slots, leaves = [], []

    def collect(node):
        for i, c in enumerate(node.child):
            if len(c.child) == 0:
                slots.append((node, i)); leaves.append(c)
            else:
                collect(c)
    collect(root)
    sig_before = shape_signature(root)
    perm = np.random.default_rng(PLACEBO_SEED).permutation(len(leaves))
    for (parent, i), j in zip(slots, perm):
        parent.child[i] = leaves[j]
    assert shape_signature(root) == sig_before
    with open(tree_path(subset, 'placebo'), 'wb') as f:
        pickle.dump(root.to_dict(), f)
    return {'source': PLACEBO_SOURCE[subset], 'seed': PLACEBO_SEED, 'num_leaves_shuffled': len(leaves),
            'fraction_leaves_moved': float(np.mean(perm != np.arange(len(perm))))}


def describe(xs):
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return {}
    return {'n': int(xs.size), 'mean': float(xs.mean()), 'median': float(np.median(xs)),
            'min': float(xs.min()), 'max': float(xs.max()), 'p10': float(np.percentile(xs, 10)),
            'p90': float(np.percentile(xs, 90))}


def tree_stats(root, node_registry, all_leaf_nodes, docs_df):
    internal = [n for n in node_registry if len(n.child) > 0]
    by_depth = {}
    for n in internal:
        d = len(n.path)
        by_depth.setdefault(d, {'branching': [], 'leaves_under': []})
        by_depth[d]['branching'].append(len(n.child))
        by_depth[d]['leaves_under'].append(n.num_leaves)
    leaf_depths = [len(p) for _, p in all_leaf_nodes]
    mixed = sum(1 for n in internal if 0 < sum(len(c.child) == 0 for c in n.child) < len(n.child))
    leaf_parents = sum(1 for n in internal if all(len(c.child) == 0 for c in n.child))

    # Leaf <-> document checks.
    content = dict(zip(docs_df.id, docs_df.content))
    leaf_ids = [get_node_id(l.id, docs_df) for l, _ in all_leaf_nodes]
    id_counts = Counter(leaf_ids)
    leaf_set = set(leaf_ids)
    desc_eq = sum(1 for (l, _), i in zip(all_leaf_nodes, leaf_ids) if i in content and l.desc == content[i])
    desc_prefix = sum(1 for (l, _), i in zip(all_leaf_nodes, leaf_ids)
                      if i in content and l.desc and content[i].startswith(l.desc[:200]))
    embs = [n.embs for n in node_registry if getattr(n, 'embs', None) is not None]
    emb_info = {'nodes_with_embs': len(embs)}
    if embs:
        e0 = np.asarray(embs[0])
        emb_info.update(shape=list(e0.shape), dtype=str(e0.dtype),
                        norm_mean=float(np.mean([np.linalg.norm(np.asarray(e)) for e in embs[:2000]])),
                        leaf_nodes_with_embs=sum(1 for l, _ in all_leaf_nodes if getattr(l, 'embs', None) is not None))
    extra_keys = Counter(k for n in node_registry[:5000] for k in n.__dict__ if k not in ('desc', 'id', 'embs', 'child', 'path', 'num_leaves', 'registry_idx'))
    return {
        'num_nodes': len(node_registry), 'num_internal': len(internal), 'num_leaves': len(all_leaf_nodes),
        'max_depth': int(max(leaf_depths)), 'leaf_depth_hist': dict(sorted(Counter(leaf_depths).items())),
        'root_branching': len(root.child),
        'by_depth': {d: {'num_nodes': len(v['branching']), 'branching': describe(v['branching']),
                         'leaves_under': describe(v['leaves_under'])} for d, v in sorted(by_depth.items())},
        'branching_all_internal': describe([len(n.child) for n in internal]),
        'leaf_parent_nodes': leaf_parents, 'mixed_child_nodes': mixed,
        'leaf_id_types': dict(Counter(type(l.id).__name__ for l, _ in all_leaf_nodes)),
        'leaves_unmapped_id': sum(1 for i in leaf_ids if i is None),
        'leaves_not_in_corpus': sum(1 for i in leaf_set if i not in content),
        'duplicate_doc_ids': sum(c - 1 for c in id_counts.values() if c > 1),
        'docs_without_leaf': int(sum(1 for i in docs_df.id if i not in leaf_set)),
        'corpus_size': len(docs_df),
        'leaf_desc_equals_content': desc_eq, 'leaf_desc_prefix_of_content': desc_prefix,
        'leaf_desc_len_chars': describe([len(l.desc or '') for l, _ in all_leaf_nodes]),
        'internal_desc_len_chars': describe([len(n.desc or '') for n in internal]),
        'embs': emb_info, 'extra_node_keys': dict(extra_keys),
        'example_leaf_ids': [str(l.id)[:80] for l, _ in all_leaf_nodes[:3]],
    }


def gold_stats(examples_df, doc_id_to_path, B=2):
    rows = []
    for qi in range(len(examples_df)):
        ex = examples_df.iloc[qi]
        gp = gold_paths_for(ex, doc_id_to_path)
        r = {'qi': qi, 'n_gold': len(ex['gold_ids']), 'n_mapped': len(gp)}
        if gp:
            r['d1_subtrees'] = len({tuple(p[:1]) for p in gp})
            r['d2_subtrees'] = len({tuple(p[:2]) for p in gp})
            lca = 0
            while all(len(p) > lca for p in gp) and len({p[lca] for p in gp}) == 1:
                lca += 1
            r['lca_depth'] = lca
            # Internal nodes on the union of root->gold paths = expansions needed to put every gold leaf in Pred.
            E = len({tuple(p[:k]) for p in gp for k in range(len(p))})
            r['min_expansions'] = E
            # Iter 1 expands only the root; then B per iteration; a child can't be expanded before its parent.
            r['min_iters'] = max(1 + math.ceil((E - 1) / B), max(len(p) for p in gp))
        rows.append(r)
    have = [r for r in rows if r['n_mapped'] > 0]
    summ = {
        'num_queries': len(rows), 'queries_with_mapped_gold': len(have),
        'gold_total': sum(r['n_gold'] for r in rows), 'gold_mapped': sum(r['n_mapped'] for r in rows),
        'gold_unmapped': sum(r['n_gold'] - r['n_mapped'] for r in rows),
        'n_gold_per_query': describe([r['n_gold'] for r in rows]),
    }
    for k in ['d1_subtrees', 'd2_subtrees', 'lca_depth', 'min_expansions', 'min_iters']:
        summ[k] = describe([r[k] for r in have])
    summ['share_queries_fully_reachable_lower_bound'] = {
        N: float(np.mean([r['min_iters'] <= N for r in have])) for N in [5, 10, 20, 40]}
    return summ, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', required=True)
    ap.add_argument('--trees', nargs='*', help='only these trees (no placebo rebuild); output diag_<subset>-<trees>.json')
    ap.add_argument('--round_dir', default='round2')
    a = ap.parse_args()
    docs_df, examples_df = load_bright(a.subset)
    out = {'subset': a.subset, 'placebo': None if a.trees else build_placebo(a.subset), 'trees': {}}
    for tree in a.trees or TREES[a.subset]:
        root, reg, leaves, d2p = load_tree(a.subset, tree, docs_df)
        ts = tree_stats(root, reg, leaves, docs_df)
        gs, rows = gold_stats(examples_df, d2p)
        out['trees'][tree] = {'shape': ts, 'gold': gs, 'per_query': rows}
        print(f"[{a.subset}/{tree}] nodes={ts['num_nodes']} leaves={ts['num_leaves']} depth={ts['max_depth']} "
              f"root_b={ts['root_branching']} b_med={ts['branching_all_internal']['median']} "
              f"unmapped_gold={gs['gold_unmapped']}/{gs['gold_total']} dup_ids={ts['duplicate_doc_ids']} "
              f"docs_wo_leaf={ts['docs_without_leaf']} d1_med={gs['d1_subtrees'].get('median')} "
              f"lca_med={gs['lca_depth'].get('median')} min_iters_med={gs['min_iters'].get('median')} "
              f"embs={ts['embs']}", flush=True)
    save_json(out, f'{LT}/results/part1/diag_{a.subset}.json' if not a.trees else f'{LT}/results/{a.round_dir}/diag_{a.subset}-{"+".join(a.trees)}.json')


if __name__ == '__main__':
    main()
