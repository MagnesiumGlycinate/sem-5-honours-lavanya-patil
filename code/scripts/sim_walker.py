"""Run LATTICE's own best-first search (InferSample) with a non-LLM scorer.

The per-iteration loop mirrors run.py's retrieval_loop_step for one sample:
  inputs = sample.get_step_prompts(); scorer fills the LLM's JSON;
  post_process(...) -> sample.update(slates, response_jsons); compute_eval_metrics(k=10).
So slate sizes, calibration leaves, calibration fitting, beam choice and how leaves
enter the prediction set are LATTICE's code, not ours.

Scorers:
  oracle        100 if the slate node's subtree holds a (non-excluded) gold leaf, else 0
  emb-desc      100*clip(cos(q, desc-embedding), 0, 1)
  emb-centroid  100*clip(cos(q, mean of leaf embeddings under node), 0, 1)

Seeds: np.random.seed(42 + qi) and torch.manual_seed(42 + qi) per query (run.py seeds
np once with 42; we seed per query so results don't depend on worker scheduling).
"""
import argparse
import json
import logging
import multiprocessing as mp
import os
import time

import numpy as np

from common import LT, gold_paths_for, load_bright, load_tree, save_json

G = {}


def build_state(subset, tree, scorer, emb_dir):
    from hyperparams import HyperParams
    docs_df, examples_df = load_bright(subset)
    root, node_registry, all_leaf_nodes, doc_id_to_path = load_tree(subset, tree, docs_df)
    G.update(subset=subset, tree=tree, scorer=scorer, root=root, node_registry=node_registry,
             examples_df=examples_df, doc_id_to_path=doc_id_to_path,
             path_to_idx={tuple(n.path): n.registry_idx for n in node_registry},
             hp=HyperParams.from_args(f'--subset {subset} --tree_version {tree}'))
    if scorer.startswith('emb-'):
        kind = scorer.split('-', 1)[1]
        G['node_vecs'] = np.load(f'{emb_dir}/nodevec-{tree}-{kind}.npy', mmap_mode='r')
        G['qvecs'] = np.load(f'{emb_dir}/queries.npy')
        assert G['node_vecs'].shape[0] == len(node_registry), (G['node_vecs'].shape, len(node_registry))


def make_response(scores):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return json.dumps({'reasoning': '', 'ranking': order,
                       'relevance_scores': [[i, round(float(s), 2)] for i, s in enumerate(scores)]})


def walk_one(args):
    qi, num_iters = args
    import torch
    from tree_objects import InferSample
    from utils import post_process
    torch.set_num_threads(1)
    np.random.seed(42 + qi)
    torch.manual_seed(42 + qi)
    logger = logging.getLogger('sim'); logger.setLevel(logging.ERROR)
    ex = G['examples_df'].iloc[qi]
    gold_paths = gold_paths_for(ex, G['doc_id_to_path'])
    excluded = set(ex['excluded_ids'])
    sample = InferSample(G['root'], G['node_registry'], hp=G['hp'], logger=logger,
                         query=ex['query'][:G['hp'].MAX_QUERY_CHAR_LEN], gold_paths=gold_paths,
                         excluded_ids_set=excluded)
    assert not sample.prediction_tree.excluded

    if G['scorer'] == 'oracle':
        gold_idx = {G['path_to_idx'][tuple(p[:k])] for p in gold_paths for k in range(len(p) + 1)}
        score_fn = lambda slate: [100.0 if r in gold_idx else 0.0 for r in slate]
    else:
        nv, q = G['node_vecs'], G['qvecs'][qi]
        score_fn = lambda slate: list(100.0 * np.clip(np.asarray(nv[list(slate)]) @ q, 0.0, 1.0))

    per_iter, t0 = [], time.time()
    gold_set = {tuple(p) for p in gold_paths}
    for _ in range(num_iters):
        inputs = sample.get_step_prompts()
        _, slates = list(zip(*inputs))
        response_jsons = [post_process(make_response(score_fn(s)), return_json=True) for s in slates]
        sample.update(slates, response_jsons)
        m = sample.compute_eval_metrics(k=10)
        m['gold_found'] = len(gold_set & {tuple(x.path) for x, _ in sample.get_top_predictions()})
        per_iter.append(m)
    return {'qi': qi, 'n_gold': len(ex['gold_ids']), 'n_gold_mapped': len(gold_paths),
            'per_iter': per_iter, 'sec': time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', required=True)
    ap.add_argument('--tree', required=True)
    ap.add_argument('--scorer', required=True, choices=['oracle', 'emb-desc', 'emb-centroid'])
    ap.add_argument('--num_iters', type=int, default=20)
    ap.add_argument('--num_queries', type=int, default=None)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    build_state(a.subset, a.tree, a.scorer, f'{LT}/data/emb/{a.subset}')
    n = len(G['examples_df']) if a.num_queries is None else min(a.num_queries, len(G['examples_df']))
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = pool.map(walk_one, [(qi, a.num_iters) for qi in range(n)], chunksize=1)
    summary = {}
    for it in range(a.num_iters):
        rows = [r['per_iter'][it] for r in res]
        summary[it + 1] = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
        summary[it + 1]['gold_found_micro'] = sum(x['gold_found'] for x in rows) / max(1, sum(r['n_gold_mapped'] for r in res))
        summary[it + 1]['gold_found_micro_all_gold'] = sum(x['gold_found'] for x in rows) / max(1, sum(r['n_gold'] for r in res))
    save_json({'subset': a.subset, 'tree': a.tree, 'scorer': a.scorer, 'num_queries': n,
               'num_iters': a.num_iters, 'wall_sec': time.time() - t0, 'seeds': 'np/torch 42+qi',
               'hp': {k: v for k, v in vars(G['hp']).items()},
               'summary_by_iter': summary, 'per_query': res}, a.out)
    last = summary[a.num_iters]
    print(f"{a.subset} {a.tree} {a.scorer} N={a.num_iters} q={n}: " +
          ' '.join(f'{k}={v:.2f}' for k, v in last.items()) + f" wall={time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
