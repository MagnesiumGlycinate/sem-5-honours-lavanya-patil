"""Part 2 baselines: flat dense (same Qwen3-Embedding-0.6B vectors) and BM25 (Pyserini run file),
scored with LATTICE's utils.compute_ndcg / compute_recall on doc ids. excluded_ids are removed before scoring."""
import argparse
import json

import numpy as np

from common import LT, load_bright, save_json
from utils import compute_ndcg, compute_recall


def score(runs, examples_df, first_n=None):
    n = len(runs) if first_n is None else min(first_n, len(runs))
    nd = [compute_ndcg(runs[i][:10], list(examples_df.iloc[i]['gold_ids']), k=10) * 100 for i in range(n)]
    rc = [compute_recall(runs[i][:100], list(examples_df.iloc[i]['gold_ids']), k=100) * 100 for i in range(n)]
    return {'num_queries': n, 'nDCG@10': float(np.mean(nd)), 'Recall@100': float(np.mean(rc)),
            'per_query_ndcg10': nd, 'per_query_recall100': rc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', required=True)
    a = ap.parse_args()
    docs_df, ex = load_bright(a.subset)
    od = f'{LT}/data/emb/{a.subset}'
    D = np.load(f'{od}/docs.npy').astype(np.float32)
    Q = np.load(f'{od}/queries.npy')
    ids = np.array(json.load(open(f'{od}/doc_ids.json')))
    assert list(ids) == list(docs_df.id)
    S = Q @ D.T
    dense = []
    for i in range(len(ex)):
        excl = set(x for x in ex.iloc[i]['excluded_ids'] if x != 'N/A')
        top = np.argsort(-S[i])[:1000 + len(excl)]
        dense.append([d for d in ids[top] if d not in excl][:1000])
    bm25 = json.load(open(f'{LT}/results/part2/bm25_run_{a.subset}.json'))['runs']
    out = {'subset': a.subset}
    for name, runs in [('flat_dense', dense), ('bm25', bm25)]:
        out[name] = {'all': score(runs, ex), 'first50': score(runs, ex, 50)}
        print(f"{a.subset} {name}: nDCG@10={out[name]['all']['nDCG@10']:.2f} R@100={out[name]['all']['Recall@100']:.2f} "
              f"(first50: {out[name]['first50']['nDCG@10']:.2f} / {out[name]['first50']['Recall@100']:.2f})")
    save_json(out, f'{LT}/results/part2/baselines_{a.subset}.json')


if __name__ == '__main__':
    main()
