"""Part 2a: embed docs, queries and node descriptions with Qwen/Qwen3-Embedding-0.6B; build node vectors.

Outputs in data/emb/<subset>/ (all L2-normalised):
  docs.npy (fp16, docs_df order), doc_ids.json, queries.npy (fp32, examples_df order)
  nodevec-<tree>-desc.npy      internal nodes: embedding of node.desc; leaves: doc embedding
  nodevec-<tree>-centroid.npy  internal nodes: normalised mean of leaf vectors under it; leaves: doc embedding
Rows are aligned with LATTICE's node registry (registry_idx). Leaves whose id doesn't map to a
corpus doc fall back to the embedding of leaf.desc. The placebo tree gets centroid vectors only.
Pooling: last token (left padding), as in the model card. Query format follows the model card:
  'Instruct: {task}\nQuery:{query}'
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import LT, TREES, load_bright, load_tree, save_json
from utils import get_node_id

MODEL = 'Qwen/Qwen3-Embedding-0.6B'
TASKS = {
    'biology': 'Given a biology post, retrieve relevant passages that help answer the post',
    'robotics': 'Given a robotics post, retrieve relevant passages that help answer the post',
    'theoremqa_theorems': 'Given a Math problem, retrieve relevant theorems that help answer the problem',
}


class Embedder:
    def __init__(self, device, max_len):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
        self.model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).to(device).eval()
        self.device, self.max_len = device, max_len
        self.n_truncated = 0

    @torch.no_grad()
    def encode(self, texts, token_budget=32768, log_every=0):
        texts = [t[: self.max_len * 12] if t else ' ' for t in texts]  # cheap char cap before tokenising
        enc = self.tok(texts, truncation=False, add_special_tokens=True)['input_ids']
        self.n_truncated += sum(len(x) > self.max_len for x in enc)
        lens = np.array([min(len(x), self.max_len) for x in enc])
        order = np.argsort(-lens)
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        i, t0, done = 0, time.time(), 0
        while i < len(order):
            bs = max(1, token_budget // int(lens[order[i]]))
            idx = order[i:i + bs]
            batch = self.tok([texts[j] for j in idx], padding=True, truncation=True,
                             max_length=self.max_len, return_tensors='pt').to(self.device)
            h = self.model(**batch).last_hidden_state[:, -1]
            out[idx] = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
            i += bs; done += len(idx)
            if log_every and (done // log_every) != ((done - len(idx)) // log_every):
                el = time.time() - t0
                print(f'  {done}/{len(texts)} in {el:.0f}s (longest-first; ETA upper bound {el / done * (len(texts) - done):.0f}s)', flush=True)
        return out


def node_vectors(node_registry, leaf_vec_fn, desc_vecs=None):
    vec = [None] * len(node_registry)
    sums = {}

    def post(node):  # returns (sum of leaf vectors, count)
        if len(node.child) == 0:
            v = leaf_vec_fn(node); vec[node.registry_idx] = v
            return v.astype(np.float64), 1
        s, c = None, 0
        for ch in node.child:
            cs, cc = post(ch)
            s = cs if s is None else s + cs; c += cc
        sums[node.registry_idx] = s / c
        return s, c

    post(node_registry[0])
    cen = np.stack([vec[i] if vec[i] is not None else sums[i] for i in range(len(node_registry))]).astype(np.float32)
    cen /= np.linalg.norm(cen, axis=1, keepdims=True) + 1e-12
    out = {'centroid': cen.astype(np.float16)}
    if desc_vecs is not None:
        dv = cen.copy()
        for i, v in desc_vecs.items():
            dv[i] = v
        out['desc'] = dv.astype(np.float16)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--max_len', type=int, default=1024)
    ap.add_argument('--trees', nargs='*', help='only these trees (docs must already be embedded); info goes to embed_info-<trees>.json')
    a = ap.parse_args()
    od = f'{LT}/data/emb/{a.subset}'; os.makedirs(od, exist_ok=True)
    docs_df, examples_df = load_bright(a.subset)
    emb = Embedder(a.device, a.max_len)
    info = {'model': MODEL, 'max_len': a.max_len, 'task': TASKS[a.subset], 'device': a.device,
            'query_format': 'Instruct: {task}\\nQuery:{query}'}

    t0 = time.time()
    if not os.path.exists(f'{od}/docs.npy'):
        print(f'[{a.subset}] embedding {len(docs_df)} docs', flush=True)
        D = emb.encode(list(docs_df.content), log_every=5000)
        np.save(f'{od}/docs.npy', D.astype(np.float16))
        json.dump(list(docs_df.id), open(f'{od}/doc_ids.json', 'w'))
        info['docs_truncated'] = emb.n_truncated
    D = np.load(f'{od}/docs.npy').astype(np.float32)
    info['docs_sec'] = time.time() - t0

    Q = emb.encode([f'Instruct: {TASKS[a.subset]}\nQuery:{q}' for q in examples_df['query']])
    np.save(f'{od}/queries.npy', Q)
    row = {d: i for i, d in enumerate(docs_df.id)}

    for tree in a.trees or TREES[a.subset]:
        t1 = time.time()
        _, reg, leaves, _ = load_tree(a.subset, tree, docs_df)
        unmapped = [l for l, _ in leaves if row.get(get_node_id(l.id, docs_df)) is None]
        fallback = {}
        if unmapped:
            fv = emb.encode([l.desc for l in unmapped])
            fallback = {l.registry_idx: v for l, v in zip(unmapped, fv)}
        leaf_vec = lambda n: fallback[n.registry_idx] if n.registry_idx in fallback else D[row[get_node_id(n.id, docs_df)]]
        desc_vecs = None
        if tree != 'placebo':
            internal = [n for n in reg if len(n.child) > 0]
            V = emb.encode([n.desc for n in internal], log_every=2000)
            desc_vecs = {n.registry_idx: v for n, v in zip(internal, V)}
        for kind, M in node_vectors(reg, leaf_vec, desc_vecs).items():
            np.save(f'{od}/nodevec-{tree}-{kind}.npy', M)
        info[f'{tree}'] = {'num_nodes': len(reg), 'leaves_unmapped_fallback_to_desc': len(unmapped),
                           'internal_embedded': 0 if desc_vecs is None else len(desc_vecs), 'sec': time.time() - t1}
        print(f'[{a.subset}/{tree}] node vectors done: {info[tree]}', flush=True)
    info['total_sec'] = time.time() - t0
    save_json(info, f'{od}/embed_info.json' if not a.trees else f'{od}/embed_info-{"+".join(a.trees)}.json')


if __name__ == '__main__':
    main()
