"""Token cost of writing internal-node descriptions bottom-up for trees shaped like the released ones:
for every internal node, input = its children's desc texts, output = its own desc. Counted with the Qwen3.5-4B tokenizer.
Used only to estimate build costs in NEXT.md (the numbers are measured token counts; times derived from them are estimates)."""
import sys

import numpy as np
from transformers import AutoTokenizer

from common import load_bright, load_tree, save_json, LT

REV = open(f'{LT}/versions/qwen3.5-4b_revision.txt').read().strip()
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-4B', revision=REV)
out = {}
for s, t in [('theoremqa_theorems', 'top-down'), ('biology', 'hybrid'), ('biology', 'bottom-up'), ('robotics', 'hybrid')]:
    docs_df, _ = load_bright(s)
    root, reg, leaves, _ = load_tree(s, t, docs_df)
    ntok = lambda x: len(tok(x or '', add_special_tokens=False)['input_ids'])
    desc_tok = {id(n): ntok(n.desc) for n in reg}
    internal = [n for n in reg if getattr(n, 'child', None)]
    inp = np.array([sum(desc_tok[id(c)] for c in n.child) for n in internal])
    outp = np.array([desc_tok[id(n)] for n in internal])
    leaf_parent = np.array([all(not getattr(c, 'child', None) for c in n.child) for n in internal])
    out[f'{s}/{t}'] = {'docs': len(leaves), 'internal': len(internal), 'leaf_parent_internal': int(leaf_parent.sum()),
                       'input_tokens_total': int(inp.sum()), 'output_tokens_total': int(outp.sum()),
                       'input_tokens_leaf_parent': int(inp[leaf_parent].sum()),
                       'input_tokens_per_node_median': float(np.median(inp)), 'input_tokens_per_node_max': int(inp.max()),
                       'output_tokens_per_node_mean': float(outp.mean()),
                       'leaf_tokens_mean': float(np.mean([desc_tok[id(l)] for l, _ in leaves]))}
    print(s, t, out[f'{s}/{t}'])
save_json(out, f'{LT}/results/part1/summary_token_cost.json')
