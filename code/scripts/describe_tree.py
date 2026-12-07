"""Rewrite every internal-node description of a tree bottom-up with the local LLM (our single vLLM server).

Nodes are processed by height (leaf-parents first), so each node is summarised from its children's *new* descriptions.
Each child text is cut to --item_tokens tokens (Qwen3.5 tokenizer) and listed with the repo's get_desc_str_from_list.
Prompts: 'fig13' = LATTICE paper Figure 13 (Appendix D) bottom-up summary prompt, decoded with its JSON schema enforced
(vLLM structured outputs); the node description is its "summary" field. 'short' = the approved 150-word fallback prompt.
Temperature 0. --pilot N describes N random internal nodes of the input tree (no tree written) to test reliability and cost.
"""
import argparse
import asyncio
import json
import pickle
import os
import time

import openai

import numpy as np
from openai import AsyncOpenAI
from transformers import AutoTokenizer

from common import LT, SemanticNode, safe_pickle_load, save_json, tree_path
from prompts import get_desc_str_from_list

# Figure 13 of arXiv 2510.13217v2 (Appendix D), verbatim; {{ }} are str.format escapes.
FIG13_PROMPT = '''You are an expert AI analyst and summarizer. Your mission is to create a highly informative and "discriminative signpost" for a navigating search agent. This signpost (a summary) must guide the agent to the correct cluster of nodes to answer a user's query.

You will follow a strict, step-by-step cognitive process. You must analyze the children nodes in a target parent node (the "Positive Set").

Prompt ID: {prompt_id} (ignore, this is just for watermarking purposes).

## INPUTS

### POSITIVE SET: Information about the target parent node to be summarized

{positive_set_descriptions}
---

## YOUR TASK & OUTPUT FORMAT

Your entire output must be a single, valid JSON object. Inside this JSON, you will follow the 3-step thinking process outlined below, populating each field as instructed.

### JSON Structure and Instructions:

{{
  "detailed_fingerprints": [
    // For EACH children node in the POSITIVE SET (target parent node), extract a structured object of its key, queryable facts.
    {{
      "one_line_summary": "...", // write a very information dense and very concise one-line summary for the information contained in this node
      "key_entities": ["..."], // List a very few key entities which is central to this node
      "genre_or_category": ["..."], // List a few key genre / categories this node can be classified into
      "name": "...", // Name the node
    }}
  ],
  "common_theme": "...", // Reason deeply what are the common themes between the nodes in the POSITIVE SET
  "summary": "...", // Based on step 1 and step 2, write a very information dense description of the target node, **make sure to include all key entities**.
}}

---

## Your Response
'''
FIG13_SCHEMA = {
    'type': 'object',
    'properties': {
        'detailed_fingerprints': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {'one_line_summary': {'type': 'string'}, 'key_entities': {'type': 'array', 'items': {'type': 'string'}},
                           'genre_or_category': {'type': 'array', 'items': {'type': 'string'}}, 'name': {'type': 'string'}},
            'required': ['one_line_summary', 'key_entities', 'genre_or_category', 'name']}},
        'common_theme': {'type': 'string'},
        'summary': {'type': 'string'},
    },
    'required': ['detailed_fingerprints', 'common_theme', 'summary'],
}
# Fallback prompt, approved by the user (domain fixed per run).
SHORT_PROMPT = '''These items are documents, or summaries of document groups, from one branch of a search tree over a {domain} corpus.
Write one description of the whole group, at most 150 words: the shared topic, the specific theorems, methods or
concepts it covers, and the kinds of questions these items would help answer. Use the distinctive terms from the
items. Do not list the items one by one. Output only the description.

Items:
{items}'''

ap = argparse.ArgumentParser()
ap.add_argument('--subset', default='theoremqa_theorems')
ap.add_argument('--in_version', required=True)
ap.add_argument('--out_version')
ap.add_argument('--prompt', choices=['fig13', 'short'], default='fig13')
ap.add_argument('--domain', default='mathematical theorems')
ap.add_argument('--item_tokens', type=int, default=300)
ap.add_argument('--max_tokens', type=int, default=6144)
ap.add_argument('--concurrency', type=int, default=24)  # 48 overfilled the KV cache (preemption, >900 s waits)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--pilot', type=int, default=0)
ap.add_argument('--model', default='Qwen/Qwen3.5-4B')
ap.add_argument('--base_url', default='http://127.0.0.1:8000/v1')
ap.add_argument('--out_json')
ap.add_argument('--timeout', type=float, default=3600)
ap.add_argument('--keep_height1', action='store_true', help='keep leaf-parent descriptions (height 1); rewrite only the nodes above them')
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
tok = AutoTokenizer.from_pretrained(a.model, revision=open(f'{LT}/versions/qwen3.5-4b_revision.txt').read().strip())
client = AsyncOpenAI(base_url=a.base_url, api_key='EMPTY', timeout=a.timeout, max_retries=0)
obj = safe_pickle_load(tree_path(a.subset, a.in_version))
root = SemanticNode().load_dict(obj) if isinstance(obj, dict) else obj


def cut(text):
    ids = tok(text or '', add_special_tokens=False)['input_ids']
    return text if len(ids) <= a.item_tokens else tok.decode(ids[:a.item_tokens])


def heights(node, out, path=()):
    h = 0 if not node.child else 1 + max(heights(c, out, path + (i,)) for i, c in enumerate(node.child))
    if node.child and node is not root:
        node._path = '/'.join(map(str, path))
        out.setdefault(h, []).append(node)
    return h


def build_prompt(node, kind):
    items = get_desc_str_from_list([cut(c.desc) for c in node.child])
    if kind == 'fig13':
        return FIG13_PROMPT.format(prompt_id=int(rng.integers(10_000_000)), positive_set_descriptions=items)
    return SHORT_PROMPT.format(domain=a.domain, items=items)


def extract(text, kind):
    if kind == 'short':
        return text.strip(), bool(text.strip())
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        return '', False
    return (d.get('summary') or '').strip(), bool((d.get('summary') or '').strip())


async def describe(node, sem, stats, log):
    # Greedy decoding repeats a repetition loop on an identical prompt, so each retry gets a new watermark id (a new prompt).
    # After 3 failed tries of the main prompt, the node falls back to the short prompt; such nodes are counted.
    kinds = [a.prompt] * 3 + (['short'] if a.prompt == 'fig13' else [])
    for attempt, kind in enumerate(kinds):
        extra = {'structured_outputs': {'json': FIG13_SCHEMA}} if kind == 'fig13' else {}
        async with sem:
            t = time.time()
            try:
                r = await client.chat.completions.create(model=a.model, messages=[{'role': 'user', 'content': build_prompt(node, kind)}],
                                                         temperature=0, max_tokens=a.max_tokens, extra_body=extra)
            except openai.APIError as e:  # timeout / connection error counts as a failed attempt
                stats['api_errors'] += 1
                log.append({'n_children': len(node.child), 'attempt': attempt, 'kind': kind, 'finish': f'api_error:{type(e).__name__}',
                            'ok': False, 'sec': time.time() - t, 'prompt_tokens': 0, 'completion_tokens': 0, 'summary': ''})
                continue
        u, ch = r.usage, r.choices[0]
        stats['prompt_tokens'] += u.prompt_tokens
        stats['completion_tokens'] += u.completion_tokens
        stats['calls'] += 1
        stats['finish'][ch.finish_reason] = stats['finish'].get(ch.finish_reason, 0) + 1
        desc, ok = extract(ch.message.content or '', kind)
        log.append({'n_children': len(node.child), 'attempt': attempt, 'kind': kind, 'finish': ch.finish_reason, 'ok': ok,
                    'sec': time.time() - t, 'prompt_tokens': u.prompt_tokens, 'completion_tokens': u.completion_tokens, 'summary': desc[:2000]})
        if ok and ch.finish_reason == 'stop':
            node.desc = desc
            stats['fallback_short_nodes'] += kind != a.prompt
            if ckpt:
                ckpt.write(json.dumps({'path': node._path, 'desc': desc, 'kind': kind}) + '\n'); ckpt.flush()
            return True
    stats['failed_nodes'] += 1
    return False


async def main():
    by_h = {}
    heights(root, by_h)
    sem = asyncio.Semaphore(a.concurrency)
    stats = {'prompt_tokens': 0, 'completion_tokens': 0, 'calls': 0, 'finish': {}, 'failed_nodes': 0, 'fallback_short_nodes': 0, 'api_errors': 0}
    log, t0 = [], time.time()
    # Resume: nodes already described (checkpoint written as each node finishes) are restored and skipped.
    # Their token counts are in the previous attempt's checkpoint stats, not in this run's stats.
    done = {}
    if ckpt_path and os.path.exists(ckpt_path):
        for line in open(ckpt_path):
            x = json.loads(line); done[x['path']] = x
        for h in by_h:
            for n in by_h[h]:
                if n._path in done:
                    n.desc = done[n._path]['desc']
            by_h[h] = [n for n in by_h[h] if n._path not in done]
        stats['resumed_nodes'] = len(done)
        stats['resumed_fallback_short_nodes'] = sum(x['kind'] != a.prompt for x in done.values())
        print(f'resumed {len(done)} described nodes from {ckpt_path}', flush=True)
    if a.pilot:
        pool = [n for h in by_h for n in by_h[h]]
        chosen = [pool[i] for i in rng.choice(len(pool), size=a.pilot, replace=False)]
        await asyncio.gather(*[describe(n, sem, stats, log) for n in chosen])
    else:
        for h in sorted(by_h):
            if a.keep_height1 and h == 1:
                print(f'height 1: {len(by_h[h])} leaf-parent descriptions kept from the input tree', flush=True)
                continue
            th = time.time()
            ok = await asyncio.gather(*[describe(n, sem, stats, log) for n in by_h[h]])
            print(f'height {h}: {len(by_h[h])} nodes, {sum(ok)} ok, {time.time() - th:.0f}s, tokens so far {stats["prompt_tokens"]:,} in / {stats["completion_tokens"]:,} out', flush=True)
        if root.desc == '' or a.in_version.endswith('nodesc'):
            root.desc = 'Root Node'
        pickle.dump(root.to_dict(), open(tree_path(a.subset, a.out_version), 'wb'))
    first = [x for x in log if x['attempt'] == 0]
    stats.update({'wall_sec': time.time() - t0, 'nodes': len(first), 'first_try_ok': sum(x['ok'] and x['finish'] == 'stop' for x in first),
                  'prompt': a.prompt, 'item_tokens': a.item_tokens, 'max_tokens': a.max_tokens, 'temperature': 0, 'model': a.model,
                  'mean_completion_tokens_first_try': float(np.mean([x['completion_tokens'] for x in first])),
                  'in_version': a.in_version, 'keep_height1': a.keep_height1, 'out_version': a.out_version, 'pilot': a.pilot, 'seed': a.seed})
    save_json({'stats': stats, 'calls': log}, a.out_json)
    print(json.dumps(stats, indent=1))


ckpt_path = None if a.pilot else (a.out_json.replace('.json', '') + '.ckpt.jsonl')
ckpt = None
if ckpt_path:
    ckpt = open(ckpt_path, 'a')
asyncio.run(main())
