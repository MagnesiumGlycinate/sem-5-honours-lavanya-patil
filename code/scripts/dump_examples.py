"""Dump BRIGHT examples (query, gold_ids, excluded_ids) as loaded by run.py, for the BM25 script (pyserini env)."""
import json
import sys

from common import LT, load_bright

for subset in sys.argv[1:]:
    _, ex = load_bright(subset)
    path = f'{LT}/data/bright_{subset}_examples.jsonl'
    with open(path, 'w') as f:
        for i in range(len(ex)):
            r = ex.iloc[i]
            f.write(json.dumps({'qi': i, 'id': str(r['id']), 'query': r['query'], 'gold_ids': list(r['gold_ids']),
                                'excluded_ids': [x for x in r['excluded_ids'] if x != 'N/A']}) + '\n')
    print(subset, len(ex), path)
