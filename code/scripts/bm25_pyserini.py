"""BM25 with Pyserini's prebuilt BRIGHT index (run in the `pyserini` env). Writes top-1000 doc ids per query,
with the query's excluded_ids removed. Query text = xlangai/BRIGHT examples (same as run.py)."""
import json
import sys

from pyserini.search.lucene import LuceneSearcher

LT = '/scratch2/lavanya.patil/lattice_trees'
for subset in sys.argv[1:]:
    index = 'bright-' + subset.replace('_', '-')
    searcher = LuceneSearcher.from_prebuilt_index(index)
    exs = [json.loads(l) for l in open(f'{LT}/data/bright_{subset}_examples.jsonl')]
    runs = []
    for ex in exs:
        excl = set(ex['excluded_ids'])
        hits = searcher.search(ex['query'], k=1000 + len(excl))
        runs.append([h.docid for h in hits if h.docid not in excl][:1000])
    json.dump({'index': index, 'num_docs': searcher.num_docs, 'bm25_params': 'LuceneSearcher defaults',
               'runs': runs}, open(f'{LT}/results/part2/bm25_run_{subset}.json', 'w'))
    print(subset, index, 'num_docs', searcher.num_docs, 'queries', len(runs))
