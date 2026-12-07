"""Shared loaders for the lattice_trees pilot.

Everything that touches trees, gold ids or metrics goes through LATTICE's own
code in repo/src, so our numbers use the same definitions as run.py.
"""
import io
import json
import os
import pickle
import sys
from typing import List

import numpy as np
import pandas as pd

LT = os.environ.get('LT', '/scratch2/lavanya.patil/lattice_trees')
REPO = f'{LT}/repo'
sys.path.insert(0, f'{REPO}/src')

from tree_objects import SemanticNode  # noqa: E402
from utils import compute_node_registry, get_all_leaf_nodes_with_path, get_node_id  # noqa: E402

SUBSETS = ['biology', 'robotics', 'theoremqa_theorems']
# Released trees per subset (dataset rev 65694bf), plus our placebo.
TREES = {
    'biology': ['bottom-up', 'hybrid', 'placebo'],
    'robotics': ['bottom-up', 'hybrid', 'placebo'],
    'theoremqa_theorems': ['top-down', 'top-down-after-dynamic-updates', 'placebo'],
}
PLACEBO_SOURCE = {'biology': 'hybrid', 'robotics': 'hybrid', 'theoremqa_theorems': 'top-down'}
PLACEBO_SEED = 0


def tree_path(subset, version):
    return f'{REPO}/trees/BRIGHT/{subset}/tree-{version}.pkl'


# --- Restricted unpickling: the trees come from the Hub, so only plain data classes may be built.
_SAFE_BUILTINS = {'set', 'frozenset', 'list', 'dict', 'tuple', 'bytearray', 'bytes', 'complex',
                  'slice', 'range', 'object', 'int', 'float', 'str', 'bool'}
_SAFE_GLOBALS = {
    ('copyreg', '_reconstructor'), ('_codecs', 'encode'),
    ('collections', 'OrderedDict'), ('collections', 'defaultdict'),
    ('numpy', 'dtype'), ('numpy', 'ndarray'),
    ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
    ('numpy._core.multiarray', '_reconstruct'), ('numpy._core.multiarray', 'scalar'),
    ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer'),
    ('tree_objects', 'SemanticNode'),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('__main__', 'SemanticNode'):
            # bottom-up trees were pickled from a notebook; under run.py __main__.SemanticNode is tree_objects'
            return SemanticNode
        if (module == 'builtins' and name in _SAFE_BUILTINS) or (module, name) in _SAFE_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')


def safe_pickle_load(path):
    with open(path, 'rb') as f:
        return _SafeUnpickler(f).load()


# --- BRIGHT data, loaded exactly as run.py does.
def load_bright(subset):
    from datasets import load_dataset
    docs_df = pd.DataFrame(load_dataset('xlangai/BRIGHT', 'documents', split=subset))
    examples_df = pd.DataFrame(load_dataset('xlangai/BRIGHT', 'examples', split=subset))
    return docs_df, examples_df


def load_tree_obj(obj):
    root = SemanticNode().load_dict(obj) if isinstance(obj, dict) else obj
    node_registry = compute_node_registry(root)
    all_leaf_nodes = get_all_leaf_nodes_with_path(root)
    return root, node_registry, all_leaf_nodes


def load_tree(subset, version, docs_df):
    root, node_registry, all_leaf_nodes = load_tree_obj(safe_pickle_load(tree_path(subset, version)))
    doc_id_to_path = {get_node_id(leaf.id, docs_df): path for leaf, path in all_leaf_nodes}
    return root, node_registry, all_leaf_nodes, doc_id_to_path


def gold_paths_for(example, doc_id_to_path) -> List[list]:
    return [doc_id_to_path[d] for d in example['gold_ids'] if d in doc_id_to_path]


def save_json(obj, path, cmd=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {'command': cmd or ' '.join(sys.argv), **obj} if isinstance(obj, dict) else obj
    with open(path, 'w') as f:
        json.dump(out, f, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o))


def paired_diff(xa, xb, seed=0, n_boot=10_000):
    """Paired per-query difference b - a: mean, SE, seeded bootstrap 95% CI, and win counts."""
    xa, xb = np.asarray(xa, dtype=float), np.asarray(xb, dtype=float)
    d = xb - xa
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return {'n': len(d), 'mean_a': xa.mean(), 'mean_b': xb.mean(), 'diff_b_minus_a': d.mean(),
            'se': d.std(ddof=1) / np.sqrt(len(d)), 'ci95_bootstrap': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            'queries_b_better': int((d > 0).sum()), 'queries_a_better': int((d < 0).sum())}
