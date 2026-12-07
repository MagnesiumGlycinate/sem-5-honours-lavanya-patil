"""Compare two released trees of one subset: leaf paths and internal-node descriptions (by registry position)."""
import sys
from common import load_bright, load_tree, save_json, LT

s, a, b = sys.argv[1:4]
docs_df, _ = load_bright(s)
ra, rega, leaves_a, pa = load_tree(s, a, docs_df)
rb, regb, leaves_b, pb = load_tree(s, b, docs_df)
moved = sum(pa[d] != pb.get(d) for d in pa)
def internal(reg):
    return [n for n in reg if getattr(n, 'child', None)]
na, nb = internal(rega), internal(regb)
same_pos = min(len(na), len(nb))
desc_diff = sum(na[i].desc != nb[i].desc for i in range(same_pos))
out = {'subset': s, 'a': a, 'b': b, 'docs': len(pa), 'leaves_with_different_path': moved,
       'internal_a': len(na), 'internal_b': len(nb), 'internal_desc_differs_same_registry_pos': desc_diff}
print(out)
save_json(out, f'{LT}/results/part1/treediff_{s}_{a}_vs_{b}.json')
