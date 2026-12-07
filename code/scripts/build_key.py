"""report_pack/key/: only the figures and table rows the STUDY_REPORT.md headline uses (run after build_report_pack.py).
Figures: fig 1 (ThT trees vs B), fig 2 (ThT wrong turns), fig 3 (ThT oracle ceiling), fig 5 (ThT vs biology).
Tables (rows the headline mentions, all columns kept): 1_tht_master (B, A, D, E, G-cen, H, C5, C, G-desc, R),
11_bio_replication_runs (HY, B-bio, G-cen-bio, F-bio, R-bio), 5_description_cost (the trees in those two tables)."""
import csv
import os
import shutil

from common import LT

P, K = f'{LT}/report_pack', f'{LT}/report_pack/key'
shutil.rmtree(K, ignore_errors=True); os.makedirs(K)
FIGS = ['fig1_ndcg_vs_B.png', 'fig2_wrong_turn.png', 'fig3_oracle_ceiling.png', 'fig5_replication.png']
for f in FIGS:
    shutil.copy(f'{P}/figs/{f}', f'{K}/{f}')
KEEP = {'1_tht_master': ('run', ['B', 'A', 'D', 'E', 'G-cen', 'H', 'C5', 'C', 'G-desc', 'R']),
        '11_bio_replication_runs': ('run', ['HY', 'B-bio', 'G-cen-bio', 'F-bio', 'R-bio']),
        '5_description_cost': ('tree', ['B', 'E', 'G-cen', 'H', 'C5', 'C', 'G-desc', 'R', 'B-bio', 'G-cen-bio', 'F-bio', 'R-bio'])}
NOTE = {}
for name, (col, keep) in KEEP.items():
    rows = list(csv.reader(open(f'{P}/tables/{name}.csv')))
    hdr, body = rows[0], rows[1:]
    i = hdr.index(col)
    by = {r[i]: r for r in body}
    missing = [k for k in keep if k not in by]
    assert not missing, (name, missing)
    sel = [by[k] for k in keep]
    with open(f'{K}/{name}_key.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(sel)
    note = open(f'{P}/tables/{name}.md').read().split('\n\n', 1)
    md = ['| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)] + ['| ' + ' | '.join(r) + ' |' for r in sel]
    open(f'{K}/{name}_key.md', 'w').write('\n'.join(md) + '\n\n' + f'Rows kept: {", ".join(keep)} (from report_pack/tables/{name}). '
                                          + (note[1].strip() if len(note) > 1 else '') + '\n')
    NOTE[name] = keep
open(f'{K}/README.md', 'w').write('\n'.join([
    '# report_pack/key', '', 'Only the files the STUDY_REPORT.md headline uses. Regenerate with `cd scripts && python build_report_pack.py && python build_key.py`.', '',
    '- fig1_ndcg_vs_B.png: every ThT tree vs B, nDCG@10 with 95% CI, by ingredient changed (headline 3, 4, 5, 7, 8, 9, 10, 13)',
    '- fig2_wrong_turn.png: where the ThT walker leaves the gold path (headline 3, 4)',
    '- fig3_oracle_ceiling.png: oracle ceiling vs iterations, A, C, F, G-cen (headline 1)',
    '- fig5_replication.png: the same contrasts on ThT and biology (headline 3, 7, 9, 14)',
    f"- 1_tht_master_key: rows {', '.join(NOTE['1_tht_master'])}",
    f"- 11_bio_replication_runs_key: rows {', '.join(NOTE['11_bio_replication_runs'])}",
    f"- 5_description_cost_key: rows {', '.join(NOTE['5_description_cost'])}",
    '', 'Labels for every comparison are in ../claims.md and in the label columns of the tables.']) + '\n')
print('key:', sorted(os.listdir(K)))
