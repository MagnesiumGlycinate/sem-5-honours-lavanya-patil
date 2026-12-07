"""Build RESULTS.md from scripts/RESULTS.template.md: tables come from results/tables.md (make_report.py) and
results/part3/paired_tree_diff.json; the command list is read from the "command" field of every result file."""
import glob
import json
import os
import re

from common import LT

tables = open(f'{LT}/results/tables.md').read()
sections = {m.group(1): m.group(0).strip() for m in re.finditer(r'### (.+?)\n.*?(?=\n### |\Z)', tables, re.S)}
pick = lambda *prefixes: '\n\n'.join(v.replace('### ', '#### ') for k, v in sections.items() if k.startswith(prefixes))

paired = json.load(open(f'{LT}/results/part3/paired_tree_diff.json'))['pairs']
prow = ['| subset | tree B − tree A | metric | mean A | mean B | B − A | SE | 95% CI (bootstrap) | queries B better / A better |',
        '|---|---|---|---|---|---|---|---|---|']
for p in paired:
    prow.append(f"| {p['subset']} | {p['tree_b']} − {p['tree_a']} | {p['metric']} | {p['mean_a']:.2f} | {p['mean_b']:.2f} | "
                f"{p['diff_b_minus_a']:+.2f} | {p['se']:.2f} | {p['ci95_bootstrap'][0]:+.2f} … {p['ci95_bootstrap'][1]:+.2f} | "
                f"{p['queries_b_better']} / {p['queries_a_better']} |")

rel = lambda p: os.path.relpath(p, LT)
cmds = ['## Commands for every number',
        '',
        'Python scripts run from `scripts/` in the `lattice` env after `source env.sh`; the runner scripts in `scripts/run_*.sh` show the exact',
        'invocations (`CUDA_VISIBLE_DEVICES` set per job). Each result file below stores the command that wrote it.',
        '',
        '| result file | command |', '|---|---|']
files = sorted(glob.glob(f'{LT}/results/part1/*.json') + glob.glob(f'{LT}/results/part2/*.json') +
               glob.glob(f'{LT}/results/part3/*.json') + glob.glob(f'{LT}/results/part3/*/run_stats.json') +
               glob.glob(f'{LT}/data/emb/*/embed_info*.json') + glob.glob(f'{LT}/results/round[23456]/*.json') + glob.glob(f'{LT}/results/robustness/*.json'))
for f in files:
    d = json.load(open(f))
    c = d.get('command') if isinstance(d, dict) else None
    if c is None and '/bm25_run_' in f:
        c = 'scripts/run_bm25.sh → `bm25_pyserini.py biology robotics theoremqa_theorems` (pyserini env, `python -I`)'
    cmds.append(f"| `{rel(f)}` | `{c}` |" if c and not c.startswith('scripts/run_bm25') else f"| `{rel(f)}` | {c} |")
cmds += ['', 'Tables and figures: `python make_report.py` → `results/tables.md`, `figs/*.png`; this file: `python fill_results.py`.',
         'Part 3 runs: `bash scripts/part3_run.sh <subset> <tree> 50` (driven by `scripts/run_part3_main.sh` and `scripts/run_part3_resume.sh`),',
         'collected with `python part3_collect.py`; paired comparison `python part3_paired.py`.']

out = open(f'{LT}/scripts/RESULTS.template.md').read()
for key, val in {'__PART1_TABLES__': pick('Tree shape', 'Gold dispersion', 'Oracle'),
                 '__PART2_TABLES__': pick('nDCG@10'), '__PART3_TABLE__': pick('LATTICE run.py'),
                 '__PAIRED_TABLE__': '\n'.join(prow), '__COMMANDS__': '\n'.join(cmds),
                 '__PART2_PAIRED__': open(f'{LT}/results/part2/paired_ci.md').read().split('\n\n`*`')[0],
                 '__ROUND2_TABLES__': open(f'{LT}/results/round2/tables.md').read().replace('### ', '#### ').strip(),
                 '__WRONG_TURN__': open(f'{LT}/results/round2/wrong_turn.md').read().strip(),
                 **({'__ROUND3_TABLES__': open(f'{LT}/results/round3/tables.md').read().replace('### ', '#### ').strip()}
                    if os.path.exists(f'{LT}/results/round3/tables.md') else {}),
                 **({'__ROUND4_TABLES__': open(f'{LT}/results/round4/tables.md').read().replace('### ', '#### ').strip()}
                    if os.path.exists(f'{LT}/results/round4/tables.md') else {}),
                 **({'__ROUND5_TABLES__': open(f'{LT}/results/round5/tables.md').read().replace('### ', '#### ').strip()}
                    if os.path.exists(f'{LT}/results/round5/tables.md') else {}),
                 **({'__ROBUSTNESS__': '\n'.join(open(f'{LT}/results/robustness/{f}').read() for f in
                                                 ['tht_contrasts.md', 'families.md', 'by_iteration_vs_B.md', 'b_caveat.md']).replace('### ', '#### ').strip()}
                    if os.path.exists(f'{LT}/results/robustness/by_iteration_vs_B.md') else {}),
                 **({'__ROUND6_TABLES__': open(f'{LT}/results/round6/tables.md').read().replace('### ', '#### ').strip()}
                    if os.path.exists(f'{LT}/results/round6/tables.md') else {})}.items():
    if key in ('__ROUND3_TABLES__', '__ROUND4_TABLES__', '__ROUND5_TABLES__', '__ROBUSTNESS__', '__ROUND6_TABLES__') and key not in out:
        continue  # round 3 section added to the template once round 3 has run
    assert key in out and val, key
    out = out.replace(key, val)
assert '__' not in re.sub(r'`[^`]*`', '', out).replace('__main__', ''), 'unfilled placeholder'
open(f'{LT}/RESULTS.md', 'w').write(out)
print('wrote RESULTS.md', len(out.splitlines()), 'lines')
