"""Collect Part 3 metrics from run.py's outputs: iteration-20 metrics from all_eval_metrics-*.pkl, and
parse failures / LLM call counts from run.py's own log (results/BRIGHT/<subset>/<hp>.log)."""
import glob
import json
import os
import re

import pandas as pd

from common import LT, REPO, save_json

rows = []
for stats_path in sorted(glob.glob(f'{LT}/results/part3/*/run_stats.json')):
    st = json.load(open(stats_path))
    rdir = f"{REPO}/results/BRIGHT/{st['subset']}"
    model_tag = st['model'].replace('/', '__')
    # run.py names files by compress_hparam_string(hp): tree_version->TV, llm->Llm, num_eval_samples->NumES
    keys = [f"TV={st['tree']}", f"Llm={model_tag}", f"NumES={st['num_eval_samples']}"]
    # a value ends where the next "-Key=" starts (tree names contain '-', e.g. top-down-after-dynamic-updates)
    match = lambda name: all(re.search(rf'(^|-){re.escape(k)}(?=-[A-Z][A-Za-z0-9]*=|$)', name) for k in keys)
    metrics = [p for p in glob.glob(f'{rdir}/all_eval_metrics-*.pkl')
               if match(os.path.basename(p)[len('all_eval_metrics-'):-len('.pkl')])]
    logs = [p for p in glob.glob(f'{rdir}/*.log') if match(os.path.basename(p)[:-len('.log')])]
    # exact files: run.py prints its log path ("Creating new log file: <dir>/<hp>.log"); the hp string names every output
    printed = re.findall(r'(?:Creating new log file|Log file already exists): (\S+\.log)', open(os.path.join(os.path.dirname(stats_path), 'stdout.log')).read())
    if printed:
        hp_str = os.path.basename(printed[0])[:-len('.log')].rstrip(',')
        metrics = [p for p in [f'{rdir}/all_eval_metrics-{hp_str}.pkl'] if os.path.exists(p)]
        logs = [p for p in [f'{rdir}/{hp_str}.log'] if os.path.exists(p)]
    r = dict(st)
    r['metrics_file'] = metrics[0] if len(metrics) == 1 else metrics
    if len(metrics) == 1:
        df = pd.read_pickle(metrics[0])
        last = df.columns.get_level_values(0).unique()[-1]
        m = df[last].mean()
        r.update({'iters': len(df.columns.get_level_values(0).unique()), 'nDCG@10': float(m['nDCG@10']),
                  'Recall@100': float(m['Recall@100']), 'Recall@all': float(m['Recall@all']),
                  'Coverage': float(m['Coverage'])})
    if len(logs) == 1:
        txt = open(logs[0]).read()
        calls = sum(int(x) for x in re.findall(r'Running a batch of (\d+) prompts', txt))
        parse_err = len(re.findall(r'Error parsing relevance scores', txt))
        call_fail = len(re.findall(r'in batch failed', txt))
        r.update({'log_file': logs[0], 'llm_calls': calls, 'parse_failures': parse_err,
                  'failed_calls': call_fail, 'parse_failure_rate': parse_err / calls if calls else None})
    rows.append(r)
    print({k: r.get(k) for k in ['subset', 'tree', 'tag', 'num_eval_samples', 'nDCG@10', 'Recall@100', 'llm_calls',
                                 'parse_failures', 'failed_calls', 'parse_failure_rate', 'wall_sec',
                                 'prompt_tokens', 'generation_tokens']})
save_json({'runs': rows}, f'{LT}/results/part3/summary.json')
