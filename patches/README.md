# patches/

`lattice_d02ee66_runner.diff` is the complete set of changes made to LATTICE
(github.com/nilesh2797/llm-guided-hierarchical-search, commit `d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7`), generated with
`git diff d02ee66 -- src`. Apply it in a clone of that commit with `git apply lattice_d02ee66_runner.diff`.

It adds four flags to `run.py`, all off by default (default runs keep their behaviour and output file names):

- `--llm_temperature T`: send a sampling temperature to the vLLM server (the runner sends none, so vLLM's default 1.0 applies); the study uses 0.
- `--structured_output`: constrain the model's JSON to the traversal schema from `prompts.py` through vLLM's `structured_outputs`
  (the runner passes the schema as `guided_json`, which vLLM 0.19 ignores).
- `--run_seed s`: re-seed numpy and torch after the runner's own seed (calibration-anchor sampling).
- `--calibrated_beam`: build path relevance from calibrated scores (run D only).
