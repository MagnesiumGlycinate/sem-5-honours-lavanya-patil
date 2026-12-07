# paper/ — IEEE-format report of the study

`main.pdf` is the compiled paper (IEEE conference format, IEEEtran, two columns, US letter).

Rebuild (from the project root):

    source env.sh && source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
    python paper/make_paper_assets.py      # figures (figs/*.pdf) and table bodies (tables/*.tex) from the result files
    cd paper && /scratch2/lavanya.patil/.conda/envs/tex/bin/tectonic -X compile main.tex

- `main.tex`: the paper. Tables I and III–VIII are `\tabin{tables/...}` bodies generated from the result files; Table II (tree
  catalogue) and Fig. 1 (TikZ schematic) are written in `main.tex`.
- `make_paper_assets.py`: every plotted value and every number in the generated tables is read from `results/`, `report_pack/`
  and `results/robustness/evidence.json`; nothing is typed by hand.
- LaTeX engine: tectonic 0.17.0 in the conda env `/scratch2/lavanya.patil/.conda/envs/tex`; its package cache is under `cache/` (not in git).
- Author block: name only; add affiliation and e-mail before submission. The Acknowledgment carries the AI-use disclosure.
