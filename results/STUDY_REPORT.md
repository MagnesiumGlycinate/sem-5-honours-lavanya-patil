# What makes a good tree for LLM-guided hierarchical search?
## A controlled study of LATTICE's semantic trees on BRIGHT

*Study report, 7 December 2026. Project folder: `/scratch2/lavanya.patil/lattice_trees` (`~/lattice_trees`).*
*Every number below was computed in this project and can be traced to a file under `results/` or `report_pack/`; the exact
commands are stored inside those files (`"command"` fields) and listed in `RESULTS.md`. Nothing is estimated unless it says so.
Appendix D says how the work was done and which decisions were the author's.*

**How to read this report.** Section 0 is a one-page summary. Sections 1–2 explain the problem, the system (LATTICE) and the
method. Section 3 gives the results, Section 4 pulls them together, Section 5 compares with the LATTICE paper, and Sections 6–8
cover limitations, next steps and reproducibility. Every finding carries one of three **evidence labels** (defined in §0 and
§2.3); `report_pack/claims.md` lists every finding with its label, number, CI, n, run IDs and source file.

---

## 0. Summary

**Question.** LATTICE answers a search query by letting a large language model (LLM) walk down a tree built over the document
collection: at each step the LLM reads short descriptions of the child nodes and decides where to go next. The LATTICE paper reports
that the kind of tree matters (in its Table 4, a "bottom-up" tree loses to a "top-down" one: 33.5 vs 46.0 nDCG@10 on
TheoremQA-Theorems), but it does not say *which property* of a tree makes the difference. This study asks: **what makes a tree good
for LLM-guided search?**

**Approach.** A tree has four separable ingredients: (1) the **descriptions** written on its internal nodes, (2) the **bottom groups**
(which documents share a parent), (3) the **top placement** (which groups sit together higher up), and (4) the **shape** (how many
levels and children per node). We built trees that change one ingredient at a time and measured search quality three ways: with a
perfect scorer (is gold *reachable*?), with a cheap embedding-based scorer, and with LATTICE's real LLM search using an open
4-billion-parameter model (Qwen3.5-4B) on one 16 GB GPU. Comparisons are paired by query. Most experiments use BRIGHT's
theoremqa_theorems subset (ThT: 76 queries, 23,839 documents); the released trees were also tested on biology (103 queries) and
robotics (101 queries), and the key ThT comparisons were repeated on biology in round 6 (§3.7).

**Evidence labels** (fixed rules, applied to every finding; §2.3, §3.6):
- **established**: survives multiple-testing correction (Holm-adjusted p < 0.05 within its family of comparisons), or is a
  deterministic property of the trees (no sampling involved);
- **no difference, bounded**: no difference detected, and the largest loss is ruled out (one-sided test at 5%: "loss > X ruled out");
- **suggestive**: a nominal effect that does not survive the correction, or a post hoc / exploratory analysis.

**Headline (established and bounded findings only).** Reference tree **B** = the released ThT tree's structure with all
descriptions rewritten by the same 4B model (40.69 nDCG@10). Differences are nDCG@10 points, LLM walker, iteration 20 [95% CI].

| | finding | evidence | label |
|---|---|---|---|
| 1 | **Reachability is never the bottleneck.** With a perfect scorer, every released tree puts all gold documents in its result set within 10 of LATTICE's 20 iterations, and every tree built here within 12. | oracle runs, all trees and subsets | established (deterministic) |
| 2 | **The LLM walker is far ahead of no-tree retrieval on biology and robotics** (+24.7 to +46.8 over flat dense and BM25), and ahead of BM25 on ThT (+36.8). | released trees, all queries | established |
| 3 | **Random placement of the released tree's own groups, in its own shape, loses — on both subsets.** The walker leaves the gold path at the first level far more often (ThT 18 vs 2 of 76 queries; biology 29 vs 5 of 103). | ThT: R − B −13.78 [−22.48, −5.30], R − G-cen −14.35 [−22.92, −6.22]; biology: R-bio − B-bio −27.84 [−36.30, −19.34], R-bio − G-cen-bio −20.21 [−29.36, −10.90] | established |
| 4 | **Plain hierarchical k-means trees with regular shapes lose**, and the loss sits in the upper levels. | C − B −12.85 [−21.14, −4.88]; C5 − B −11.50 [−18.60, −4.95]; upper-levels main effect −8.44 [−14.05, −3.32]; C: first-level wrong turns 17 vs 2 | established |
| 5 | **Placing groups by the embeddings of their LLM-written descriptions loses recall.** | G-desc − B Recall@100 −20.39 [−31.14, −9.76] (nDCG@10 −11.60: suggestive) | established (Recall@100) |
| 6 | **For a cheap embedding walker, coherent trees beat shuffled-leaf placebos** on all three subsets (+12.7 to +28.1). | embedding walkers | established |
| 7 | **k-means placement on document centroids, in the reference shape, matches the reference on ThT but loses recall on biology.** | ThT: G-cen − B +0.58 [−4.37, +5.68] (bounded, loss > 3.5 ruled out); biology: G-cen-bio − B-bio Recall@100 −12.75 [−20.99, −4.58] (established; nDCG@10 −7.64, suggestive) | bounded (ThT) / established loss (biology) |
| 8 | **k-means bottom groups under the released upper levels cost at most 3.2 points.** | E − B +0.19 [−3.85, +3.93] | no difference, bounded (loss > 3.2 ruled out) |
| 9 | **Released vs 4B-written descriptions: no large difference** on either subset, with the caveat that the 4B walker may favour 4B-written text (§3.4.1). | ThT: A − B −1.71 [−6.62, +2.91] (loss > 5.8 ruled out); biology, upper nodes only: B-bio − HY −3.50 [−8.10, +0.94] (loss > 7.3 ruled out) | no difference, bounded |
| 10 | **A calibrated beam changes nothing large.** | D − A −0.93 [−3.61, +1.73] | no difference, bounded (loss > 3.2 ruled out) |
| 11 | **The released bottom-up and hybrid trees tie** on biology and robotics; the paper's bottom-up < top-down gap is not seen with released artifacts. | biology −0.16 [−4.65, +4.33]; robotics +0.74 [−5.67, +7.10] | no difference, bounded (loss > 3.9 / 4.7 ruled out) |
| 12 | **Our open-model results are not below the paper's Qwen3.5-4B numbers** (Table 2). | all-query runs: shortfalls larger than 0.0–2.7 points ruled out | no difference, bounded |
| 13 | **A fully cheap tree (k-means everywhere) with the released shape and node sizes** is not detectably worse, but the bound is loose. | H − B −3.50 [−11.18, +3.71] | no difference, bounded (loss > 9.9 ruled out) |

| 14 | **On biology, a regular deeper shape with k-means placement loses recall against the reference**, and is no worse than k-means placement in the reference shape. | F-bio − B-bio Recall@100 −10.93 [−18.28, −3.74] (established; nDCG@10 −5.94, suggestive); G-cen-bio − F-bio −1.70 [−8.40, +4.88] (bounded, loss > 7.3 ruled out) | established / bounded |

*Round 6 (§3.7) repeated findings 3, 4/7 and the shape contrast on biology: the random-placement loss replicates; the "k-means placement is as good as the reference" result does not; the shape effect does not appear.*

**Suggestive only (not in the headline):** that the released irregular shape beats regular deeper shapes when the grouping is held
fixed (ThT: G-cen − F +5.78, H − C5 +8.00, F − B −5.20; none survives correction, and biology shows no such effect: G-cen-bio − F-bio
−1.70, bounded); that good trees are mainly *faster* (every tree trails B after 10 iterations, most catch up by 20); that the 4B walker
favours descriptions written by its own model mid-search on ThT (biology points the other way); the nDCG@10 losses of G-desc,
G-cen-bio and F-bio (their Recall@100 losses are established); and the LLM walker's edge over flat dense retrieval on ThT (+7.19,
Holm p 0.067).

**In one sentence (established and bounded findings only):** for this LLM walker the upper levels of the tree carry the value —
destroying their placement costs 14 (ThT) to 28 (biology) nDCG@10 points, and plain regular k-means trees lose 11–13 on ThT — while
regrouping the bottom levels by k-means or rewriting the descriptions with a 4B model changes little; replacing the LLM-built upper
levels by k-means on document centroids was harmless on ThT but cost recall on biology, so cheap upper levels are not a safe
substitute in general; reachability is never the limit.

**Measured cost (not a finding):** descriptions for a whole ThT tree take ~2.2 GPU-hours on one RTX A4000 (≈ 9 GPU-h per 100k
documents); k-means grouping takes seconds to minutes on CPU; one 76-query LLM-walker run takes 1.7–2.6 h.

**Biggest caveats:** one LLM (Qwen3.5-4B, non-thinking) instead of the paper's Gemini models; 76 ThT and 103 biology queries
(differences below ~6–12 points cannot be detected reliably); one tree per construction recipe; two subsets that disagree on k-means
placement; the reference B shares its description writer with the walker (§3.4.1).

---

## 1. Background

### 1.1 The task: reasoning-intensive retrieval (BRIGHT)

Retrieval means: given a query, return the documents that help answer it, ranked. BRIGHT is a benchmark where finding the right
documents needs reasoning, not keyword overlap: a biology question asks *why* something happens and the useful document explains
the underlying mechanism in different words. We used three BRIGHT subsets:

| subset | queries | documents | gold documents | what the queries are |
|---|---|---|---|---|
| biology | 103 | 57,359 passages | 391 (median 3 per query) | StackExchange biology questions; documents are web pages split into passages |
| robotics | 101 | 61,961 passages | 521 | StackExchange robotics questions |
| theoremqa_theorems (ThT) | 76 | 23,839 | 151 | math problems; relevant documents are theorem statements that help solve them |

Two standard metrics are reported, both on a 0–100 scale:
- **nDCG@10**: quality of the top 10 results, rewarding gold documents ranked higher; the headline metric in BRIGHT and LATTICE.
- **Recall@100**: share of a query's gold documents found anywhere in the top 100.

### 1.2 The system: LATTICE

LATTICE (arXiv 2510.13217; code `github.com/nilesh2797/llm-guided-hierarchical-search`) has an offline and an online part.

**Offline: a semantic tree.** The documents are the leaves of a tree. Every internal node carries a short natural-language
**description** of what lies beneath it. Nodes whose children are all documents are called **leaf-parents**; they hold the bottom
groups. The paper builds trees with an LLM either **bottom-up** (cluster documents, summarise each cluster, cluster the summaries, …)
or **top-down** (an LLM repeatedly splits a set of documents into sub-topics); the released files also contain a **hybrid** tree.

**Online: LLM-guided best-first search.** For a query, the search keeps a frontier of candidate nodes. In each **iteration** it
expands the **B = 2** most promising frontier nodes. Expanding a node means showing the LLM the query and a **slate**: the node's
children (their descriptions, or the document text for leaves) plus calibration items: when the children are documents, up to 10
documents sampled from the best results found so far; otherwise one anchor, the best node found so far at the same depth. The LLM
returns a relevance score from 0 to 100 for each item. LATTICE fits a small calibration model so that scores from different slates
are comparable, combines scores along each root-to-node path into a **path relevance** that decides which nodes to expand next, and
keeps a ranked list of the documents it has reached. After **N = 20 iterations** the ranked list is evaluated. Default settings
from the code were used throughout (B = 2, N = 20, `num_leaf_calib` = 10, path-relevance chaining factor `relevance_chain_factor`
α = 0.5, calibration temperature `pl_tau` τ = 5; `repo/src/hyperparams.py`).

Two details from the code matter for interpreting results (both listed as mismatches in `RESULTS.md`): the beam that chooses the
next nodes is ranked by *raw* (uncalibrated) scores, and the calibration model is a weighted least-squares fit. A run with a
calibrated beam (run D) checks that this does not change conclusions (finding 10).

### 1.3 The question this study asks

The paper's Table 4 shows that the tree changes LATTICE's accuracy, and LATTICE's cost is dominated by building that tree with an
LLM. Two practical questions follow:
1. **Which properties of a tree make LLM search work?** The descriptions, the grouping of documents, the organisation of the
   upper levels, or the shape?
2. **Can a cheap tree** (grouped by k-means on document embeddings, described by a small open model) **match the LLM-built one?**

---

## 2. Method

### 2.1 Three lenses, from cheap to expensive

| lens | scorer inside LATTICE's own search code | what it measures | cost |
|---|---|---|---|
| **Part 1 – structure** | none / perfect ("oracle": 100 if a node's subtree contains a gold document, else 0) | Is gold *reachable* within N iterations? How spread out is a query's gold over the tree? | seconds (CPU) |
| **Part 2 – embedding walker** | cosine similarity between query and node vector (Qwen3-Embedding-0.6B), scaled to 0–100; node vector = embedding of the node's description (**desc**) or the mean of its documents' embeddings (**centroid**) | Is the tree *navigable* for a weak, cheap scorer? | minutes (CPU) |
| **Part 3 and rounds 2–6 – LLM walker** | LATTICE's `run.py` with Qwen3.5-4B served locally by vLLM | the real system | 1.7–2.6 GPU-hours per 76-query run |

The oracle and embedding walkers reuse LATTICE's own search classes with the LLM swapped out (`scripts/sim_walker.py`), so the
search procedure is the same in all three lenses. Flat dense retrieval (same embedder, no tree) and BM25 (Pyserini) are no-tree
baselines.

### 2.2 Controlled tree surgery

The core of the study is a family of trees that differ from a reference in one ingredient at a time. All ThT trees contain the same
23,839 documents, each exactly once (checked by assertion every time).

```
                         descriptions      bottom groups        top placement             shape
A  released top-down     released          LLM-made (A)         LLM-made (A)              A's: irregular, docs at depths 3-5
B  reference             Qwen3.5-4B        A                    A                         A
E                        Qwen3.5-4B        k-means              A                         A
F                        Qwen3.5-4B        A                    k-means on centroids      regular: all docs at depth 5
C5                       Qwen3.5-4B        k-means (C's)        k-means on centroids      regular: all docs at depth 5
C                        Qwen3.5-4B        k-means              k-means                   regular: all docs at depth 4
G-cen                    Qwen3.5-4B        A                    k-means on centroids      A (node for node)
G-desc                   Qwen3.5-4B        A                    k-means on description    A (node for node)
                                                                embeddings
H  "fully cheap"         Qwen3.5-4B        k-means              k-means                   A, incl. A's document count per node
R  placebo               Qwen3.5-4B        A                    random                    A (node for node)
```

A detailed catalogue is in Appendix B. Two things are worth knowing:
- **B, not A, is the reference.** Every built tree needs new descriptions, written here by Qwen3.5-4B with the paper's own bottom-up
  summary prompt (Figure 13 of the paper). B is the released tree A with all of its descriptions rewritten the same way, so B and the
  built trees differ only in structure. **Caveat:** Qwen3.5-4B is also the model that walks the tree. B is therefore a fair reference
  for the cheap trees (their descriptions come from the same writer), but the comparison of the released descriptions with B's
  (A − B) may lean towards B; §3.4.1 checks this with the saved runs.
- **"Exact shape" trees (G-cen, G-desc, H, R) copy A's topology node for node:** every internal node has the same number of children
  at the same depth as in A, and only the content changes. H also copies the number of documents under every node.

### 2.3 Protocol and statistics

- **Model and server:** Qwen3.5-4B (revision 851bf6e8), bf16, non-thinking mode, served by vLLM 0.19.0 on one RTX A4000 (16 GB) per
  run, bound to 127.0.0.1, server seed 0.
- **Search:** LATTICE defaults (B = 2, N = 20); metrics after iteration 20, on **all** queries of the subset.
- **From round 2 on:** temperature 0 and **structured outputs** (the model's JSON constrained to LATTICE's output schema), via small
  default-off patches to `run.py` (`versions/lattice_round2.patch`): the repository sends no temperature (so vLLM's default 1.0
  applied) and passes the schema under a key that vLLM 0.19 silently ignores. Unparseable answers fell from 5–8% of LLM calls (Part 3)
  to 0.1–1.2%.
- **Seeds:** `--run_seed s` re-seeds numpy and torch inside `run.py` (s = 0 unless noted); k-means `random_state=0`; all seeds in
  `versions/seeds.md`.
- **Comparisons:** for two trees, the per-query difference is bootstrapped over queries (10,000 resamples, seed 0) for the 95% CI.
- **Evidence labels** (`scripts/robustness.py`, rules fixed before grading, applied separately to nDCG@10 and Recall@100):
  - each comparison belongs to one **family**: L = the 25 ThT LLM-walker contrasts of rounds 2–5; X = 6 LLM-walker vs no-tree
    baseline contrasts; E = 21 embedding-walker contrasts; W = 7 first-level wrong-turn tests; P = 4 released-tree contrasts on
    biology/robotics; Q = 6 comparisons with the paper's Table 2; R6 = 6 round-6 biology contrasts; E6 / W6 = round-6 biology
    embedding walkers (6) and first-level wrong turns (3), declared with round 6;
  - p-value: paired sign-flip permutation test (10,000 flips; exact McNemar test for wrong-turn counts); Holm correction within the family;
  - **established** if Holm p < 0.05 (or deterministic); **suggestive** if not, but the 95% or 90% CI excludes 0, or if the analysis
    is post hoc; otherwise **no difference, bounded**, with the largest loss ruled out = minus the lower end of the 90% CI (a
    one-sided test at 5%).
- **Wrong-turn analysis:** from the saved search trees, the **wrong-turn depth** of a query is the shallowest depth at which the walker
  opened none of the nodes on the paths to that query's gold documents. "No wrong turn" means it opened the leaf-parent of every gold
  document.

### 2.4 How the project unfolded

| stage | date (2026) | what was done |
|---|---|---|
| Parts 1–3 | Dec 2–3 | released trees; oracle; embedding walkers; LLM walker on the first 50 queries (temperature 1, as shipped) |
| Round 2 | Dec 3–4 | ThT, all 76 queries, T = 0 + structured outputs; noise floor (A2), rewritten descriptions (B), k-means tree (C), calibrated beam (D) |
| Round 3 | Dec 4–5 | 2×2 design: k-means leaf groups (E), k-means upper levels (F), both (C5) |
| Round 4 | Dec 5–6 | shape control (G-cen, G-desc); biology and robotics released trees on all queries |
| Round 5 | Dec 6 | fully cheap tree with A's shape (H); random-placement placebo (R); G-cen with a second seed |
| Robustness | Dec 7 | evidence labels (families, Holm, bounds), iteration analyses, B-description check (CPU only, no new runs) |
| Round 6 | Dec 7 | biology replication of the placement and shape contrasts (B-bio, G-cen-bio, R-bio, F-bio) |

---

## 3. Results

### 3.1 The released trees, and why reachability is not the issue (Part 1)

- **The released trees within a subset are near-copies** *(established, deterministic)*. On biology and robotics, bottom-up and
  hybrid share the same leaf groups (2,055 and 4,114 leaf-parents) and differ only above them. On ThT, `top-down` and
  `top-down-after-dynamic-updates` have identical descriptions and differ in 1% of document placements.
- **Gold is concentrated** *(established, deterministic)*. In every real tree, a query's gold documents sit under one depth-1 subtree
  (median), their lowest common ancestor is at depth 3 (median), and about 4 internal nodes must be opened to reach all of them.
- **Oracle ceiling** *(established, deterministic)*. With a perfect scorer, LATTICE's search puts **100% of gold documents into its
  result set by N = 10** on every released tree of every subset (93–99% at N = 5). Every tree built later reaches 100% by N = 12 at
  the latest (`report_pack/claims.md`, "Deterministic structure"). N = 20 is never the limit.
- **The placebo check works** *(established, deterministic)*. A placebo with the same shape but documents shuffled across leaf slots
  scatters a query's gold over 2–3 depth-1 subtrees, and the oracle needs many more iterations (robotics placebo: 73.5% at N = 20).

![Oracle ceiling: share of gold found vs iterations](figs/oracle_vs_N.png)

**Implication:** differences between real trees cannot come from whether gold is *reachable*; they must come from how well a scorer
can *navigate* the tree by reading its nodes.

### 3.2 Embedding walkers and baselines (Part 2)

| subset | BM25 | flat dense | walker, released tree 1, desc / centroid | walker, released tree 2, desc / centroid | walker, placebo (centroid) |
|---|---|---|---|---|---|
| biology | 18.45 | 12.95 | bottom-up 16.96 / 14.71 | hybrid 17.58 / 13.56 | 0.86 |
| robotics | 10.91 | 12.38 | bottom-up 16.15 / 14.09 | hybrid 15.17 / 16.20 | 0.61 |
| ThT | 2.14 | 31.79 | top-down 22.11 / 30.72 | dyn-upd 21.23 / 30.75 | 2.63 |

(nDCG@10, all queries; `RESULTS.md` Part 2.)
- **Coherence matters even when reachability does not** *(established)*: the placebo collapses every embedding walker to below 3
  nDCG@10 although its oracle ceiling is 98–100% (biology, ThT); real-tree centroid walkers beat the placebo by +12.7 to +28.1.
- **On ThT, description vectors navigate worse than centroids** *(suggestive on nDCG@10: −8.61 and −9.52, Holm p 0.35 / 0.16;
  established on Recall@100 for the dyn-upd tree only)*. This foreshadows round 4: placing groups by description embeddings fails.
- **The released tree pairs do not differ** under the embedding walker *(no difference, bounded: losses larger than 1.1–3.3 nDCG@10
  ruled out)*.

### 3.3 The LLM walker on the released trees (Part 3 and round 4)

On the first 50 queries (Part 3, temperature 1, unconstrained JSON) two near-identical ThT trees differed by 4.3 points, as much as
any "tree effect" in view; that run-to-run noise is why rounds 2–6 use temperature 0, structured outputs and all queries. (The
50-query comparisons are not graded; they are superseded by the all-query runs below.)

On **all** queries with the round-2 protocol (round 4):

| subset | hybrid (HY) | bottom-up (BU) | BU − HY [95% CI] | hybrid, seed 1 (HY2) | HY2 − HY | paper, Qwen3.5-4B (Table 2) |
|---|---|---|---|---|---|---|
| biology (103 q) | 59.76 | 59.60 | −0.16 [−4.65, +4.33] | 56.97 | −2.78 [−6.62, +0.79] | 53.3 |
| robotics (101 q) | 37.07 | 37.81 | +0.74 [−5.67, +7.10] | 36.32 | −0.75 [−7.27, +5.79] | 31.8 |

- **The released bottom-up and hybrid trees tie** *(no difference, bounded: losses larger than 3.9 (biology) and 4.7 (robotics) ruled
  out)*; rerunning hybrid with another seed moves it by as much *(bounded: 6.0 / 6.3)*.
- **The LLM walker is far ahead of no-tree retrieval** on biology (+46.8 over flat dense, +41.3 over BM25) and robotics (+24.7 / +26.2)
  *(established)*, and ahead of BM25 on ThT (+36.8, *established*); against flat dense on ThT the edge is +7.19 [−0.33, +14.76]
  *(suggestive, Holm p 0.067)*: on ThT a plain embedding search is already strong.
- **Our numbers are not below the paper's Qwen3.5-4B row** *(no difference, bounded: shortfalls larger than 0.0–2.7 points ruled out
  for all six runs)*; being *above* it (+3.7 to +6.5) is not established (suggestive for one run). The paper's value is treated as a
  constant here; its own uncertainty is unknown.

![Biology and robotics, released trees](figs/round4_bio_rob.png)

### 3.4 ThT: which part of the tree matters (rounds 2–5)

All twelve ThT trees and runs, against the reference B (iteration 20, 76 queries):

| run | what differs from B | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | label (nDCG@10 / Recall@100) |
|---|---|---|---|---|---|---|
| B | — (A's structure, 4B descriptions) | 40.69 | 65.84 | — | — | — |
| A | released descriptions | 38.98 | 64.38 | −1.71 [−6.62, +2.91] | −1.46 [−9.43, +6.58] | bounded (5.8) / bounded (8.1) |
| A2 | released descriptions, run seed 1 | 39.90 | 61.64 | −0.79 [−4.73, +3.05] | −4.20 [−11.98, +3.56] | bounded (4.1) / bounded (10.7) |
| D | released descriptions, calibrated beam | 38.04 | 64.38 | −2.65 [−6.81, +1.19] | −1.46 [−8.73, +6.00] | bounded (6.1) / bounded (7.7) |
| E | k-means bottom groups | 40.88 | 63.39 | +0.19 [−3.85, +3.93] | −2.44 [−10.84, +5.70] | bounded (3.2) / bounded (9.4) |
| G-cen | k-means top placement (centroids), A's shape | 41.27 | 61.89 | +0.58 [−4.37, +5.68] | −3.95 [−13.38, +5.04] | bounded (3.5) / bounded (11.6) |
| G-cen2 | G-cen, run seed 1 | 39.22 | 61.50 | −1.47 [−5.53, +2.39] | −4.34 [−14.14, +5.26] | bounded (4.9) / bounded (12.5) |
| H | k-means everywhere, A's shape and sizes | 37.19 | 60.71 | −3.50 [−11.18, +3.71] | −5.12 [−16.34, +6.03] | bounded (9.9) / bounded (14.7) |
| F | k-means top, regular depth-5 shape | 35.49 | 51.80 | −5.20 [−10.68, −0.40] | −14.04 [−23.46, −4.61] | suggestive / suggestive |
| C5 | k-means everywhere, regular depth 5 | 29.19 | 47.56 | −11.50 [−18.60, −4.95] | −18.28 [−29.79, −6.66] | **established** / suggestive |
| G-desc | k-means top placement on description embeddings | 29.09 | 45.44 | −11.60 [−20.09, −3.88] | −20.39 [−31.14, −9.76] | suggestive / **established** |
| C | k-means everywhere, regular depth 4 | 27.84 | 43.77 | −12.85 [−21.14, −4.88] | −22.07 [−33.11, −11.03] | **established** / **established** |
| R | random top placement, A's shape | 26.91 | 38.80 | −13.78 [−22.48, −5.30] | −27.04 [−39.69, −13.82] | **established** / **established** |

"bounded (X)" = no difference, bounded, loss > X ruled out. Sources: `report_pack/tables/1_tht_master.md`, `9_robustness.md`.

![Every ThT tree vs B, with the ingredients that differ](report_pack/figs/fig1_ndcg_vs_B.png)

**(a) Descriptions and search settings: no large effect** *(bounded)*. Released vs 4B-written descriptions (A − B: loss > 5.8 ruled
out), another run seed (A2 − A: loss > 2.2 ruled out) and a calibrated beam (D − A: loss > 3.2 ruled out). The embedding walker
agrees (B − A on description vectors +0.80 [−5.75, +7.66], *bounded*).

**(b) A plain k-means tree loses** *(established)*. C − B −12.85 nDCG@10, Recall@100 −22.07. C has the *same* oracle ceiling as A (94 /
100 / 100% of gold at N = 5 / 10 / 20), so it is reachable but not navigable: the walker leaves the gold path at the first level on
17 of 76 queries vs 2 for B *(established, exact McNemar, Holm p 0.002)*. Against the released tree itself, C − A is −11.14 nDCG@10
*(suggestive, Holm p 0.072)* and −20.61 Recall@100 *(established)*.

**(c) Leaf groups or upper levels? The upper levels** (round 3, a 2×2 design):

| effect (per-query contrast) | nDCG@10 [95% CI] | label | Recall@100 [95% CI] | label |
|---|---|---|---|---|
| k-means upper levels, main effect (F + C5 − B − E)/2 | **−8.44 [−14.05, −3.32]** | established | −14.94 [−22.68, −7.17] | established |
| k-means leaf groups, main effect (E + C5 − B − F)/2 | −3.06 [−6.86, +0.46] | suggestive | −3.34 [−10.14, +3.56] | bounded (9.2) |
| interaction C5 − F − E + B | −6.49 [−13.92, +0.27] | suggestive | −1.80 [−13.97, +10.42] | bounded (12.0) |
| depth 4 → 5 within the regular k-means shape (C5 − C) | +1.35 [−6.61, +9.46] | bounded (5.4) | +3.79 [−7.39, +14.65] | bounded (5.5) |

Under A's upper levels, k-means leaf groups cost at most 3.2 points (E − B, *bounded*). But F and C5 changed two things at once: *who*
sits together in the upper levels **and** the *shape* (a regular 22 / 252 / 738 / ~2,200 hierarchy with all documents at depth 5,
versus A's irregular hierarchy with documents at depths 3–5). Rounds 4–5 separated the two.

**(d) Placement or shape? (rounds 4–5).** G-cen keeps A's topology node for node and A's leaf groups; only the assignment of groups to
slots is redone by size-constrained k-means on the groups' document centroids. **G-cen − B = +0.58 [−4.37, +5.68]** *(bounded: loss >
3.5 ruled out)*, although only 46.5% of the document pairs that share a depth-1 subtree in A still do and all 258 upper descriptions
are new. Three controls bracket it:
- **Random placement (R, placebo):** same topology, same groups, slots filled at random → **R − B −13.78**, **R − G-cen −14.35**
  *(established on both metrics)*; first-level wrong turns 18 vs 2 *(established, Holm p 0.0002)*. The upper levels do real work, and
  k-means on centroids does it well.
- **Description-embedding placement (G-desc):** the same procedure clustering on the embeddings of the groups' 4B-written
  descriptions → G-desc − B −11.60 nDCG@10 *(suggestive, Holm p 0.108)*, **−20.39 Recall@100** *(established)*; G-desc − G-cen −12.18
  *(suggestive)*. Descriptions are good for an LLM to *read* but poor as *clustering features*.
- **Regular shape with the same k-means placement (F):** G-cen − F +5.78 [−1.11, +12.80] nDCG@10, +10.09 [+1.21, +19.19] Recall@100;
  with k-means leaf groups as well, H − C5 +8.00 [+1.81, +14.22]. Both point to A's shape beating a regular deep one, but neither
  survives correction *(suggestive)*.

**(e) A fully cheap tree with A's shape (H).** Every grouping, from the root to the leaf groups, by size-constrained k-means on document
embeddings, with A's topology and node sizes; all descriptions by the 4B model. **H − B −3.50 [−11.18, +3.71]** *(bounded, but only:
loss > 9.9 ruled out)*; H − G-cen −4.08 *(bounded: 11.2)*. H still borrows A's shape and node sizes from the LLM-built tree.

#### 3.4.1 Caveat: the reference B was described by the walker's own model

B's descriptions were written by Qwen3.5-4B, the same model that walks the tree. A walker may read text written by its own model
more easily (familiar phrasing and vocabulary), which would favour B whenever the other tree's descriptions come from a different
writer.
- **B is a fair reference for the cheap trees.** C, C5, E, F, G-cen, G-desc, H and R all carry descriptions written by the same 4B model
  with the same prompt (G-cen, G-desc and R reuse B's own leaf-parent descriptions), so any familiarity advantage is shared and the
  tree − B contrasts compare structure with the description writer held fixed.
- **A − B may lean towards B.** If the walker favours its own model's writing, A − B understates the value of the released
  descriptions, and finding 9 ("released vs 4B descriptions: at most 5.8 points") is best read as a bound on a comparison that is
  tilted towards B.
- **Check with the saved runs** *(post hoc, so suggestive)*: the three runs with released descriptions (A; A2 with another seed; D with
  the calibrated beam) all fall behind B between iterations 8 and 12 (after 10 iterations: A − B −4.99 [−9.59, −0.77], A2 − B −2.55
  [−6.71, +1.44], D − B −3.56 [−8.49, +0.69]) and recover by iteration 20 (A − B −1.71). The 95% CI excludes 0 at only 2 of 20
  iterations for A and 1 of 20 for A2 and D. The embedding walker reads the same descriptions with a different model
  (Qwen3-Embedding-0.6B) and shows no advantage for B at any iteration (A − B after 10 iterations −0.12 [−4.61, +3.72]; at 20 −0.80
  [−7.66, +5.75]). So B's descriptions are not better for a neutral reader, while the 4B walker gains from them mid-search: consistent
  with a same-model advantage, not established, and gone by the reported iteration 20. A second walker model (next steps) would settle it.
- **Biology points the other way** *(bounded)*: there, rewriting only the upper descriptions with the 4B model gives B-bio − HY −3.50
  [−8.10, +0.94] (loss > 7.3 ruled out), i.e. the 4B walker did not do better on its own model's text. Together with the embedding-walker
  check, this makes a strong same-model advantage unlikely, though a small one cannot be excluded.

![Released vs 4B descriptions by iteration](report_pack/figs/fig6_B_description_check.png)

### 3.5 Where and how the walker goes wrong

**Wrong turns.** Queries (of 76) by the depth at which the walker first misses every gold-path node:

![Wrong-turn depth by tree](report_pack/figs/fig2_wrong_turn.png)

| tree | depth 1 | depth 2 | depth 3 | depth 4 | none | reached ≥1 gold leaf-parent |
|---|---|---|---|---|---|---|
| B | 2 | 6 | 9 | 0 | 59 | 62 |
| G-cen | 3 | 9 | 5 | 5 | 54 | 59 |
| H | 5 | 8 | 5 | 4 | 54 | 55 |
| F | 2 | 9 | 7 | 10 | 48 | 48 |
| C | 17 | 9 | 6 | 0 | 44 | 44 |
| G-desc | 7 | 11 | 16 | 5 | 37 | 43 |
| R | 18 | 12 | 6 | 2 | 38 | 39 |

- **Bad placement shows up at the top** *(established for R and C: 18 and 17 first-level wrong turns vs 2 for B, exact McNemar, Holm p
  0.0002 / 0.002)*. G-cen, F and H do not take more first-level wrong turns than B *(bounded: excesses of more than 3–7 of 76 queries
  ruled out)*; C5 (8) and G-desc (7) are *suggestive*.
- The regular deep shape fails lower down: F leaves the gold path at depth 4, its leaf-parent level, on 10 queries, choosing among ~2.9
  near-identical sibling groups *(descriptive count; not tested)*.
- A wrong turn at depth 1 or 2 means no gold document can be reached, so those queries score 0 by construction.

**Iteration curves** *(post hoc, so suggestive)*. Mean nDCG@10 after each of the 20 iterations:

![LLM walker quality per iteration](report_pack/figs/fig4_iteration_curves.png)

| tree | − B after 5 iterations | − B after 10 | − B after 20 | gap change from 10 to 20 (positive = closes) |
|---|---|---|---|---|
| A | −0.36 [−5.95, +5.38] | −4.99 [−9.59, −0.77] | −1.71 [−6.62, +2.91] | +3.27 [+0.17, +6.61] |
| E | −5.80 [−12.71, +0.78] | −6.02 [−11.07, −1.44] | +0.19 [−3.85, +3.93] | +6.21 [+1.92, +11.11] |
| G-cen | −5.00 [−10.67, +0.39] | −5.22 [−9.56, −0.99] | +0.58 [−4.37, +5.68] | +5.80 [+1.64, +10.50] |
| H | −11.00 [−21.24, −1.10] | −11.24 [−19.17, −3.50] | −3.50 [−11.18, +3.71] | +7.73 [+3.59, +12.20] |
| F | −13.07 [−21.07, −5.26] | −7.36 [−13.87, −1.36] | −5.20 [−10.68, −0.40] | +2.16 [−2.45, +7.35] |
| C | −21.41 [−31.65, −11.77] | −19.84 [−28.28, −11.70] | −12.85 [−21.14, −4.88] | +6.99 [+2.30, +12.29] |
| R | −32.74 [−42.31, −23.60] | −27.36 [−35.73, −19.49] | −13.78 [−22.48, −5.30] | +13.59 [+7.41, +20.33] |

(`report_pack/tables/10b_vs_B_by_iteration.md`; all rows suggestive because the analysis was chosen after seeing the curves.)
- B reaches its final quality by about iteration 8–10; every other tree trails it after 10 iterations, and A, E, G-cen, H, C and R
  close part of the gap by iteration 20 (R the most, +13.6: best-first search can back out of a wrong branch, at a cost in
  iterations). F does not catch up and plateaus at 35.5.
- If this holds up, tree quality is partly *search speed*, and comparing trees only at N = 20 understates differences at smaller
  budgets. Part of "every tree trails B at 10" may come from B's own curve peaking at iteration 10 (41.7) and, for A/A2/D, from the
  same-model advantage discussed in §3.4.1.

### 3.6 How the labels were assigned, and how robust they are

Twenty-five ThT comparisons were reported across rounds 2–5, so some nominally significant results could be flukes, and "not
significant" is not the same as "no effect". `scripts/robustness.py` grades every comparison with the rules of §2.3
(`report_pack/tables/9_robustness.md` for family L, `9b_families.md` for the others; every line of `report_pack/claims.md` carries its label).

Family L at a glance (nDCG@10; Holm over 25 contrasts):

| outcome | contrasts (nDCG@10) |
|---|---|
| **established** | R − G-cen (Holm p 0.017), C − B (0.034), C5 − B (0.046), upper-levels main effect (0.048), R − B (0.048) |
| **established on Recall@100 only** | G-desc − B (0.015), C − A (0.009) |
| **no difference, bounded** (largest loss ruled out) | E − B (3.2), D − A (3.2), G-cen − B (3.5), A2 − B (4.1), G-cen2 − B (4.9), C5 − C (5.4), A − B (5.8), D − B (6.1), H − B (9.9), H − G-cen (11.2); noise checks A2 − A (2.2), G-cen2 − G-cen (5.5) |
| **suggestive** | F − B, G-cen − F, H − C5, G-desc − B (nDCG@10), G-desc − G-cen, C − A (nDCG@10), leaf-groups main effect, interaction |

- Three established results sit close to the threshold (C5 − B 0.046, R − B 0.048, upper-levels main effect 0.048). With an
  earlier 20-contrast family (without C − A, D − A and the round-3 effects) they were further from it (C5 − B 0.036, R − B 0.037);
  the conclusions do not change, but they are not far from the line.
- **Power:** with 76 queries the smallest reliably detectable difference (80% power) is 5.6–12.4 nDCG@10 points depending on the
  contrast; effects of 2–4 points cannot be resolved on ThT alone.
- Other families: all 12 placebo contrasts (E) are established; the LLM-vs-baseline contrasts (X) are established except ThT vs flat
  dense; the released-tree contrasts (P) and the comparisons with the paper (Q) are bounded; first-level wrong turns (W) are
  established for C and R. Round 6 (R6, E6, W6) is summarised in §3.7.

### 3.7 Round 6: does it replicate on biology?

<!-- ROUND6-START -->
**Design.** The same tree surgery on the released biology `hybrid` tree (HY: 57,359 passages, 2,055 leaf-parents, 430 upper nodes,
depth 6). All four new trees keep HY's leaf groups and their released descriptions; only the upper nodes (429, or 1,055 for F-bio) are
re-described by Qwen3.5-4B, so the four trees share one description writer and differ only in structure:

| tree | upper levels | replicates on ThT |
|---|---|---|
| **B-bio** | HY's own placement and topology (reference) | B |
| **G-cen-bio** | HY's topology; leaf groups placed by size-constrained k-means on centroids (7 of 430 splits stopped at the 50-round cap; 29% of depth-1 document pairs kept, vs 46.5% for ThT's G-cen) | G-cen |
| **R-bio** | HY's topology; leaf groups placed at random (seed 0; 8% of depth-1 pairs kept) | R |
| **F-bio** | regular shape (16 / 280 / 759 upper nodes, all leaf-parents at depth 4) placed by k-means on centroids | F |

Biology, all 103 queries, round-2 protocol, seed 0; GPUs 1 and 2, 23:57 on 6 December to 05:58 on 7 December; all four runs exit 0,
parse failures 0.6–1.4% of LLM calls. Labels: family R6 (6 LLM-walker contrasts), E6 (embedding walkers) and W6 (first-level wrong
turns), Holm within each.

**Results** (LLM walker, iteration 20; differences against B-bio [95% CI]):

| run | nDCG@10 | Recall@100 | nDCG@10 − B-bio | label | Recall@100 − B-bio | label |
|---|---|---|---|---|---|---|
| HY (released) | 59.76 | 76.53 | +3.50 [−0.94, +8.10] | bounded (B-bio − HY: loss > 7.3 ruled out) | +0.90 [−5.05, +7.18] | bounded |
| B-bio (reference) | 56.25 | 75.64 | — | — | — | — |
| G-cen-bio | 48.62 | 62.88 | −7.64 [−14.45, −0.95] | suggestive (Holm p 0.12) | −12.75 [−20.99, −4.58] | **established** |
| F-bio | 50.31 | 64.71 | −5.94 [−11.60, −0.27] | suggestive (Holm p 0.12) | −10.93 [−18.28, −3.74] | **established** |
| R-bio | 28.41 | 33.38 | −27.84 [−36.30, −19.34] | **established** | −42.25 [−51.33, −32.93] | **established** |

![Biology, round 6](figs/round6_bio.png)

**Side by side with ThT** (nDCG@10; `report_pack/tables/12_replication.md`):

| contrast | ThT | label | biology | label | pooled (exploratory) |
|---|---|---|---|---|---|
| G-cen − B (k-means vs reference placement) | +0.58 [−4.37, +5.68] | bounded (3.5) | −7.64 [−14.45, −0.95] | suggestive (Recall@100 established) | −2.33 [−6.34, +1.67]; Q = 3.69 |
| R − G-cen (random vs k-means placement) | −14.35 [−22.92, −6.22] | established | −20.21 [−29.36, −10.90] | established | −16.97 [−23.16, −10.77] |
| R − B (random vs reference placement) | −13.78 [−22.48, −5.30] | established | −27.84 [−36.30, −19.34] | established | −20.89 [−27.01, −14.77]; Q = 5.07 |
| G-cen − F (reference vs regular shape) | +5.78 [−1.11, +12.80] | suggestive | −1.70 [−8.40, +4.88] | bounded (7.3) | +1.84 [−2.97, +6.65] |
| F − B (regular shape vs reference) | −5.20 [−10.68, −0.40] | suggestive | −5.94 [−11.60, −0.27] | suggestive (Recall@100 established) | −5.54 [−9.36, −1.71]; Q = 0.04 |
| B − released descriptions | +1.71 [−2.91, +6.62] | bounded (5.8) | −3.50 [−8.10, +0.94] | bounded (7.3) | −1.07 [−4.39, +2.24] |
| seed 1 − seed 0 | −2.04 [−6.26, +1.83] | bounded (5.5) | −2.78 [−6.62, +0.79] | bounded (6.0) | −2.45 [−5.15, +0.26] |

Pooled = inverse-variance fixed-effect combination of the two subsets, labelled suggestive throughout; Q > 3.84 means the subsets
disagree at the 5% level (R − B: they agree on the direction but not the size).

![Same contrasts on ThT and biology](report_pack/figs/fig5_replication.png)

**Mechanism checks.**
- **Reachability** *(established, deterministic)*: with a perfect scorer all four biology trees put every gold document in the result
  set by N = 7–9.
- **Wrong turns** *(W6)*: R-bio leaves the gold path at the first level on 29 of 103 queries vs 5 for B-bio *(established)*;
  G-cen-bio and F-bio do not take more first-level wrong turns *(bounded: excess > 3 and > 2 queries ruled out)*. G-cen-bio loses
  lower down (wrong turns at depth 2 on 15 queries vs 9) and reaches a gold leaf-parent on 72 queries vs 85 for B-bio *(descriptive
  counts)*.
- **Embedding walkers** *(E6)*: R-bio loses with both node vectors *(established)*; G-cen-bio loses on description vectors in
  Recall@100 (−14.57, *established*) but not on centroid vectors (+1.96 nDCG@10, *bounded*); F-bio's description-vector Recall@100
  loss (−10.26) is *established*, its nDCG@10 changes are *bounded*. The cheap centroid walker therefore does not foresee the LLM
  walker's loss on G-cen-bio.
- **Cost:** upper-node descriptions 0.39–0.62 GPU-hours per tree; LLM runs 129–165 min.

**What round 6 says**
- **Placement matters on both subsets** *(established)*: random placement of the released groups costs 28 nDCG@10 points on biology
  (14 on ThT), mostly through first-level wrong turns.
- **k-means placement does not generalise** *(established loss in Recall@100 on biology; bounded no-loss on ThT)*: the "cheap placement
  matches the reference" result of round 4 holds on ThT only. On biology, k-means on centroids moved the groups further from the
  released placement and cost 12.75 Recall@100 points (7.64 nDCG@10, suggestive).
- **No shape effect on biology** *(bounded)*: with k-means placement in both, the reference shape and the regular shape tie
  (G-cen-bio − F-bio −1.70, loss > 7.3 ruled out); both lose recall against the reference.
- **The upper-node description writer matters little** *(bounded)*: B-bio − HY −3.50 (loss > 7.3 ruled out); the 4B walker did not
  gain from its own model's upper descriptions here (§3.4.1).

**Explanation, not a finding** (why bottom-up tied hybrid in round 4 while G-cen-bio lost recall in round 6;
`results/round6/placement_similarity.md`, `scripts/placement_similarity.py`): both have cheap upper levels and agree with hybrid equally
at depth 1 (adjusted Rand index 0.25 each), but at depth 2 bottom-up stays close to hybrid (0.44) and G-cen-bio does not (0.24); depth 2
is where G-cen-bio's walker goes wrong (15 wrong turns vs 9) and where it spreads a query's gold over more subtrees (1.24 vs 1.19 hybrid,
1.14 bottom-up). Bottom-up chose its own shape (root 8, 64 nodes at depth 2, documents at depths 4–6) and carries 3072-dimensional
embeddings of an unnamed model, whereas G-cen-bio had to fill hybrid's exact slot sizes from Qwen3-Embedding-0.6B centroids; the likely
reason is the quality of the mid-level grouping (embedding and freedom to size clusters), not whether an LLM built the upper levels.
<!-- ROUND6-END -->

### 3.8 Cost (measured; not graded)

| item | measured cost |
|---|---|
| grouping by k-means (any tree here) | 8 s – 10 min on CPU |
| descriptions for a whole ThT tree (≈ 2,400–3,200 internal nodes) | 2.17–2.46 GPU-hours on one RTX A4000; ≈ 6.1–6.6M prompt and 3.5–4.0M generated tokens |
| descriptions for the upper nodes only (258 nodes) | 0.22–0.32 GPU-hours |
| scaling | ≈ 9.2–9.4 GPU-hours per 100k documents (paper: ~6 h per 100k for its top-down build, different model and hardware) |
| one LLM-walker run, ThT, 76 queries | 2,963–2,964 LLM calls; 10–17M prompt and 1.6–2.2M generated tokens; 105–157 min (one outlier at 243 min, H, unexplained) |
| descriptions for the biology upper nodes only (round 6: 429 or 1,055 nodes) | 0.39–0.62 GPU-hours |
| one LLM-walker run, biology / robotics, all queries | 129–165 / 182–244 min |
| whole project through round 6 | ≈ 87 GPU-hours (Parts 1–3: 10.4; round 2: 17.2; round 3: 13.3; round 4: ≈ 24; round 5: ≈ 11.4; round 6: ≈ 11.2) |

Regular-shape trees (F, C5) used ~37% fewer prompt tokens per run than B (smaller slates): a cheaper search, but at a loss in quality.

---

## 4. Synthesis: what makes a good tree for this LLM walker

1. **The tree's job is navigation, not coverage** *(established)*. Every tree makes every gold document reachable well within the
   budget (§3.1); what differs is whether the LLM, reading node descriptions, takes the right branch early (§3.5).
2. **The upper levels carry the value, through placement** *(established, both subsets)*. Destroying the placement of the released
   tree's own groups costs 14 (ThT) and 28 (biology) points, and plain regular k-means trees lose 11–13 on ThT; the round-3
   upper-levels effect is −8.4.
3. **Cheap placement is not a safe substitute** *(bounded on ThT; established loss on biology)*: size-constrained k-means on the
   groups' document centroids, in the reference shape, cost at most 3.5 points on ThT (G-cen), but lost 12.75 Recall@100 points on
   biology (G-cen-bio), where it also moved the groups further from the released placement (29% of depth-1 document pairs kept vs
   46.5% on ThT). The released bottom-up tree, also cheap, tied hybrid; §3.7 gives a likely explanation (mid-level grouping).
4. **Cluster on document content, not on generated summaries** *(established on Recall@100; suggestive on nDCG@10)*: the same
   placement fed with description embeddings (G-desc) loses as much as a plain k-means tree.
5. **Bottom groups are forgiving** *(bounded)*: k-means regrouping under good upper levels costs at most 3.2 points (E).
6. **Descriptions need not come from a frontier model** *(bounded, with the §3.4.1 caveat)*: Qwen3.5-4B with the paper's prompt is
   within 5.8 points of the released descriptions, for about 2.2 GPU-hours per 24k documents.
7. **Shape is not shown to matter** *(suggestive on ThT; bounded no-effect on biology)*: on ThT the released irregular shape beat
   regular deeper shapes with grouping held fixed (G-cen − F, H − C5), but not significantly, and on biology the two k-means trees tie
   (G-cen-bio − F-bio −1.70, loss > 7.3 ruled out).
8. **A good tree may mainly be a fast tree** *(suggestive)*: differences are largest early in the search and shrink by iteration 20.
9. **Practical reading of the evidence:** spend LLM calls on the upper levels rather than on the bottom groups or on
   descriptions. k-means bottom groups (bounded) and descriptions from a small open model with the Figure 13 prompt (bounded) are
   cheap and safe; k-means upper levels worked on ThT but not on biology, so a cheap tree should be checked against the LLM-built one
   (and against a random-placement placebo and an oracle) before it is trusted, ideally at several iteration budgets. H shows a fully
   cheap tree can come within the bound of the LLM-built one on ThT, but it borrowed A's shape and node sizes.

---

## 5. Relation to the LATTICE paper

**What reproduces.** With an open 4B model on one GPU, LATTICE is not below the paper's open-model level on all queries (biology
56.97–59.76 vs 53.3; robotics 36.32–37.81 vs 31.8; *bounded*). The paper's claim that the tree matters is supported: trees with the
same documents differ by up to 14 nDCG@10 points *(established, R − B)*.

**What does not reproduce, or cannot be tested.**
- The Table 4 gap (bottom-up below top-down) is **not** seen between the released bottom-up and hybrid trees on biology and robotics
  *(bounded: they tie)*. The released files include neither the paper's top-down tree for these subsets nor a bottom-up tree for ThT,
  so Table 4 itself cannot be re-run, and its numbers come from Gemini-3-Flash, not an open model.
- Where such a gap could come from *(suggestive)*: a bottom-up tree whose upper levels are organised by clustering generated
  summaries (like G-desc), by plain k-means where that fails (biology, G-cen-bio), or in a regular deep shape (like C or F) loses
  5–13 points here; a bottom-up tree with good upper placement would not (the released bottom-up trees share their leaf groups with
  hybrid and tie with it).

**Paper vs code mismatches** (details in `RESULTS.md` "Mismatches"): the search beam uses raw, not calibrated, scores (tested: no
large effect, D − A bounded); calibration is weighted least squares with per-slate offsets; the vLLM path sends no temperature and
its schema key is ignored by current vLLM (fixed by a default-off patch from round 2 on); the paper names different search and
summary models in different sections; the released tree names differ from the paper's.

---

## 6. Limitations and threats to validity

- **One LLM.** Every LLM result uses Qwen3.5-4B in non-thinking mode. A stronger model might navigate poor trees better (shrinking tree
  effects) or exploit good descriptions more; the paper's tree comparison used Gemini-3-Flash.
- **The reference shares the walker's model** (§3.4.1). Fair for the cheap-tree comparisons; A − B may lean towards B.
- **Sample size.** ThT has 76 queries; differences below 6–12 nDCG@10 points cannot be detected reliably; several contrasts (H − B,
  shape) remain loosely bounded or suggestive. Three established results are close to the Holm threshold.
- **Family definitions.** The labels depend on which comparisons form a family. The families were fixed before grading and include
  every reported comparison, but rounds were designed sequentially, partly in response to earlier results.
- **One tree per recipe.** Each construction (k-means seed 0, random permutation seed 0) was built once; run-to-run noise was measured
  (seed-1 reruns A2, G-cen2, HY2) but not tree-to-tree variation of the same recipe.
- **Two subsets, which disagree.** Rounds 2–5 are on ThT; round 6 repeats the placement and shape contrasts on biology, where
  k-means placement loses and the shape effect is absent. Robotics was not used for tree surgery. Which subset is typical is open.
- **Borrowed structure.** H and the G trees copy A's shape (and H its node sizes) from an LLM-built tree.
- **Patched runner.** From round 2 on, `run.py` ran at temperature 0 with an enforced output schema (default-off patch).
- **Harness equivalence.** The oracle and embedding walkers drive LATTICE's own classes; equivalence to `run.py` was checked by code
  correspondence, not by a joint run.
- **Comparison with the paper** treats the paper's numbers as constants and uses our runs on the same queries.
- **One unexplained timing outlier.** H's LLM run took 243 min against 105–157 for the other ThT runs; quality numbers are unaffected.

---

## 7. Next steps (ranked by value per GPU-hour)

1. **A second walker model** (an 8B-class model in FP8, or thinking mode) on B, A, G-cen and R: settles the same-model question
   (§3.4.1) and tests whether tree sensitivity shrinks with a stronger walker.
2. **Budget experiment** (≈ 5 GPU-h per tree): B, G-cen, H and R with N = 40, to test the speed reading (§3.5) directly.
3. **Tree-to-tree variance** (≈ 4.5 GPU-h per tree): rebuild H and G-cen with k-means seeds 1–2.
4. **A stand-alone shape rule:** an H-like tree whose shape comes from a simple rule instead of copying A.
5. **Why k-means placement failed on biology but not on ThT:** compare how far each placement moved from the released one (29% vs
   46.5% of depth-1 document pairs kept), where G-cen-bio's walker goes wrong (depth 2: 15 vs 9 queries for B-bio), and whether a
   less disruptive placement (e.g. moving only the lowest upper level) recovers the loss.
6. **Robotics replication** of the placebo and k-means placement (≈ 4 GPU-h per tree).

---

## 8. Reproducibility

- **Versions:** LATTICE @ `d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7`; trees HF `quicktensor/lattice-bright-trees` @
  `65694bf4756e802a9402e55eff4bd83240a4ab11`; BRIGHT `xlangai/BRIGHT`; environment freezes, the runner patch and all seeds in `versions/`.
- **Regenerating the numbers:** `cd scripts && python build_report_pack.py` rebuilds every table, figure and `claims.md` in
  `report_pack/` from the saved per-query metrics (CPU only, under a minute; it first reruns `robustness.py`, which assigns the labels).
  `python round6_report.py` rebuilds the biology replication; `python fill_results.py` regenerates `RESULTS.md` from its template.
- **Every LLM run** has a directory `results/part3/<subset>_<tree>_n<queries>_Qwen_Qwen3.5-4B_<tag>/` with the exact command, wall
  time and token counts; per-query metric pickles and search trees are copied (gzipped) to `results/part3/run_outputs/`.
- **Trees** built here are in `repo/trees/BRIGHT/<subset>/tree-<version>.pkl`; build scripts `scripts/build_*.py`, statistics in
  `results/round*/build_*.json`.
- **Local only:** everything is committed in a local git repository (no remote); a copy of the scripts and reports is in
  `~/lattice_trees_backup`.

---

## Appendix A. Glossary

| term | meaning |
|---|---|
| leaf / document | a BRIGHT document (or passage); the leaves of the tree |
| leaf-parent | an internal node whose children are all documents (holds a "bottom group") |
| upper nodes | internal nodes above the leaf-parents |
| description | the natural-language summary on an internal node, shown to the LLM |
| slate | the list of items (a node's children plus calibration items) the LLM scores in one call |
| iteration | one round of expanding the B = 2 best frontier nodes; N = 20 iterations per query |
| oracle | a perfect scorer (100 if a node's subtree contains gold, else 0) driving LATTICE's search |
| embedding walker | LATTICE's search driven by cosine similarity instead of the LLM |
| placement | which groups are put under which upper nodes |
| shape / topology | number of levels and of children per node, ignoring which documents are where |
| centroid | normalised mean of the document embeddings under a node |
| paired bootstrap CI | 95% interval of the mean per-query difference between two runs, resampling queries |
| family | a set of comparisons corrected together for multiple testing |
| Holm correction | step-down adjustment of p-values within a family |
| established / bounded / suggestive | the evidence labels (§0, §2.3) |
| loss ruled out | minus the lower end of the 90% CI: a larger loss is rejected by a one-sided test at 5% |
| MDE | minimum detectable effect at 80% power |
| wrong turn | the shallowest depth at which the walker opened none of the nodes on the gold paths |

## Appendix B. Tree catalogue

**theoremqa_theorems** (23,839 documents; 76 queries)

| tree (version) | built by | internal nodes / leaf-parents | documents at depths 3 / 4 / 5 | descriptions |
|---|---|---|---|---|
| A (`top-down`) | released (LLM top-down) | 2,421 / 2,162 | 1,139 / 20,588 / 2,112 | released |
| `top-down-after-dynamic-updates` | released | as A; 1% of documents moved | ≈ as A | released (identical) |
| B (`top-down-redesc`) | A's structure | 2,421 / 2,162 | as A | Qwen3.5-4B, all 2,420 rewritten |
| C (`kmeans`) | hierarchical k-means, 22 / 252 at depths 1–2, leaf groups ≤ 31 | 2,476 / 2,201 | all at depth 4 | Qwen3.5-4B |
| E (`td-kmleaves`) | A's upper levels; documents regrouped by k-means inside each grandparent | as A | as A | Qwen3.5-4B |
| F (`kmupper-tdleaves`) | A's leaf groups; k-means upper levels 22 / 252 / 738 | 3,175 / 2,162 | all at depth 5 | Qwen3.5-4B (all) |
| C5 (`kmeans-d5`) | C's leaf groups; upper levels as F | 3,214 / 2,201 | all at depth 5 | Qwen3.5-4B (all) |
| G-cen (`g-cen`) | A's topology and groups; size-constrained k-means placement on centroids | as A | 655 / 20,477 / 2,707 | B's leaf-parent descriptions; 258 upper rewritten |
| G-desc (`g-desc`) | as G-cen, clustering on description embeddings | as A | 661 / 20,558 / 2,620 | as G-cen |
| H (`h`) | A's topology and node sizes; all groupings by size-constrained k-means on documents | as A | as A | Qwen3.5-4B, all 2,420 |
| R (`r`) | A's topology and groups; random placement (seed 0) | as A | 647 / 20,586 / 2,606 | B's leaf-parent descriptions; 258 upper rewritten |

**biology** (57,359 passages; 103 queries)

| tree | built by | upper nodes / leaf-parents | descriptions |
|---|---|---|---|
| HY (`hybrid`) | released | 430 / 2,055 | released |
| BU (`bottom-up`) | released; same leaf groups as HY | 425 / 2,055 | released |
| B-bio (`hy-b`) | HY's structure | 430 / 2,055 | released leaf-parents; upper by Qwen3.5-4B |
| G-cen-bio (`hy-gcen`) | HY's topology; k-means placement on centroids | 430 / 2,055 | as B-bio |
| R-bio (`hy-r`) | HY's topology; random placement (seed 0) | 430 / 2,055 | as B-bio |
| F-bio (`hy-f`) | regular shape 16 / 280 / 759, leaf-parents at depth 4 | 1,056 / 2,055 | as B-bio |

## Appendix C. Where things are

| what | where |
|---|---|
| this report | `STUDY_REPORT.md` |
| full results with every table and command | `RESULTS.md` (generated from `scripts/RESULTS.template.md`) |
| 10-line summary per round | `SUMMARY.md`, `SUMMARY_round2.md` … `SUMMARY_round6.md` |
| numbers and figures for the write-up | `report_pack/` (`tables/`, `figs/`, `claims.md`: every finding with label, number, CI, n, run IDs, source) |
| evidence grading | `results/robustness/` (`evidence.json`, `tht_contrasts.md`, `families.md`, `b_caveat.md`, iteration analyses) |
| original plan, next steps | `PLAN.md`, `NEXT.md` |
| per-run outputs | `results/part3/*/`, `results/part3/run_outputs/` |
| logs | `logs/` |

## Appendix D. How this work was done

**Who did what.** The research question, the experiment specifications and the constraints came from the author, who reviewed each
round's report before approving the next. All hands-on work was done with **Claude Code** (Anthropic's agentic coding tool; model
Claude Opus 5.5), working in a terminal on the lab's shared GPU server between 2 and 7 December 2026. Only open models were used,
served locally (no paid APIs); git stayed local (never pushed).

**Run with Claude Code**
- *Setup:* reading the LATTICE paper and code and writing `PLAN.md`; the two Python environments; cloning the code at a fixed commit;
  downloading the released trees (with a pickle-safety scan) and the Qwen3.5-4B and Qwen3-Embedding-0.6B weights; recording versions
  and seeds.
- *Experiments:* Parts 1–3 and rounds 2–6: every tree construction (C, E, F, C5, G-cen, G-desc, H, R and the four biology trees of
  round 6), every description build with Qwen3.5-4B, every oracle, embedding-walker and LLM-walker run, the default-off runner patch
  (temperature, structured outputs, run seed, calibrated beam), and scheduling on the shared GPUs (detached jobs, deadline stoppers).
- *Analysis scripts:* everything in `scripts/` (tree builders `build_*.py`, `describe_tree.py`, `sim_walker.py`, `embed.py`,
  `part1_diagnostics.py`, `baselines.py`, `wrong_turn.py`, the round reports, `robustness.py`, `build_report_pack.py`, `fill_results.py`,
  and the `run_*.sh` drivers).
- *Statistics:* paired bootstraps, the 2×2 effects, the evidence labels (families, permutation tests, Holm, one-sided bounds, McNemar
  tests), the iteration analyses and the pooled estimates.
- *Figures and tables:* every PNG in `figs/` and `report_pack/figs/`, every table in `report_pack/tables/`, and `claims.md`.
- *Writing:* `RESULTS.md` (template and generator), the `SUMMARY*.md` files, `NEXT.md`, `README.md`, and the draft of this report
  (written on 6–7 December; the labels, the §3.4.1 caveat and this appendix were added on 7 December at the author's request).

**Decisions made by the author** (from the author's messages)
- *2 December:* the question and its framing (why does bottom-up lose in the paper's Table 4?); the subsets (biology, theoremqa_theorems,
  robotics); the three-part design (Part 1 diagnostics with a seeded placebo and an oracle ceiling; Part 2 embedding walker with
  description and centroid vectors plus flat dense and BM25; Part 3 LATTICE with an open model); plan first, with stop points; the
  constraints (open models only, no paid APIs, at most 2 GPUs, disk under 40 GB, 8-hour job limit, logs, recorded seeds, never invent
  numbers, report mismatches instead of forcing them); the outputs (figures, `RESULTS.md`, `NEXT.md`, 10-line summaries). In plan mode:
  use the released trees (hybrid standing in for top-down), a new vLLM environment, and Qwen3.5-4B (bf16, non-thinking).
- *3 December (round 2):* all 76 ThT queries; first-50 baselines with paired CIs and the BM25 label; structured outputs, temperature 0
  and seeding, recorded as deviations; runs A, A2 (noise floor), B (4B-rewritten descriptions), C (k-means tree), D (calibrated beam,
  default-off flag); the Figure 13 prompt first, with the 150-word prompt approved as fallback, the same for B and C.
- *4 December (round 3):* the wrong-turn analysis and its definition; trees E, F and C5; the 2×2 effects, interaction and C5 − C, with the
  note that F and C5 also change shape; the rule for reading C5 − C (under ~4 points → grouping); planning biology and robotics with the
  released trees, with seed-1 runs only near the noise level; aops on hold; backups; no push.
- *5 December (round 4):* the shape-control trees G-cen and G-desc (exact topology, size-constrained k-means on centroids vs description
  embeddings, upper descriptions only) and the G-cen − F contrast; biology and robotics on all queries with the seed-1 rule.
- *6 December (round 5):* trees H and R, the contrasts H − G-cen and R − G-cen, G-cen with a second seed if time allowed; GPU limits and
  deadlines; the contents of `report_pack/`; the request for this report and for extra work overnight.
- *7 December:* commit locally; the three evidence labels and the rule that the headline uses only established and bounded findings;
  the B-description caveat and how to check it; this appendix.

**Decisions made by Claude Code** (within the author's specifications; listed so they can be reviewed)
- *Technical:* vLLM 0.19.0 (the GPU driver supports CUDA 12.4; newer vLLM needs CUDA 13); server flags after an out-of-memory start-up;
  description retries (3 before the fallback prompt), the 300-token cut per child, concurrency and timeouts; the k-means algorithms
  (capacity-constrained assignment; exact sizes via linear assignment or a linear program; round caps); how C was matched to A (12 extra
  splits) and F's depth-3 count (738, a geometric mean); implementation details of the wrong-turn analysis; the exact thresholds of the
  seed-1 rule (written in `NEXT.md` before the runs).
- *Analyses added without being asked:* the H − C5 contrast; the evidence grading (families, permutation tests, Holm, one-sided bounds,
  minimum detectable effects), including the operational rules behind the three labels; the comparison with the paper's Table 2; the
  McNemar tests on wrong turns; the iteration analyses; the pooled estimates.
- *Round 6:* the biology replication (B-bio, G-cen-bio, R-bio, F-bio, including F-bio's shape rule, and the E6 / W6 test groups) was
  proposed and launched by Claude Code on the night of 6–7 December in answer to "what extra can you do"; the author then asked for it
  to be reported.
- *The wording and structure of this report*, including which findings are summarised where.
