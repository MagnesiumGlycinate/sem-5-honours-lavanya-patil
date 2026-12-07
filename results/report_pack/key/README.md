# report_pack/key

Only the files the STUDY_REPORT.md headline uses. Regenerate with `cd scripts && python build_report_pack.py && python build_key.py`.

- fig1_ndcg_vs_B.png: every ThT tree vs B, nDCG@10 with 95% CI, by ingredient changed (headline 3, 4, 5, 7, 8, 9, 10, 13)
- fig2_wrong_turn.png: where the ThT walker leaves the gold path (headline 3, 4)
- fig3_oracle_ceiling.png: oracle ceiling vs iterations, A, C, F, G-cen (headline 1)
- fig5_replication.png: the same contrasts on ThT and biology (headline 3, 7, 9, 14)
- 1_tht_master_key: rows B, A, D, E, G-cen, H, C5, C, G-desc, R
- 11_bio_replication_runs_key: rows HY, B-bio, G-cen-bio, F-bio, R-bio
- 5_description_cost_key: rows B, E, G-cen, H, C5, C, G-desc, R, B-bio, G-cen-bio, F-bio, R-bio

Labels for every comparison are in ../claims.md and in the label columns of the tables.
