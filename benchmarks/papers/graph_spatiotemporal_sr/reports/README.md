# Table and figure mappings

| Paper | Study (`study.yaml`) | Report artefact |
|---|---|---|
| Table 3 (MAE / R² / ETD, tabular vs dual per engine) | `table3` | `summary.csv`, `paired_tests.csv` (representation: dual vs tabular), `trials.csv` (ETD per trial in `metrics.parquet`, metric `expression_tree_distance`) |
| Fig. 4 (noise robustness, σn ∈ [0, 0.05]) | `noise` | `summary.csv` by noise; `uncertainty.csv` |
| Appendix noise (Student-t, impulsive, drift) | `noise_types` | `summary.csv` by `noise_type` |
| Fig. 5 (data efficiency) | `data_efficiency` | `summary.csv` by `train_fraction` |
| Figs. 6–7 ((σn, K) landscapes) | `landscape` | `landscape.csv` (grid per problem × representation) |
| Table 4 (raw vs latent compactness / silhouette) | every study | `diagnostics.csv` (`compactness_raw/latent`, `silhouette_raw/latent`) |
| Table 7 (symmetry and BC/IC consistency) | every study | `diagnostics.csv` (`symmetry_violation`, `bc_ic_residual`; 0 = consistent) |
