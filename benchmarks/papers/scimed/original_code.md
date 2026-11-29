# SciMED original code: what was ported and how it was pinned

Source: `https://raw.githubusercontent.com/LironSimon/SciMED/master/`, fetched
2026-11-29. The files were fetched by path, without a commit hash, so every file used is pinned by
SHA-256 below. Licence: MIT, Copyright (c) 2022 Teddy Lazebnik
(`LICENSE`, SHA-256 `427b92810183146d2a314fd3c3af52e170cda22ebfc0b614f344495d61ebeeac`),
compatible with this repository's MIT licence. Re-fetch and compare the hashes before relying on a port.

## Ported (with deviations)

| Original | Here | Deviation |
|---|---|---|
| `data_generators/constant_acceleration_data_generator.py` + `experiments/exp_constant_acceleration.py` (ranges a 5–9, t 0–10, v0 0–20, 400 samples, 2% noise, 2-decimal rounding) | `generators.scimed_constant_acceleration`, `scimed/exp_a` | seeded `default_rng` instead of the global RNG; test size 0.75 as in `utills/consts.py` and Table 4 (the Methods text says 75/25 train/test) |
| `data_generators/steady_free_fall_with_drag_data_generator.py` (cases 1, 2, 2-with-guess, 3; `N_frequency_generator.py`) | `generators.scimed_settling` (`case` D, C, C_guess, B), `scimed/exp_b..exp_d` | same; dimensionless column names made identifier-safe (`gd_V2` for `g*d/V**2`, `Num1_11` for `1Num_11`); column order and the 9 feature groups follow the original sort |
| case-2 noise: **one** relative factor `1 ± U(0, 2%)` for the whole dataset | same (`noise_factor` in metadata) | — (note: this biases the prefactor instead of scattering samples) |
| `utills/fitness_methods.better_symbolic_reg_fitness` = MSE + MAE + max(y − ŷ) | `LossObjective("mse_mae_max")` | — |
| `utills/result_tracker.py`: EBS runs if mean t-test p < 0.8 **or** no equation repeats in 60% of GA-SR runs | `FeatureGroupSearchConfig(gate_rule="t_test_or_consensus")` | t-test on the validation partition (original: all rows, including test) |
| `algo/equation_brute_search.py`: all full binary trees with n nodes, ops add/sub/mul/div, feature leaves, `a·f + b` calibration | `LasVegasTreeSearch(enumeration="exhaustive", size_range=...)` | above `n_samples` the space is sampled uniformly by shape and labels (`space_capped`) |
| `algo/genetic_algorithm_symbolic_fit.py` parsimony grid (list of values) | `FeatureGroupSearchConfig(ga_parsimony=[...])` | best value chosen on validation (original: on all rows) |
| `algo/multi_tpot_analysis.py` (TPOT, 5-fold) | `automl: {model: tpot}` (TPOT ≥ 1.0 API) | original used TPOT 0.x (`generations`, `population_size`); TPOT 1.x is time-budgeted |

## Not in the original repository

- **Experiment E** (f5 = 0.125 h1 h2 h3² h4², 12 features): `paper_exp_runner.py` routes
  the "drag force" run to case 3, and no generator exists. `scimed_exp_e` is
  reconstructed from Table 3 and the experiment-F text.
- **Domain enrichment with synthetic samples** (Table 4: r = 7.5, κ = 3, τ samples): the
  original pipeline trains TPOT but never generates synthetic rows. `enrichment:
  {distribution: radius, radius: 0.075}` implements the paper's description.
- **Experiment G noise levels**: not stated; the recipe uses 1, 2, 5, 10, 20%.

## Behaviours worth knowing

- The original GA-SR and EBS refit on **all** rows (train + test) before reporting; this
  repository never fits on the outer test partition.
- A two-sample t-test compares means only, so the 0.8 p-value gate rarely fails for
  equations with an intercept (affine calibration matches the mean). The consensus gate
  is what usually triggers the Las Vegas component.

## File hashes

| File | SHA-256 |
|---|---|
| `README.md` | `babb4a0daffed9b5a1e6e8300155bf44e98324a6f68cd5646b2a530a53e9ab7c` |
| `algo/ebs/eq.py` | `6523b7f6b300d95892634b740a6dcef83a982508ea3e32a7ac7ec236b99123d9` |
| `algo/ebs/eq_functions.py` | `2242df26c543254d460ad37c9539dc3c71c1f1eb11aa55fc428d451aeb02f859` |
| `algo/ebs/eq_node.py` | `ae68efda906237c852577ecd7c2bf0abc6c650e7067a1d3d5c0d78d7d9f09fe5` |
| `algo/equation_brute_search.py` | `2e1dda7ff9333a7a7e76ac2ba4979deb2088581a533f60c2ffb3a4829646b9ef` |
| `algo/gene.py` | `cd53449810d512af0b8bfc22b281b4890a3f590b1e791fd82fb475153f6329e4` |
| `algo/genetic_algorithm_feature_selection.py` | `9a97c217ab47a4949d43f69c275fb3e258e1db3f9021077eb595e85c22455af6` |
| `algo/genetic_algorithm_symbolic_fit.py` | `435801190d5774f283b3cb176c154f8e6f591ca39de0a6d68c5054d0dd98da6c` |
| `algo/multi_tpot_analysis.py` | `a1b7e1295fdef52a7e6cee268e0275fa1651a787472ef69ec96c0c651e02e423` |
| `algo/operators/crossover.py` | `bb41819c48f4bec4b85784c198e220f5f6424abd4bc788221fa395190fe5fab5` |
| `algo/operators/fitness.py` | `8c52c020743c289f755543e1dad5205ec60d1f6a0ebf1c066313e71636ecf0fa` |
| `algo/operators/mutation.py` | `78e82987203e47e90e07a02cf3233794043a4f8290a8737177cd7f692f407e9a` |
| `algo/operators/next_generation.py` | `bb5cfb8af61ede53044c0b630d4ad270591e96ec40aaca56e92bec3fdde496b5` |
| `algo/population.py` | `6f4d014a521e266bd7dc7b33bc713510147d70bf5a7537e82b5c7cb27617d484` |
| `data_generators/N_frequency_generator.py` | `2387abd5e03e175a2ef4f3584ca0ef9f5723900f7f66b371f92f91cedc743434` |
| `data_generators/constant_acceleration_data_generator.py` | `a2d8cb1ba97adbed7fb57294f675d14652715a1a52a67a58f2b0f89af2da154e` |
| `data_generators/steady_free_fall_with_drag_data_generator.py` | `c6a37bfba55f149873e4a6e9cfa1d539a38a152037774d58aa787f50e53a5043` |
| `experiments/exp_constant_acceleration.py` | `6e537218d6de3bd65feb85650e99a0b9b7d33de3b0a507dec873c5cbb40d8c36` |
| `experiments/exp_steady_free_fall_with_drag.py` | `f31f8ec10de98fb63754201e02b571b57e217b68d86ad3f12bb42cca8e948b4f` |
| `experiments/exp_steady_free_fall_with_drag_case_1.py` | `7ab76c866ee54c3f26f344d147ff15feb6636e9205be145db96dabe9525cfec9` |
| `experiments/exp_steady_free_fall_with_drag_case_2.py` | `21686b9068ccccc32914fd54bc210e10ca632799050d643c17f40cec34d1c14b` |
| `experiments/exp_steady_free_fall_with_drag_case_2_with_educated_guess.py` | `42d2e96693f8d22694f123f0f5547af352dc5c2f9dc826eda4beb3f59c6a2272` |
| `experiments/exp_steady_free_fall_with_drag_case_3.py` | `aac54276cf8f3b6b0272f27e5cbd85d96774e442586fb2c17c5ede04ac9f0625` |
| `paper_exp_runner.py` | `3e42cf082bfa0b27a7231c233d1da3b80036b4998564260c15d0ff77b27ca975` |
| `requirements.txt` | `356bc1edbe76c4be61fdeac817857983035ecc62be00b74c321d86e856e6f183` |
| `utills/consts.py` | `d1a690028dec7c7dadfb606f23c348e654fcaa48cc215cc53feed2ce0f4df268` |
| `utills/fitness_methods.py` | `a7b01908e8d13b5161120a20915f794af0e1a58f64a31fe9750c5511943c8504` |
| `utills/logger_config.py` | `fb1b29d5de542953f0822e4e03d18683f4f2413efa7d439b98fda30437e9e98a` |
| `utills/plotter.py` | `acffe354d2f95ee3444814ad2ca34d5751cb28fadb071aaf82869f0a5c3087fa` |
| `utills/result_tracker.py` | `61a9b496fd1e231bc4e0e16963280dd6338a6fcbbf15ce306b90191f29f0561b` |
| `utills/symbolic_regression_to_latex_text.py` | `fed79f0cbdf7c93c5cf7ba4eefac9fa4cd0ba1cee440ed9806fc2410e8a2e685` |
| `utills/tpot_results_extractor.py` | `f620a168813f16696aad0ba6b43328e001b3169c62d29cf1c966845bb55b4601` |
