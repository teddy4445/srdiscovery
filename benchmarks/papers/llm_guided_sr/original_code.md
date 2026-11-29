# LLM-guided SR original code: what was ported, and what the code actually does

Source: `https://raw.githubusercontent.com/bilgesi/SR-LLM-Integration/main/`, fetched
2026-11-29 by path (no commit hash; files are pinned by SHA-256). Licence: Apache-2.0 (`LICENSE`). Ported text and logic are attributed in the
module docstrings (`knowledge/llm/prompts.py`, `evaluation/tree_distance.py`,
`benchmarks/generators.py::llm_sr_physics`).

## Ported

| Original | Here |
|---|---|
| `src/run_main_claim.py::generate_synthetic_data` (m, r, h, air_res, t; 500 samples; constants A = k = 1, phi = 0, alpha = 0.1, x = 0, omega = 2 pi; 1% Gaussian target noise) | `generators.llm_sr_physics(system=ball_drop|shm|wave)`, `llm_sr/*.yaml` |
| `src/llm_models.py` prompt (### ROLE / METRICS / FEW-SHOT / TASK, `Context:` block) | `PromptTemplate(version="original-v1")` |
| `src/run_prompt_sensitivity.py` context strings A–H | same variants; B uses the generator's real column descriptions (see finding 6) |
| `parse_llm_response` (last list, clip to [0, 1], mean, 0.5 on failure) | `reply_format: original` (failures flagged `fallback_neutral`, counted) |
| model IDs, 4-bit NF4 loading, greedy decoding, 128 new tokens | `MODEL_PRESETS`, `TransformersProvider(load_in_4bit=True)` |
| `src/expression_tree.py` distance | `original_llm_sr_distance` (bug-compatible, documentation only) and `expression_tree_distance` (the metric as the paper defines it; reported in every structure evaluation) |

## Findings (differences between the paper and the code)

1. **The LLM score never reaches the symbolic regression.** `GAWeightOptimizer.
   _loss_function` calls `sr_model.fit(X, y)` without the weights, scores the finished
   equation with `w1·MSE + w2·(1 − LLM) + w3·complexity`, and uses that only to rank weight
   vectors. The reported equation comes from a fresh `sr.fit(X, y)` after the weight GA.
   The selected equation therefore cannot depend on the LLM (apart from RNG state). This
   repository implements what the paper describes: the LLM penalty is part of the
   objective inside search (`coupling_mode: in_search`).
2. **DEAP sees only the first feature.** `DEAPModel.fit` replaces `X` by `X[:, 0]` (mass)
   when there is more than one column, so it cannot express v = sqrt(2 g h).
3. **Engine settings differ from Table 1.** Code: 8 generations/iterations for all three
   engines (paper: 50); DEAP cxpb 0.6, mutpb 0.3 (paper: 0.05, 0.01); gplearn
   parsimony 5e5 and stopping criterion 5e4; PySR standardises X, so its equations are in
   standardised units.
4. **The tree-distance parser truncates at function calls.** The ground-truth strings
   parse to `v`, `x` and `E0 * exp`; gplearn's `add(mul(X0, X1), 0.5)` parses to `add`.
   The distance is an unnormalised sum, while the paper defines a normalised value in
   [0, 1] with 0 = identical — and the tables then describe 1.00 as a perfect
   reconstruction.
5. **The sensitivity scripts do not implement the noise studies.**
   `run_data_sensitivity.py` repeats the prompt loop (no noise levels, no sample-size
   changes, no biased noise); `run_prompt_sensitivity.py` treats the `(X, y)` tuple from
   `generate_synthetic_data` as a DataFrame and would raise before any LLM call.
6. **Prompt B describes columns that are not in the data** (e.g. `spring_const`,
   `amplitude`, `E0` for the generated m, r, h, air_res, t).
7. **Sample count:** the paper text says ~50,000 samples per case; the code generates 500.

## File hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `LICENSE` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| `README.md` | `c7b9d17ccd8a7647f9df96a6f01001521c3404207fb6caa048e46dc85e6ab74a` |
| `src/constants.py` | `ca8a1d72bc323d790883a2cdec5a81bb8975d697ff6207094cf242fd62447588` |
| `src/expression_tree.py` | `6ca63a38869eed8c316499ab256be45732252947e47a2c333260910980e78fa5` |
| `src/ga_weight_optimizer.py` | `d78ab42c6e727bcbe41dcfe4b936bedf60e1b80251dc7dee247ac6774da5659d` |
| `src/llm_models.py` | `48e020aa810bf2c83b185cdfd7e33b277ff60dfdc3f928a5d5178ec9e8a5fb02` |
| `src/plot_secondary_results.py` | `3892f6eb4c479a05381f295031b5546a14282386562ee436c6db9039a893008d` |
| `src/run.py` | `c1de51439c0bd4329e18ae73a48e97f86af7be4c374315afbf12c86b5f13d297` |
| `src/run_data_sensitivity.py` | `63722d54ae9f1efbd199db4249efc1d3c6ca47f873d3976d2794ff3e7fddadc4` |
| `src/run_main_claim.py` | `34453190c356503cd0607d835ae61a0d6291f440abbb2b8170ff304b18ceaf64` |
| `src/run_prompt_sensitivity.py` | `06e00d1c031d928e0afda44d6bd22114ed9b7d3544d7303f60ec00982ccedac0` |
| `src/sr_models.py` | `030d8b5015bc825df6576b591da0865dab24757c3b7a871abf75244c9f79e4b4` |
