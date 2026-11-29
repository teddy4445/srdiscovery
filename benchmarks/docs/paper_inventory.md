# Paper and backend inventory

Source of truth for what each paper workflow needs before parity can be claimed.
Extracted from the eight papers (text extraction with `pdftotext`, 2026-11-28). "Not pinned" means the value must be recovered from the original
code or authors before a `paper` profile can be declared. Implementation status of
each item is tracked in `paper_coverage_audit.md`; work-package status in `status.md`.

Run profiles (all recipes): **smoke** = small deterministic CPU fixture;
**reference** = controlled cross-method benchmark on shared splits and budgets;
**paper** = published settings, pinned environment, original data where licensed.

## Paper register

### `scimed` — SciMED (Keren, Liberzon, Lazebnik; Sci. Rep. 13:1249, 2023)

| Field | Value |
|---|---|
| Source | `liron_simon.pdf`; doi:10.1038/s41598-023-28328-2; code https://github.com/LironSimon/SciMED (commit **not pinned**) |
| Licence / access | Article CC BY 4.0. Code licence not yet checked. Data synthetic (settling sphere generator in appendix/repository). |
| Method components | (1) GA wrapper feature selection over user feature groups with AutoML (TPOT) fitness; (2) AutoML model used to enrich the data domain ("extrapolation") with stability/acceptance criteria; (3) GA-based SR repeated runs with consensus fraction χ; (4) Las Vegas (LV) SR over full binary trees with adaptive candidate sampling and coefficient fitting. Five knowledge insertion points: feature groups, loss function, feature weights, candidate sampling strategy, structural constraints. Table 1 lists hyperparameters/defaults. |
| Experiments | A: linear relation, scarce noisy data. B: linear relation among 33 features (feature selection). C: non-linear with noise, prefactor = g. D: one essential feature missing → AutoML–SR gap alert. E: 12 noisy features, 4 needed; compared with AI Feynman and GP-GOMEA (12 h forced termination). F: experiment E × all 2^5 = 32 knowledge combinations, 20 iterations each, success rate and normalised time (Fig. 4). G: noise on inputs/target/both, A and C, n = 100 repetitions per level (Fig. 5). |
| Splits / seeds | Experiment A 75/25 train/test; others 104 samples split 80/20 (Methods). Seeds not reported. "Most repeated outcome" taken as the system result. |
| Expected outputs | Fig. 3 (AutoML predicted vs true), Table 2 (MAE, MSE, R², t-test p for AutoML / GA-SR / LV-SR), Table 3 (target vs found equations for SciMED, AI Feynman, GP-GOMEA), Fig. 4, Fig. 5, Table 4 (settings A–E). |
| Ambiguities | Exact t-test acceptance rule and thresholds; Table 2 caption says A–D while the text says A–E; TPOT version and time budgets; LV sampling schedule; generator constants per experiment. |

### `llm_guided_sr` — LLM knowledge integration (Taskin, Xie, Lazebnik; Sci. Rep., 2026)

| Field | Value |
|---|---|
| Source | `llm_sr.pdf`; doi:10.1038/s41598-026-35327-6; code https://github.com/bilgesi/SR-LLM-Integration (commit **not pinned**) |
| Licence / access | Article CC BY 4.0; code licence not checked. LLM weights: Falcon-7B, Mistral-7B, Llama-2-7B (Llama 2 is gated). |
| Method | Composite loss (Eq. 1) = fit error + tree size + LLM plausibility term c = 1 − (c1 + c2 + c3)/3 from dimensional consistency, simplicity and physical realism scores returned as a three-element list; temperature 0; "###"-delimited prompt; early stop when best composite loss improves < 0.1% over three generations. |
| Engines | DEAP-GP (crossover 0.05, mutation 0.01, tournament 3, max depth 8), gplearn (strong parsimony), PySR (Huber loss, complexity penalty); population 100, 50 generations for all; operators + − × ÷ exp log sin cos (Table 1). |
| Experiments | 3 systems (free fall, simple harmonic motion, damped EM wave) × 3 engines × 3 LLMs (+ no-LLM controls), n = 25 repetitions; ~50,000 samples per case; noise 1% of signal std by default. Prompt study A–H (B columns, C experiment description, D ground truth, E–H combinations); D, F, G, H disclose the answer. Zero-mean noise study 1–5% on features/target/both (Table 3). **Biased noise study** (µ = 1% of feature mean) 1–5% (Table 4). |
| Metrics | MAE, MSE, R² (reported as 1 − R²), expression-tree "distance" where 1.00 denotes perfect reconstruction (behaves as a similarity). |
| Expected outputs | Tables 1–4, Figs. 1–2. |
| Ambiguities | Exact weighting of terms in Eq. 1 per engine; whether the LLM term is applied in-search for all three engines (PySR custom loss is pointwise unless a full objective is used); tree-distance definition and direction; text typos ("three pre-trained LLM models (DEAP, Falcon, and Mistral)"); parse-failure policy not stated. |

### `graph_spatiotemporal_sr` — table to graph (Lazebnik, Liberzon; Sci. Rep., 2026)

| Field | Value |
|---|---|
| Source | `table_to_graph.pdf`; doi:10.1038/s41598-026-53882-w; code/data from the corresponding author on request (**not in hand**) |
| Licence / access | Article CC BY 4.0. Code and generators unavailable publicly. |
| Method | Spatial + temporal graph from space–time observations; self-supervised GCN encoder/decoder with reconstruction and temporal-consistency losses; encoder frozen; per candidate: simulate, align on node set, encode; objective Eqs. 3–7 = raw signal/derivative error + node-embedding difference + MMD + λ·size + symmetry/invariance penalty + boundary/initial residual. Cost model Eqs. 8–9. |
| Engines (Table 1) | gplearn, PySR, SINDy, FLEXPDE-SR, SciMED, EQL, DSR, AI-Feynman, GP-SR, Symbolic PINN. Exact implementations/versions of FLEXPDE-SR, GP-SR, Symbolic PINN, EQL, DSR **unidentified**. |
| Systems (Table 2, Table 5 features) | Hooke, Stefan–Boltzmann, harmonic oscillator, Duffing, heat equation, Burgers, capacitor charging, Beer–Lambert, delayed logistic, Mackey–Glass; K = 1000 runs per system. |
| Experiments | (1) tabular vs dual per engine (Table 3: MAE, R², ETD, mean ± sd over 10 datasets); (2) Gaussian noise σn ∈ [0, 0.05] (Fig. 4); (3) data efficiency (Fig. 5); joint (σn, K) landscapes (Figs. 6–7); appendix: heavy-tailed, impulsive and bias/drift noise (Table 6), raw vs latent structure (Table 4), physical consistency checks (Table 7). |
| Ambiguities | Data-efficiency protocol: Methods say training data reduced "from 100 to 10% … in ten linearly spaced intervals", Results say K varied 200–1000. Engine coupling of the graph term per engine (in-search vs rerank) not stated per engine. |

### `ried` — Reconstruction-Informed Equation Discovery (Ilani, Lazebnik; manuscript)

| Field | Value |
|---|---|
| Source | `Gilad_master___Symbolic_Regression_Reconstruction_Under_Partial_Observability.pdf` (no DOI); supplementary code referenced ("All data is generated from the supplementary code") — **not in hand** |
| Licence / access | Unknown. |
| Method | Algorithm 1: partition experiments; fit normalisation on training only; gated static/dynamic encoder with masked recovery, temporal prediction, static consistency and gate sparsity; adaptive latent dimensionality; repeated-SR validation; backward latent elimination with tolerance δ (Algorithm lines 21–28). Practical estimators compared: PINN, UKF, Gaussian HMM (temporal), GMM (events). |
| Systems | Falling ball with quadratic drag ("ball drop"; hidden Cd, m, r, v), damped pendulum (hidden L, c, θ, ω), 1-D two-body collision (hidden masses). Appendices: Lorenz, logistic map. |
| Engines | PySR, gplearn (population 1000, 100 generations, Table 2), SINDy (polynomial degree, extra functions in Table 2). |
| Experiments | Observed-only and full-information controls; single, pair and triple masks; Table 3 (MAE, held-out R², TED); Fig. 5 (TED vs hidden features), Fig. 6 (R² vs TED), Fig. 7 (static vs dynamic), Fig. 8 (robustness: samples, hyperparameters); Tables 4–5 / Figs. 9–11 (Lorenz, logistic map with recursive forecasting); Table 6 / Fig. 12 (tolerance sensitivity, δ/δ0 ∈ {0, …, 50}); Table 7 / Fig. 13 (Gaussian noise with frozen clean-trained encoder); Table 8 / Fig. 14 (representative pair/triple masks). |
| Ambiguities | **Tolerance conflict**: §3.5 δ0 = 0.05; appendix δ0 = 0.005 "taken from the retrieved reference code". Tables report *literal* tree edit distance. "Reproducible pilot realization" scope vs full study. |

### `physics_diffusion_enrichment` — PhysLDM (De Reuver, Tóth, Lazebnik; arXiv:2606.00988v1)

| Field | Value |
|---|---|
| Source | `2606.00988v1.pdf`; code/data https://github.com/simondereuver/PGDM (commit **not pinned**) |
| Licence / access | Preprint; repository licence not checked. Requires torch; GPU for paper profile. |
| Method | 3-D VAE (stride (1,2,2)); conditional latent diffusion with EDM σ parameterisation (N = 1000 levels, σmin 0.02, σmax 10), Heun sampling; residual physics corrector trained on cached decoded fields (Algorithm 1); per-track configs (Table 1). |
| Tracks | Heat conduction (Fourier flux; SR on gradient/flux samples), incompressible Navier–Stokes (vertical momentum; staggered packing), moving single-mass gravitational potential (transformed potential law). |
| Experiments | Retain N ∈ {2, 4, 8, 16} real frames; arms Real-only, Real+LDM, Real+PhysLDM; SR DEAP/gplearn/PySR (Table 2); n = 30 source sequences × c = 5 seeds = 150 paired runs per sparsity level and SR model (Table 3); synthetic-only LDM vs PhysLDM (Table 4); field fidelity and physical validity (Table 5). |
| Ambiguities | Checkpoints and exact corrector weights per track; which conditioning maps encode target-relation information (prior leakage). |

### `particle_interface_closure` — delayed oscillatory closure (Lazebnik et al.; Mach. Learn.: Sci. Technol. 7 055004, 2026)

| Field | Value |
|---|---|
| Source | `teddy_alex_p.pdf`; doi:10.1088/2632-2153/ae9c8b; code not stated public |
| Licence / access | Open-access article. **Data restricted**: commercially sensitive; on reasonable request. 321 trajectories (236 water–salt, 85 water–glycerol). |
| Method | §3.2: density-profile fit (Eq. 6), interface interval Ih, entry time t0, smoothed local least-squares differentiation, minimum acceptance rules, V2 estimate, recovery tolerance εV = 0.05, retention time τr = trec − t0, classes minimum (272) / bouncing (40) / no-minimum (9). §3.3: SR via **SciMED with the dual-data-representation workflow**; features y, V, ρ(y), ρp, ν1, ν2, a, g, h, N, τ = max(0, t − t0); operators + − × ÷ exp sin cos; J = RMSE_val + λcΩ + λpPphys with Pdim, Pfar, Phom, Pdiss, Pbounce; Ω with operator weights; admissibility filter then lowest-complexity Pareto expression. §3.4: trajectory-level coefficient calibration; Abaid baseline. §3.5 statistics. |
| Appendices | A: classification and retention-time algorithm. B: SR reproducibility (population 500, 50 generations; 20 seeds; Table 7 repeated searches; Table 8 sensitivity incl. 70/30, 80/20, 90/10 splits). C: calibration and coefficient robustness. |
| Ambiguities | λc, λp, α1–α5 and operator weights (Appendix B); exact smoothing window; Abaid baseline parameterisation. |

### `boosting_distillation` — GBM to SR (Shmuel, Lazebnik, Glickman; IEEE Access 14, 2026)

| Field | Value |
|---|---|
| Source | `gbm_to_sr.pdf`; doi:10.1109/ACCESS.2026.3657793; code/data "available upon request" (**not in hand**) |
| Licence / access | Article CC BY-NC-ND 4.0. Datasets: wildfire danger index + 10 UCI/Kaggle datasets (versions **not pinned**). |
| Method | Teacher (XGBoost via TPOT, 15 min default; RF and KNN alternatives) trained on the training split; student SR fitted on original features against the teacher's **in-sample** training predictions; direct SR on the same split as baseline. |
| Experiments | 80/20 splits repeated **50 times** per dataset; QLattice/Feyn main SR, gplearn (50 generations, parsimony 0.01) and PySR robustness; teacher time 1, 5, 10, 15, 20 min; RF/KNN teachers; paired t-tests on per-run RMSE differences; prediction-response surfaces (wildfire). |
| Ambiguities | "1000 evaluations" vs 11 datasets × 50 repetitions; dataset preprocessing/target choices. |

### `hidden_layer_distillation` — NN activation distillation (Shmuel, Koren, Glickman, Lazebnik; Neural Comput. Appl. 38:243, 2026)

| Field | Value |
|---|---|
| Source | `distillation_sr_nn.pdf`; doi:10.1007/s00521-026-12067-2; code not stated public |
| Licence / access | Article CC BY 4.0. 20 public tabular datasets (appendix); versions **not pinned**. |
| Method | MLP 2 × 32 ReLU, linear output, MSE, Adam lr 0.2, batch 128, 300 epochs; one SR model per final-hidden-layer neuron from original inputs; symbolic layer frozen; output layer refit with SGD lr 0.01, 100 epochs. |
| Experiments | 20 datasets × 10 random 70/30 splits; Feyn (complexity limit 20), PySR (30 populations, 30 iterations, 600 s, + − × /), gplearn defaults; compare teacher, direct SR, symbolic-layer model; Wilcoxon signed-rank on per-run improvements paired by dataset and seed; A.1 representative example. |
| Ambiguities | Adam learning rate 0.2 is unusually high (confirm); gplearn "default settings" version-dependent; whether activations are taken pre- or post-ReLU. |

## Backend register

| Backend | Papers | Package / source | Version | Coupling modes needed | Status here |
|---|---|---|---|---|---|
| native GP (`native_gp`) | reference engine for all | this repository | 0.1.0.dev0 | native_fit, in_search | implemented, contract-tested |
| Las Vegas (`las_vegas`) | scimed | this repository | 0.1.0.dev0 | native_fit, in_search | implemented |
| PySINDy (`sindy`) | ried, graph | `pysindy` (extra `sindy`) | 2.1.0 tested | native_fit | adapter implemented; export parity tested (integration job) |
| gplearn | llm, ried, diffusion, gbm, nn, graph | `gplearn` | 0.4.3 tested (scikit-learn 1.9.1) | native_fit; rerank | adapter implemented; exports `gp_div`/`gp_log`/`gp_inv` (0.001 threshold) |
| PySR | llm, ried, diffusion, gbm, nn, graph | `pysr` + Julia | not pinned | native_fit; rerank (Julia full objective not wired) | adapter implemented, tested with a fake backend; live run pending (needs Julia; CI `integrations/pysr` job) |
| DEAP | llm, diffusion | `deap` | 1.4 tested | native_fit, in_search | adapter implemented; same NumPy primitives |
| Feyn / QLattice | gbm, nn | `feyn` (Abzu; licence terms) | not pinned | native_fit | missing; **distinct from AI-Feynman** |
| AI-Feynman | scimed, graph | `aifeynman` | not pinned | native_fit | missing |
| GP-GOMEA | scimed | `pyGPGOMEA` / original C++ | not pinned | native_fit | missing |
| TPOT (AutoML) | scimed, gbm | `tpot` (extra `automl`) | not pinned | fitness/teacher | teacher wrapper written, untested |
| XGBoost / RF / KNN | gbm | `xgboost`, scikit-learn, NumPy | sklearn 1.9.1 tested | teacher | k-NN (core) and RF tested; XGBoost wrapper untested |
| EQL | graph | implementation unidentified | — | — | unresolved source |
| DSR | graph | implementation unidentified (e.g. `dso`) | — | — | unresolved source |
| GP-SR | graph | implementation unidentified | — | — | unresolved source |
| Symbolic PINN | graph | implementation unidentified | — | — | unresolved source |
| FLEXPDE-SR | graph | implementation unidentified | — | — | unresolved source |
| Falcon-7B / Mistral-7B / Llama-2-7B | llm | Hugging Face weights | revisions not pinned | LLM scorer (`TransformersProvider`) | provider code written, untested; gated downloads. CI uses the `HeuristicProvider` stand-in via replay |

## CPU reference stand-ins

Implemented so the mechanisms can be tested on CPU without downloads. Each is a
documented deviation until the paper-scale component exists behind an extra.

| Paper component | Stand-in | Why |
|---|---|---|
| GCN encoder (graph) | `graphs.encoder.GraphAutoencoder` (autograd, dense normalised adjacency) | PyTorch not used yet |
| Gated static/dynamic encoder (RIED) | `reconstruction.gated_encoder` (autograd) | same |
| PINN reconstructor (RIED) | `reconstruction.pinn` (autograd, per-trajectory network) | same |
| 3-D VAE (PhysLDM) | `enrichment.PCALatent` | same; also keeps the smoke run in seconds |
| Latent denoiser (PhysLDM) | `enrichment.LatentDenoiser` (MLP with EDM preconditioning) | same |
| Trained residual corrector (PhysLDM) | `enrichment.PhysicsResidualCorrector` (optimisation-based projection) | no cached decoded fields to train on |
| LLM plausibility scores | `HeuristicProvider` + replay fixture | model weights not downloaded; gated weights |
