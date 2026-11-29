# External engines: plan for AI Feynman, GP-GOMEA, DSR and FLEXPDE-SR

Status: **documented, not implemented.** EQL and Symbolic PINN are native
engines (`eql`, `pinn_sr`); GP-SR maps to `native_gp` / `deap`. The engines below
cannot be installed into the core environment and need either an isolated runtime or an
identification of the code.

## 1. Container bridge (AI Feynman, GP-GOMEA, DSR)

**Problem.** AI Feynman compiles Fortran and pins an old scientific stack; GP-GOMEA needs a
C++ build (Armadillo, Boost); DSR (`dso`, Petersen et al.) pins TensorFlow 1.x on Python
3.6–3.7. None can share an environment with the core package.

**Design.** The adapters in `src/srdiscovery/search/adapters/external.py` already speak a
JSON-in/JSON-out protocol and are tested against a fake backend. Add a bridge backend:

1. `ExternalBridge(image=..., runtime="docker" | "conda", env_name=...)` writes the
   training problem (`variables`, `X`, `y`, grammar, budget, seed) to a temporary
   directory as JSON + `.npy`, runs `docker run --rm --network none -v tmp:/io <image>
   srbridge-<engine> /io/problem.json /io/result.json` (or `conda run -n <env>`), and reads
   back candidate expressions in each engine's native string form plus the engine's own
   predictions on the training rows.
2. The adapter converts expressions with the existing SymPy path and keeps the
   export-parity check (`export_parity_max_abs`) against the engine's predictions.
3. Every trial manifest records the image digest (`docker image inspect --format
   '{{.Id}}'`) or the conda lock hash; the planner marks the engine `unavailable` with a
   reason when the runtime or image is missing (same mechanism as optional extras).
4. Coupling: `native_fit`; `rerank` with a Python objective over the returned candidate
   list. In-search objectives are impossible across the process boundary (DSR's reward
   could take a Python callback only inside its own process).

**Images** (`docker/engines/<engine>/Dockerfile`, built and pushed by CI):

| Engine | Base | Pin | Entry point |
|---|---|---|---|
| AI Feynman | `python:3.8-slim` + `gfortran` | `aifeynman==2.0.7` | `srbridge-aifeynman` (writes the Pareto file `results/solution_*` as candidates) |
| GP-GOMEA | `ubuntu:22.04` + `libarmadillo-dev libboost-all-dev` | commit of `marcovirgolin/GP-GOMEA` | `srbridge-gpgomea` (`pyGPGOMEA.GPGOMEARegressor`, `get_model()` strings) |
| DSR | `python:3.7-slim` | commit of `dso-org/deep-symbolic-optimization`, `tensorflow==1.14` | `srbridge-dsr` (Pareto front from `dso` logs) |

**CI.** A separate `integrations-containers` workflow builds the images (cached by
Dockerfile hash), runs `tests/contracts` against each with `SRDISCOVERY_ENGINE_BRIDGE=docker`,
and fails if export parity exceeds 1e-6. Core CI is unaffected.

**Fallback.** If GP-GOMEA cannot be built reproducibly, `pyoperon` (pip-installable C++
GP) can serve as a second fast GP engine, labelled as a substitute, never as GP-GOMEA.

**Acceptance test.** `pytest tests/contracts -k "aifeynman or gpgomea or dsr"` with the
bridge enabled: each engine returns at least one candidate on the contract problem, export
parity < 1e-6, and the trial manifest holds the image digest.

## 2. FLEXPDE-SR (unidentified)

**Problem.** The table-to-graph paper lists "FLEXPDE-SR" as a baseline without a citation
or code link; no public package of that name could be identified.

**Plan.**

1. Ask the authors (request drafted in `pending_inputs.md`, item 1) for the code or the
   reference.
2. Until then, the closest documented method for noisy PDE identification is weak-form
   SINDy (PySINDy `WeakPDELibrary`). It can be added as engine `weak_sindy` (PDE mode of
   the graph workflow, field coordinates required like `pinn_sr`), clearly named as
   itself: it must **not** be reported as FLEXPDE-SR.
3. Acceptance test for `weak_sindy`: recovers `u_t = 0.1 u_xx` on the heat fixture with
   2% noise within 5% coefficient error.
