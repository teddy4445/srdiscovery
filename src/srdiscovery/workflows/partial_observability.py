"""Partial-observability workflow (after RIED): mask hidden variables, optionally reconstruct latents, then SR.

Arms
----
* ``reconstruction="full"`` – full-information control (no mask applied);
* ``reconstruction="none"`` – observed-only control (direct SR on observed);
* ``reconstruction="gaussian_mixture"`` – independent events;
* ``reconstruction="gaussian_hmm"`` – ordered trajectories.

Availability boundary: the masked columns are removed before the
reconstructor and the search see the data; their clean values are passed
only to evaluation (``eval_extra``) so the reference law can be evaluated.
The reconstructor is fitted on training rows only. The fitted latent
transform is stored in ``EquationModel.transform`` and can be re-applied to
observed data after reload with ``apply_model_transform``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..data.masks import MaskSpec
from ..data.schema import ObservationSet
from ..data.split import SplitPlan
from ..expressions.ast import Expr
from ..expressions.models import EquationModel
from ..reconstruction import RECONSTRUCTORS, add_latents, reconstructor_from_dict
from .direct import DiscoveryResult, SearchSettings, run_direct

ARMS = ("full", "none", "gaussian_mixture", "gaussian_hmm", "gated_encoder", "ukf", "pinn")
LEARNED = ("gaussian_mixture", "gaussian_hmm", "gated_encoder", "ukf", "pinn")
#: Named latent-elimination tolerances (``delta`` may also be given as a number).
DELTA_VARIANTS = {"loose": 0.05, "strict": 0.005}


def run_partial_observability(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    target: str,
    mask: MaskSpec,
    reconstruction: str = "none",
    reconstruction_options: Mapping | None = None,
    settings: SearchSettings | None = None,
    reference: Expr | None = None,
    reference_source: str = "none",
    structure_rtol: float = 0.05,
    side_information: list[str] | None = None,
    latent_selection: Mapping | None = None,
    clean_observations: ObservationSet | None = None,
    support_sample_ids: list[str] | None = None,
    static_latents: str | list[str] = "auto",
    forecast: Mapping | None = None,
) -> DiscoveryResult:
    """``side_information``: observed columns the reconstructor may use but the
    symbolic search may not (recorded in the availability boundary).

    ``clean_observations`` (noise-robustness protocol): the
    noise-free version of ``obs`` (same samples). The reconstructor is fitted on its
    masked training rows and then frozen and applied to the noisy observations; SR and
    latent selection are refitted on the noisy data; test metrics use the clean target.

    ``support_sample_ids`` (support/query protocol): static
    latents are averaged over each group's support rows and held fixed on its query rows;
    search, selection and evaluation use the query rows only. ``static_latents``:
    ``"auto"`` (gated encoder: its static ``zs*`` latents; other reconstructors: all) or an
    explicit list. ``forecast`` (``{"state", "next", "abs_tol", "cap"}``) adds recursive
    forecasts from each test group's first query state (``forecast_horizon``: steps until
    the absolute error first exceeds ``abs_tol``, right-censored at ``cap``)."""
    opts = dict(reconstruction_options or {})
    noise_protocol = None
    if clean_observations is not None:
        if not np.array_equal(clean_observations.sample_ids, obs.sample_ids):
            raise ValueError("clean_observations must hold the same samples as obs")
        test_rows = split.mask(obs, "test")
        y = obs.columns[target].copy()
        y[test_rows] = clean_observations.columns[target][test_rows]
        from dataclasses import replace as _replace

        obs = _replace(obs, columns={**obs.columns, target: y})
        noise_protocol = {"encoder_trained_on": "clean", "encoder_frozen": True,
                          "test_target": "clean", "search_and_selection": "noisy"}
    if reconstruction == "full":
        observed, hidden = obs, {}
        applied = MaskSpec("full", ())
        fit_source = clean_observations
    else:
        observed, hidden = mask.apply(obs)
        applied = mask
        fit_source = mask.apply(clean_observations)[0] if clean_observations is not None \
            else None
    side = [c for c in (side_information or []) if c in observed.columns]
    inputs = [v for v in observed.ids_with_role("input") if v not in side]
    transform = None
    rec_info: dict = {"arm": reconstruction}
    data = observed
    plugin = reconstruction not in ARMS
    if plugin:
        from ..plugins import registry

        if reconstruction not in registry.names("srdiscovery.reconstructors"):
            raise ValueError(f"unknown reconstruction {reconstruction!r}; built-in arms {ARMS}, "
                             "or register a srdiscovery.reconstructors plugin")
    if reconstruction in LEARNED or plugin:
        if plugin:
            from ..plugins import registry

            cls = registry.load(reconstruction, "srdiscovery.reconstructors")
        else:
            cls = RECONSTRUCTORS[reconstruction]
        if cls.requires == "ordered_trajectories" and observed.layout != "trajectory":
            raise ValueError("gaussian_hmm needs trajectory-structured observations")
        if reconstruction in ("ukf", "pinn"):
            from ..reconstruction.physics_models import is_declared_system

            if is_declared_system(opts.get("model", "")):  # hidden quantities come from the mask
                opts["model_options"] = {**dict(opts.get("model_options") or {}),
                                         "hidden": list(applied.hidden)}
        features = list(opts.pop("features", None) or [v for v in inputs + side if v != target])
        if target in features:
            raise ValueError("the reconstructor may not use the target as a feature")
        from ..cache import content_key, fitted

        fit_obs = fit_source if fit_source is not None else observed
        train_mask = split.mask(fit_obs, "train")
        cols = sorted(set(features) | set(fit_obs.columns))
        key = content_key(f"reconstructor:{reconstruction}", {"features": features, **opts},
                          *[fit_obs.columns[c] for c in cols], fit_obs.sample_ids,
                          fit_obs.group_ids if fit_obs.group_ids is not None else [],
                          train_mask)
        rec = fitted(key, lambda: cls(features=features, **opts).fit(fit_obs, train_mask))
        data, latents = add_latents(observed, rec)
        inputs = inputs + latents
        transform = {"kind": "latent_reconstruction", "latent_variables": latents,
                     "reconstructor": rec.to_dict()}
        rec_info.update({"latents": latents, "fit": getattr(rec, "fit_info", {}), "features": features,
                         "fitted_on": "train" if fit_source is None else "train (clean, frozen)"})
    support_info = None
    if support_sample_ids is not None:
        sup = np.isin(data.sample_ids, list(support_sample_ids))
        lat = list(transform["latent_variables"]) if transform else []
        if static_latents == "auto":
            static = [v for v in lat if v.startswith("zs")] if reconstruction == "gated_encoder" \
                else lat
        else:
            static = [v for v in lat if v in static_latents]
        from dataclasses import replace as _rep

        cols = dict(data.columns)
        gid = data.group_ids
        for v in static:
            arr = cols[v].copy()
            for g in np.unique(gid):
                m = gid == g
                s_rows = m & sup
                if s_rows.any():
                    arr[m] = float(np.mean(arr[s_rows]))
            cols[v] = arr
        data = _rep(data, columns=cols).subset(~sup)
        hidden = {k: np.asarray(v)[~sup] for k, v in hidden.items()}
        support_info = {"protocol": "support_query", "support_rows": int(sup.sum()),
                        "query_rows": int((~sup).sum()), "static_latents_from_support": static}
    if latent_selection and transform:
        sel = backward_latent_elimination(
            data, split, target=target, base_inputs=[v for v in inputs
                                                     if v not in transform["latent_variables"]],
            latents=list(transform["latent_variables"]), settings=settings, **dict(latent_selection))
        rec_info["latent_selection"] = sel
        inputs = sel["base_inputs"] + sel["retained"]
        transform["retained_latents"] = sel["retained"]
    res = run_direct(data, split, target=target, inputs=inputs, settings=settings,
                     reference=reference, reference_source=reference_source,
                     structure_rtol=structure_rtol, eval_extra=hidden, transform=transform)
    if forecast:
        res.metrics += _forecast_metrics(res, data, split, dict(forecast))
    res.kind = "partial_observability"
    res.details.update({
        "mask": applied.to_dict(), "reconstruction": rec_info,
        **({"noise_protocol": noise_protocol} if noise_protocol else {}),
        **({"support_query": support_info} if support_info else {}),
        "availability": {"search_variables": inputs, "hidden_from_search": list(hidden),
                         "side_information_reconstruction_only": side,
                         "hidden_routed_to": "evaluation_only" if hidden else None},
    })
    return res


def backward_latent_elimination(data: ObservationSet, split: SplitPlan, *, target: str,
                                base_inputs: list[str], latents: list[str],
                                settings: SearchSettings | None = None, delta: float | None = None,
                                delta_variant: str | None = None, reps: int = 2,
                                cost: str = "validation_nmse",
                                required_improvement: float | None = None) -> dict:
    """Greedy latent elimination: repeated-SR validation cost J(A); remove the
    least useful latent while its removal raises J by less than ``delta``; finally
    keep latents only if ``J(A*) < J(empty) - required_improvement`` (default ``delta``).

    ``cost``: ``validation_nmse`` (mean validation NMSE over ``reps`` fits) or
    ``appendix`` (``J = MAE_val / s_y,train + 0.01 C / 20 + 0.01 |A|``,
    with required improvement 0.005 over direct SR unless given)."""
    from dataclasses import replace

    from .._seeding import derive_seed

    if delta is None:
        from .._deprecations import resolve

        delta = DELTA_VARIANTS[resolve("delta_variant", delta_variant or "strict")]
    cost_kind = cost
    if cost_kind not in ("validation_nmse", "appendix"):
        raise ValueError("cost must be 'validation_nmse' or 'appendix'")
    if required_improvement is None:
        required_improvement = 0.005 if cost_kind == "appendix" else delta
    settings = settings or SearchSettings()
    y_tr = data.columns[target][split.mask(data, "train")]
    s_y = float(np.std(y_tr)) or 1.0
    cache: dict[tuple, float] = {}

    def J(active: tuple[str, ...]) -> float:
        if active not in cache:
            vals = []
            for r in range(reps):
                s = replace(settings, seed=derive_seed(settings.seed, "elim", r))
                res = run_direct(data, split, target=target, inputs=base_inputs + list(active),
                                 settings=s)
                if cost_kind == "appendix":
                    v = [m.value for m in res.metrics if m.metric == "mae"
                         and m.split == "validation"]
                    mae = v[0] if v and v[0] is not None else np.inf
                    vals.append(mae / s_y + 0.01 * res.model.complexity() / 20
                                + 0.01 * len(active))
                else:
                    v = [m.value for m in res.metrics if m.metric == "nmse"
                         and m.split == "validation"]
                    vals.append(v[0] if v and v[0] is not None else np.inf)
            cache[active] = float(np.mean(vals))
        return cache[active]

    active = tuple(latents)
    history = [{"active": list(active), "J": J(active)}]
    while active:
        trials = {j: J(tuple(a for a in active if a != j)) for j in active}
        j, cost = min(trials.items(), key=lambda kv: (kv[1], kv[0]))
        if cost - J(active) <= delta:
            active = tuple(a for a in active if a != j)
            history.append({"removed": j, "active": list(active), "J": cost})
        else:
            break
    j_empty = J(())
    keep = bool(active) and J(active) < j_empty - required_improvement
    return {"delta": delta, "delta_variant": delta_variant, "reps": reps, "cost": cost_kind,
            "required_improvement": required_improvement,
            "retained": list(active) if keep else [], "base_inputs": base_inputs,
            "J_selected": J(active), "J_empty": j_empty, "history": history,
            "evaluations": len(cache)}


def apply_model_transform(model: EquationModel, observed: ObservationSet) -> dict[str, np.ndarray]:
    """Recompute latent inputs for ``model`` from observed data (after reload)."""
    if not model.transform or model.transform.get("kind") != "latent_reconstruction":
        return {}
    rec = reconstructor_from_dict(model.transform["reconstructor"])
    return rec.latent_columns(observed)


def representative_masks(scores: Mapping[str, Mapping[str, float]]) -> dict:
    """Pick representative missing-variable combinations from single-feature damage scores.

    ``scores`` maps each single hidden feature to its development-data damage metrics
    ``{"mae": .., "r2": .., "ted": ..}``. Each of MAE, 1 - R² and literal TED is
    min-max normalised across features and averaged into a damage score. Pairs are
    ranked by the summed damage of their members; the lowest, central and highest
    ranked pairs and the triple of the three most damaging features are returned
    (single-feature damage ranks, not an interaction analysis)."""
    import itertools

    names = sorted(scores)
    if len(names) < 3:
        raise ValueError("need at least three maskable features")

    def norm(vals):
        lo, hi = min(vals), max(vals)
        return [0.0 if hi == lo else (v - lo) / (hi - lo) for v in vals]

    cols = {"mae": [scores[n]["mae"] for n in names],
            "1-r2": [1 - scores[n]["r2"] for n in names],
            "ted": [scores[n]["ted"] for n in names]}
    normed = {k: norm(v) for k, v in cols.items()}
    damage = {n: float(np.mean([normed[k][i] for k in normed])) for i, n in enumerate(names)}
    ranked = sorted(names, key=lambda n: (damage[n], n))
    pairs = sorted(itertools.combinations(names, 2),
                   key=lambda p: (damage[p[0]] + damage[p[1]], p))
    return {"damage": damage, "single_rank": ranked,
            "pairs": {"lowest": list(pairs[0]), "central": list(pairs[len(pairs) // 2]),
                      "highest": list(pairs[-1])},
            "triple": sorted(ranked[-3:])}


def _forecast_metrics(res: DiscoveryResult, data: ObservationSet, split: SplitPlan,
                      fc: dict) -> list:
    """Recursive forecasts on test groups: the predicted state is fed back as the next
    input; other inputs are taken from the observed row at the same step."""
    from ..evaluation.prediction import MetricRecord

    state, nxt = fc["state"], fc["next"]
    tol, cap = float(fc.get("abs_tol", 0.1)), int(fc.get("cap", 40))
    test = split.mask(data, "test")
    tcol = data.columns[data.time] if data.time else np.arange(len(data), dtype=float)
    model = res.model
    names = [v for v in model.variables if v in data.columns]
    horizons, per = [], []
    for g in np.unique(data.group_ids[test]):
        rows = np.flatnonzero(test & (data.group_ids == g))
        rows = rows[np.argsort(tcol[rows])][:cap]
        x = float(data.columns[state][rows[0]])
        h = len(rows)
        for k, i in enumerate(rows):
            b = {v: np.array([data.columns[v][i]]) for v in names}
            b[state] = np.array([x])
            with np.errstate(all="ignore"):
                x = float(np.asarray(model.evaluate(b), float).ravel()[0])
            if not np.isfinite(x) or abs(x - data.columns[nxt][i]) > tol:
                h = k
                break
        horizons.append(h)
        per.append({"group": str(g), "horizon": h})
    res.details["forecast"] = {"abs_tol": tol, "cap": cap, "per_group": per}
    return [MetricRecord("forecast_horizon", float(np.mean(horizons)) if horizons else None,
                         "rollout", "test", nxt, grouping_unit="group", n=len(horizons),
                         reference_source="observed",
                         unavailable_reason=None if horizons else "no test groups")]
