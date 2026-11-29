"""Diffusion-enrichment workflow: sparse field sequences -> enrichment arm -> SR of a PDE.

Data roles (by the grouped split of the field runs):

* ``train`` runs: fully observed generator library; fits the encoder and denoiser.
* ``validation`` runs: sparse experiments. ``N`` frames are retained per sequence, the
  rest are filled by the enrichment arm; SR searches on half of these runs and selects
  on the other half (grouped, deterministic alternation).
* ``test`` runs: never enriched; full-rate frames give the evaluation targets.

The SR target is ``u_t`` with candidate inputs ``lap_u`` and ``u``. Reference laws and
the hidden frames reach evaluation only (field fidelity, structure recovery).
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np

from ..data.fields import FieldBatch, fields_2d
from ..data.schema import ObservationSet, VariableSpec
from ..data.split import SplitPlan
from ..enrichment import ARMS, EnrichmentPipeline, FrameRetention, enrich, laplacian_2d
from ..evaluation.prediction import MetricRecord
from ..expressions.ast import Expr
from .direct import DiscoveryResult, SearchSettings, run_direct


def _rows_central(batch: FieldBatch, dx: float, frames: str = "all"):
    """(u_t, lap_u, u) at interior frames by central differences.
    ``frames``: 'all' | 'synthetic' (only frames not measured)."""
    out = {"u_t": [], "lap_u": [], "u": []}
    ids, gids = [], []
    t = np.asarray(batch.times, float)
    for r, rid in enumerate(batch.run_ids):
        u = batch.data[r, 0]
        for k in range(1, len(t) - 1):
            if frames == "synthetic" and batch.observed[r, k]:
                continue
            ut = (u[k + 1] - u[k - 1]) / (t[k + 1] - t[k - 1])
            out["u_t"].append(ut.ravel())
            out["lap_u"].append(laplacian_2d(u[k], dx).ravel())
            out["u"].append(u[k].ravel())
            ids += [f"{rid}_k{k:03d}_p{p:04d}" for p in range(u[k].size)]
            gids += [rid] * u[k].size
    return out, ids, gids


def _rows_pairs(batch: FieldBatch, dx: float):
    """Real-only rows: forward differences between consecutive measured frames."""
    out = {"u_t": [], "lap_u": [], "u": []}
    ids, gids = [], []
    t = np.asarray(batch.times, float)
    for r, rid in enumerate(batch.run_ids):
        u = batch.data[r, 0]
        oi = np.flatnonzero(batch.observed[r])
        for a, b in zip(oi[:-1], oi[1:]):
            mid = 0.5 * (u[a] + u[b])
            out["u_t"].append(((u[b] - u[a]) / (t[b] - t[a])).ravel())
            out["lap_u"].append(laplacian_2d(mid, dx).ravel())
            out["u"].append(mid.ravel())
            ids += [f"{rid}_k{a:03d}-{b:03d}_p{p:04d}" for p in range(mid.size)]
            gids += [rid] * mid.size
    return out, ids, gids


def _table(parts: list[tuple[dict, list, list]], dataset_id: str) -> ObservationSet:
    cols = {k: np.concatenate([np.concatenate(p[0][k]) if p[0][k] else np.zeros(0)
                               for p in parts]) for k in ("u_t", "lap_u", "u")}
    ids = np.array(sum((p[1] for p in parts), []))
    gids = np.array(sum((p[2] for p in parts), []))
    return ObservationSet([VariableSpec("u_t", "target", units="K/s"),
                           VariableSpec("lap_u", "input", units="K/m^2"),
                           VariableSpec("u", "input", units="K")], cols, ids, group_ids=gids,
                          dataset_id=dataset_id)


def _subsample(parts, max_rows: int, rng):
    out = []
    for cols, ids, gids in parts:
        n = len(ids)
        if n <= max_rows:
            out.append((cols, ids, gids))
            continue
        keep = np.sort(rng.choice(n, max_rows, replace=False))
        flat = {k: [np.concatenate(v)[keep]] for k, v in cols.items()}
        out.append((flat, [ids[i] for i in keep], [gids[i] for i in keep]))
    return out


def _nmse(a, b):
    return float(np.mean((a - b) ** 2) / max(np.var(b), 1e-30))


def run_generative_enrichment(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    dx: float,
    n_frames: int,
    arm: str,
    pipeline: EnrichmentPipeline | None = None,
    pipeline_options: Mapping | None = None,
    settings: SearchSettings | None = None,
    reference: Expr | None = None,
    reference_source: str = "none",
    structure_rtol: float = 0.1,
    retention_seed: int = 0,
    max_rows_per_part: int = 1500,
    checkpoint_dir: str | None = None,
) -> DiscoveryResult:
    t0 = time.perf_counter()
    from .._deprecations import resolve

    arm = resolve("enrichment_arm", arm)
    if arm not in ARMS:
        raise ValueError(f"unknown enrichment arm {arm!r}; choose from {ARMS}")
    settings = settings or SearchSettings()
    m = {p: split.mask(obs, p) for p in ("train", "validation", "test")}
    if not m["validation"].any() or not m["test"].any():
        raise ValueError("diffusion workflow needs validation (experiment) and test runs")
    exp_full = fields_2d(obs, ["u"], rows=m["validation"])
    test = fields_2d(obs, ["u"], rows=m["test"])
    sparse = FrameRetention(n_frames, retention_seed).apply(exp_full)

    details: dict = {"arm": arm, "n_frames": n_frames, "retention_seed": retention_seed,
                     "roles": {"train": "generator_library", "validation": "sparse_experiments",
                               "test": "full_rate_evaluation"},
                     "observed_mask": {r: sparse.observed[i].astype(int).tolist()
                                       for i, r in enumerate(sparse.run_ids)}}
    needs_model = arm in ("generative", "generative_physics", "generative_only", "generative_physics_only")
    if needs_model and pipeline is None:
        library = fields_2d(obs, ["u"], rows=m["train"])
        pipeline = EnrichmentPipeline.fit(library, dx=dx, seed=settings.seed,
                                          **dict(pipeline_options or {}))
    if pipeline is not None:
        details["denoiser_final_loss"] = (pipeline.denoiser.history[-1]
                                          if pipeline.denoiser.history else None)
        if checkpoint_dir:
            details["checkpoints"] = pipeline.save(checkpoint_dir)
    enriched, info = enrich(pipeline, sparse, arm, seed=settings.seed)
    details["enrichment"] = info

    if arm == "real_only":
        exp_parts = [_rows_pairs(enriched.subset([i]), dx) for i in range(len(enriched.run_ids))]
    else:
        frames = "synthetic" if arm.endswith("synthetic_only") else "all"
        exp_parts = [_rows_central(enriched.subset([i]), dx, frames)
                     for i in range(len(enriched.run_ids))]
    rng = np.random.default_rng(settings.seed)
    exp_parts = _subsample([p for p in exp_parts if p[1]], max_rows_per_part, rng)
    test_parts = _subsample([_rows_central(test.subset([i]), dx)
                             for i in range(len(test.run_ids))], max_rows_per_part, rng)
    if len(exp_parts) < 2:
        raise ValueError("need at least two experiment runs with usable rows")
    table = _table(exp_parts + test_parts, f"{obs.dataset_id}:{arm}:N{n_frames}")
    exp_ids = sorted({g for p in exp_parts for g in p[2]})
    sr_split = SplitPlan("grouped", "group", {
        "train": tuple(exp_ids[0::2]), "validation": tuple(exp_ids[1::2]),
        "test": tuple(test.run_ids)}, seed=split.seed)
    res = run_direct(table, sr_split, target="u_t", inputs=["lap_u", "u"], settings=settings,
                     reference=reference, reference_source=reference_source,
                     structure_rtol=structure_rtol)

    extra = []
    syn = ~enriched.observed
    if arm != "real_only" and syn.any():
        fid = _nmse(enriched.data[:, 0][syn], exp_full.data[:, 0][syn])
        extra.append(MetricRecord("field_nmse", fid, "field_fidelity", "validation", "u",
                                  direction="minimize", reference_source="hidden_frames",
                                  grouping_unit="frame", n=int(syn.sum())))
        # measured frames must be bit-identical after completion
        same = bool(np.array_equal(enriched.data[:, 0][~syn], exp_full.data[:, 0][~syn]))
        extra.append(MetricRecord("measured_frames_preserved", float(same), "field_fidelity",
                                  "validation", "u", reference_source="measured"))
    if info.get("fitted_kappa"):
        details["corrector_kappa"] = info["fitted_kappa"]
    extra.append(MetricRecord("n_sr_rows", float(sum(len(p[1]) for p in exp_parts)), "cost",
                              "validation", "u_t", reference_source="measured"))
    res.metrics.extend(extra)
    res.kind = "generative_enrichment"
    res.details.update(details)
    res.runtime_seconds = time.perf_counter() - t0
    return res


def run_generative_enrichment_track(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    track: str,
    dx: float,
    n_frames: int,
    arm: str,
    track_options: Mapping | None = None,
    pipeline: EnrichmentPipeline | None = None,
    pipeline_options: Mapping | None = None,
    projection_options: Mapping | None = None,
    settings: SearchSettings | None = None,
    reference: Expr | None = None,
    reference_source: str = "none",
    structure_rtol: float = 0.1,
    retention_seed: int = 0,
    max_rows_per_part: int = 1500,
) -> DiscoveryResult:
    """Generative enrichment for physics tracks (``heat_fourier``, ``navier_stokes``,
    ``gravity_potential``). Same data roles as ``run_generative_enrichment``. ``generative_physics*`` arms apply
    the trained latent corrector and then the track's physics projection to generated
    frames; measured frames are restored bit-for-bit. Track physical-validity metrics
    (scope ``physics_validity``) are reported for the completed experiment sequences
    (split ``validation``) and for the ground truth under the same masks (split
    ``reference``)."""
    from ..enrichment.tracks import get_track

    t0 = time.perf_counter()
    from .._deprecations import resolve

    arm = resolve("enrichment_arm", arm)
    if arm not in ARMS:
        raise ValueError(f"unknown enrichment arm {arm!r}; choose from {ARMS}")
    tr = get_track(track, **dict(track_options or {}))
    settings = settings or SearchSettings()
    m = {p: split.mask(obs, p) for p in ("train", "validation", "test")}
    if not m["validation"].any() or not m["test"].any():
        raise ValueError("diffusion workflow needs validation (experiment) and test runs")
    ch = list(tr.channels)
    exp_full = fields_2d(obs, ch, rows=m["validation"])
    test = fields_2d(obs, ch, rows=m["test"])
    first = {}
    for gid in sorted(set(obs.group_ids.tolist())):
        i = int(np.flatnonzero(obs.group_ids == gid)[0])
        first[gid] = {s: float(obs.columns[s][i]) for s in tr.scalars}
    sparse = FrameRetention(n_frames, retention_seed).apply(exp_full)
    dyn = [ch.index(c) for c in tr.dynamic]
    needs_model = arm in ("generative", "generative_physics", "generative_only", "generative_physics_only")
    details: dict = {"arm": arm, "track": track, "n_frames": n_frames,
                     "retention_seed": retention_seed,
                     "roles": {"train": "generator_library", "validation": "sparse_experiments",
                               "test": "full_rate_evaluation"},
                     "evaluation_only_channels": list(tr.evaluation_only)}
    if needs_model and pipeline is None:
        library = fields_2d(obs, ch, rows=m["train"])
        popts = {"trained_corrector": {}, "anchor": "interpolation", "n_components": 16,
                 "hidden": 128, **dict(pipeline_options or {})}
        pipeline = EnrichmentPipeline.fit(library, dx=dx, seed=settings.seed, channels=dyn,
                                          **popts)
    if pipeline is not None and pipeline.corrector_model:
        details["trained_corrector"] = {k: v for k, v in pipeline.corrector_model.items()
                                        if k != "W"}
    from .._seeding import derive_seed

    t = np.asarray(exp_full.times, float)
    completed = []
    for r, rid in enumerate(sparse.run_ids):
        ob = sparse.observed[r]
        F = {c: exp_full.data[r, i].copy() for i, c in enumerate(ch)}
        for c in tr.dynamic:
            F[c][~ob] = np.nan
        if arm != "real_only":
            seq = np.stack([F[c] for c in tr.dynamic], 1)  # [t, c, h, w]
            if arm == "interpolation":
                oi = np.flatnonzero(ob)
                flat = seq[oi].reshape(len(oi), -1)
                filled = np.stack([np.interp(t, t[oi], flat[:, k])
                                   for k in range(flat.shape[1])], 1).reshape(seq.shape)
                new = seq.copy()
                new[~ob] = filled[~ob]
            else:
                one = seq[:, 0] if len(dyn) == 1 else seq
                gen = pipeline.generate(one, ob, seed=derive_seed(settings.seed, "sample", rid),
                                        corrected=arm.startswith("generative_physics"))
                new = gen[:, None] if len(dyn) == 1 else gen
            new[ob] = seq[ob]
            for j, c in enumerate(tr.dynamic):
                F[c] = new[:, j]
            if arm.startswith("generative_physics"):
                F = tr.project(F, t, ob, first[rid], dx, **dict(projection_options or {}))
                for c in tr.dynamic:
                    F[c][ob] = exp_full.data[r, ch.index(c)][ob]
        completed.append(F)

    def parts_from(Fs, run_ids, obs_masks, mode):
        parts = []
        for F, rid, ob in zip(Fs, run_ids, obs_masks):
            cols = {k: [] for k in (tr.target, *tr.inputs)}
            ids, gids = [], []
            for tag, rows in tr.rows(F, t, ob, first[rid], dx, mode):
                arr = {k: np.asarray(rows[k], float).ravel() for k in cols}
                ok = np.all([np.isfinite(v) for v in arr.values()], axis=0)
                for k in cols:
                    cols[k].append(arr[k][ok])
                ids += [f"{rid}_{tag}_p{p:05d}" for p in np.flatnonzero(ok)]
                gids += [rid] * int(ok.sum())
            if ids:
                parts.append((cols, ids, gids))
        return parts

    mode = "real_only" if arm == "real_only" else (
        "synthetic" if arm.endswith("synthetic_only") else "all")
    rng = np.random.default_rng(settings.seed)
    exp_parts = _subsample(parts_from(completed, sparse.run_ids, sparse.observed, mode),
                           max_rows_per_part, rng)
    test_F = [{c: test.data[r, i] for i, c in enumerate(ch)} for r in range(len(test.run_ids))]
    test_parts = _subsample(parts_from(test_F, test.run_ids,
                                       np.ones((len(test.run_ids), len(t)), bool), "all"),
                            max_rows_per_part, rng)
    if len(exp_parts) < 2:
        raise ValueError("need at least two experiment runs with usable rows")
    names = (tr.target, *tr.inputs)
    cols = {k: np.concatenate([np.concatenate(p[0][k]) for p in exp_parts + test_parts])
            for k in names}
    table = ObservationSet([VariableSpec(tr.target, "target")]
                           + [VariableSpec(k, "input") for k in tr.inputs], cols,
                           np.array(sum((p[1] for p in exp_parts + test_parts), [])),
                           group_ids=np.array(sum((p[2] for p in exp_parts + test_parts), [])),
                           dataset_id=f"{obs.dataset_id}:{track}:{arm}:N{n_frames}")
    exp_ids = sorted({g for p in exp_parts for g in p[2]})
    sr_split = SplitPlan("grouped", "group", {
        "train": tuple(exp_ids[0::2]), "validation": tuple(exp_ids[1::2]),
        "test": tuple(test.run_ids)}, seed=split.seed)
    res = run_direct(table, sr_split, target=tr.target, inputs=list(tr.inputs),
                     settings=settings, reference=reference, reference_source=reference_source,
                     structure_rtol=structure_rtol)
    extra = []
    syn = ~sparse.observed
    if arm != "real_only" and syn.any():
        for c in tr.dynamic:
            j = ch.index(c)
            a = np.stack([F[c] for F in completed])[syn]
            b = exp_full.data[:, j][syn]
            extra.append(MetricRecord("field_nmse", _nmse(a, b), "field_fidelity", "validation",
                                      c, direction="minimize", reference_source="hidden_frames",
                                      grouping_unit="frame", n=int(syn.sum())))
        same = all(np.array_equal(np.stack([F[c] for F in completed])[~syn],
                                  exp_full.data[:, ch.index(c)][~syn]) for c in tr.dynamic)
        extra.append(MetricRecord("measured_frames_preserved", float(same), "field_fidelity",
                                  "validation", tr.target, reference_source="measured"))
    diag_sets = {"validation": completed,
                 "reference": [{c: exp_full.data[r, i] for i, c in enumerate(ch)}
                               for r in range(len(sparse.run_ids))]}
    for part, Fs in diag_sets.items():
        vals: dict = {}
        for F, rid, ob in zip(Fs, sparse.run_ids, sparse.observed):
            if part == "validation" and arm == "real_only":
                break  # no generated frames to assess
            for k, v in tr.diagnostics(F, t, ob, first[rid], dx).items():
                if v is not None and np.isfinite(v):
                    vals.setdefault(k, []).append(v)
        for k, v in sorted(vals.items()):
            extra.append(MetricRecord(k, float(np.mean(v)), "physics_validity", part,
                                      tr.target, direction="minimize",
                                      reference_source="completed_sequences"
                                      if part == "validation" else "ground_truth_fields",
                                      grouping_unit="run", n=len(v)))
    extra.append(MetricRecord("n_sr_rows", float(sum(len(p[1]) for p in exp_parts)), "cost",
                              "validation", tr.target, reference_source="measured"))
    res.metrics.extend(extra)
    res.kind = "generative_enrichment"
    res.details.update(details)
    res.runtime_seconds = time.perf_counter() - t0
    return res
