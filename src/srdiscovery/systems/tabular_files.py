"""Public tabular datasets fetched by ``srdiscovery fetch`` (SHA-256 verified).

``tabular_file(dataset="pmlb/<name>")`` reads ``<data dir>/pmlb/<name>/<name>.tsv.gz`` (the
PMLB layout; target column ``target``). The data directory is ``$SRDISCOVERY_DATA_DIR`` or
``./data``. Column names are sanitised to identifiers. Large tables can be capped with
``max_rows`` (seeded subsample). When the file is absent, the planner records the trials
as unavailable with the fetch command instead of failing.
"""

from __future__ import annotations

import gzip
import os
import re
from pathlib import Path

import numpy as np

from ..data.schema import ObservationSet, VariableSpec
from .generators import GeneratedData, register_generator

GENERATOR_AVAILABILITY: dict = {}


def data_dir() -> Path:
    return Path(os.environ.get("SRDISCOVERY_DATA_DIR", "data"))


def dataset_path(dataset: str) -> Path:
    kind, _, name = dataset.partition("/")
    if kind != "pmlb" or not name:
        raise ValueError("dataset must be 'pmlb/<name>'")
    return data_dir() / "pmlb" / name / f"{name}.tsv.gz"


def _ident(s: str) -> str:
    s = re.sub(r"\W", "_", s.strip())
    return f"x_{s}" if not s or s[0].isdigit() else s


def tabular_available(params: dict) -> tuple[bool, str | None]:
    p = dataset_path(params.get("dataset", ""))
    if p.is_file():
        return True, None
    return False, (f"dataset file {p} missing; run `srdiscovery fetch "
                   f"{params.get('manifest', '<manifest>')} --dest {data_dir()}`")


@register_generator("tabular_file")
def tabular_file(*, seed: int, noise: float = 0.0, dataset: str, target: str = "target",
                 max_rows: int | None = None, manifest: str | None = None,
                 dataset_id: str | None = None) -> GeneratedData:
    path = dataset_path(dataset)
    if not path.is_file():
        raise FileNotFoundError(tabular_available({"dataset": dataset, "manifest": manifest})[1])
    with gzip.open(path, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        arr = np.loadtxt(fh, delimiter="\t", ndmin=2)
    names = [_ident(h) for h in header]
    if len(set(names)) != len(names):
        raise ValueError(f"{dataset}: column names collide after sanitising")
    tgt = _ident(target)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(arr))
    if max_rows is not None and len(arr) > max_rows:
        idx = np.sort(np.random.default_rng([seed, 17]).choice(len(arr), max_rows,
                                                               replace=False))
    arr = arr[idx]
    cols = {n: arr[:, i].astype(float) for i, n in enumerate(names)}
    if noise > 0:
        cols[tgt] = cols[tgt] + rng.normal(0, noise * np.std(cols[tgt]), len(arr))
    obs = ObservationSet([VariableSpec(n, "target" if n == tgt else "input") for n in names],
                         cols, np.array([f"row{i:06d}" for i in idx]),
                         dataset_id=dataset_id or dataset.replace("/", "_"),
                         version=f"{path.name}-seed{seed}")
    return GeneratedData(obs, {}, f"public dataset {dataset} (no reference law)",
                         {"dataset": dataset, "path": str(path), "n_rows_total": int(len(idx)),
                          "original_columns": header})


GENERATOR_AVAILABILITY["tabular_file"] = tabular_available
