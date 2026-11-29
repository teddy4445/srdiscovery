"""Dataset manifests with SHA-256 verification (``srdiscovery fetch``).

A manifest (``data_manifest.yaml``) lists ``sources``. A source that can
be fetched gives ``id``, ``url``, ``path`` (relative to the destination) and ``sha256``.
``fetch`` never trusts an unverified file: an existing file is re-hashed, a download is
hashed before it is moved into place, and a source without a retrieval route, behind
restricted access, or unreachable offline is recorded as an explicit missing input
(``fetch_status.json``) instead of being skipped silently.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import yaml

from .experiments.store import now_iso, write_json

STATES = ("verified", "downloaded", "checksum_mismatch", "missing_input")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_manifest(path: str | Path) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "data_manifest.yaml"
    data = yaml.safe_load(p.read_text())
    if not isinstance(data, dict) or "sources" not in data:
        raise ValueError(f"{p}: manifest needs a 'sources' list")
    return data


def _missing(src: dict, idx: int, reason: str) -> dict:
    return {"id": src.get("id", f"source-{idx}"), "state": "missing_input", "reason": reason,
            "description": src.get("description"), "required_sha256": src.get("sha256")}


def fetch(manifest: str | Path, dest: str | Path, *, offline: bool = False,
          timeout: float = 60.0) -> dict:
    data = load_manifest(manifest)
    dest = Path(dest)
    out = []
    for i, src in enumerate(data["sources"]):
        sid = src.get("id", f"source-{i}")
        if src.get("restricted") or src.get("redistributable") is False:
            out.append(_missing(src, i, "restricted access: " + str(src.get("retrieval")
                                                                   or "request from owners")))
            continue
        if not src.get("path"):
            out.append(_missing(src, i, "retrieval not yet defined (no url/path in manifest)"))
            continue
        target = dest / src["path"]
        want = src.get("sha256")
        if target.is_file():
            got = sha256_file(target)
            if want and got != want:
                out.append({"id": sid, "state": "checksum_mismatch", "path": str(target),
                            "expected": want, "observed": got})
            else:
                out.append({"id": sid, "state": "verified" if want else "missing_input",
                            "path": str(target), "sha256": got,
                            **({} if want else {"reason": "no sha256 pinned in manifest"})})
            continue
        if not src.get("url"):
            out.append(_missing(src, i, f"file {target} absent and no url to fetch it"))
            continue
        if offline:
            out.append(_missing(src, i, f"offline: {src['url']} not fetched to {target}"))
            continue
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp, \
                    urllib.request.urlopen(src["url"], timeout=timeout) as resp:
                shutil.copyfileobj(resp, tmp)
            got = sha256_file(tmp.name)
        except Exception as exc:  # network refusal, DNS, HTTP error
            out.append(_missing(src, i, f"download failed: {type(exc).__name__}: {exc}"))
            continue
        if want and got != want:
            Path(tmp.name).unlink(missing_ok=True)
            out.append({"id": sid, "state": "checksum_mismatch", "url": src["url"],
                        "expected": want, "observed": got})
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp.name, target)
        out.append({"id": sid, "state": "downloaded" if want else "missing_input",
                    "path": str(target), "sha256": got,
                    **({} if want else {"reason": "downloaded but no sha256 pinned"})})
    status = {"manifest": str(manifest), "recipe_id": data.get("recipe_id"), "at": now_iso(),
              "offline": offline, "sources": out,
              "summary": {s: sum(o["state"] == s for o in out) for s in STATES}}
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "fetch_status.json", status)
    return status
