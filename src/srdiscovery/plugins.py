"""Component registry backed by ``importlib.metadata`` entry points.

Groups: ``srdiscovery.engines`` (search engines) and ``srdiscovery.reconstructors``
(latent-variable reconstructors). Built-in components are
registered directly so the registry works from a source checkout too.
Optional components whose dependencies are missing are reported as
unavailable with the import error, never silently replaced.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

BUILTIN_ENGINES = {
    "native_gp": "srdiscovery.search.native.genetic:GeneticProgramSearch",
    "sindy": "srdiscovery.search.adapters.sindy:SINDyAdapter",
    "gplearn": "srdiscovery.search.adapters.gplearn:GplearnAdapter",
    "pysr": "srdiscovery.search.adapters.pysr:PySRAdapter",
    "deap": "srdiscovery.search.adapters.deap:DEAPAdapter",
    "las_vegas": "srdiscovery.search.native.las_vegas:LasVegasTreeSearch",
    "gpgomea": "srdiscovery.search.adapters.external:GPGOMEAAdapter",
    "aifeynman": "srdiscovery.search.adapters.external:AIFeynmanAdapter",
    "feyn": "srdiscovery.search.adapters.feyn:FeynAdapter",
    "eql": "srdiscovery.search.native.eql:EQLSearch",
    "pinn_sr": "srdiscovery.search.native.pinn_sr:PINNSR",
}


GROUPS = ("srdiscovery.engines", "srdiscovery.reconstructors")


class ComponentUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class ComponentInfo:
    group: str
    name: str
    target: str
    available: bool
    reason: str | None = None


def _load(target: str):
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


class ComponentRegistry:
    def __init__(self) -> None:
        self._targets: dict[str, dict[str, str]] = {"srdiscovery.engines": dict(BUILTIN_ENGINES),
                                                    "srdiscovery.reconstructors": {}}
        for group in GROUPS:
            try:
                for ep in entry_points(group=group):
                    self._targets[group].setdefault(ep.name, ep.value)
            except Exception:  # pragma: no cover - metadata issues should not break core use
                pass

    def register(self, name: str, target: str, group: str = "srdiscovery.engines", *,
                 replace: bool = False) -> None:
        """Register ``module:attr`` at runtime (tests, notebooks, unpublished plugins)."""
        if group not in GROUPS:
            raise ValueError(f"unknown plugin group {group!r}; known: {GROUPS}")
        if name in self._targets[group] and not replace:
            raise ValueError(f"{name!r} is already registered in {group}")
        self._targets[group][name] = target

    def load(self, name: str, group: str):
        info = self.info(name, group)
        if not info.available:
            raise ComponentUnavailable(info.reason)
        return _load(info.target)

    def names(self, group: str = "srdiscovery.engines") -> list[str]:
        return sorted(self._targets.get(group, {}))

    def info(self, name: str, group: str = "srdiscovery.engines") -> ComponentInfo:
        if group == "srdiscovery.engines":
            from ._deprecations import resolve

            name = resolve("engine", name)
        target = self._targets.get(group, {}).get(name)
        if target is None:
            return ComponentInfo(group, name, "", False, f"no component {name!r} in {group}")
        try:
            cls = _load(target)
            check = getattr(cls, "check_available", None)
            if check is not None:
                check()
        except (ImportError, ComponentUnavailable) as exc:
            return ComponentInfo(group, name, target, False, f"{type(exc).__name__}: {exc}")
        return ComponentInfo(group, name, target, True)

    def create_engine(self, name: str, options: dict[str, Any] | None = None):
        info = self.info(name)
        if not info.available:
            raise ComponentUnavailable(info.reason)
        cls = _load(info.target)
        return cls(**(options or {}))


registry = ComponentRegistry()


# ----------------------------------------------------------------------------- extensions
#: Entry-point group for extension packages (benchmark suites, domain packs). Each entry
#: point names a module that registers data generators, problem catalogs, physics systems,
#: prompt templates or reply parsers when imported. Loaded once, on first lookup miss.
EXTENSION_GROUP = "srdiscovery.extensions"
_EXTENSIONS_LOADED = False
_EXTENSION_ERRORS: dict[str, str] = {}


def load_extensions() -> dict[str, str]:
    """Import every ``srdiscovery.extensions`` entry point (idempotent). Returns import
    errors by entry-point name (extensions that fail to import are skipped)."""
    global _EXTENSIONS_LOADED
    if _EXTENSIONS_LOADED:
        return dict(_EXTENSION_ERRORS)
    _EXTENSIONS_LOADED = True
    import os

    if os.environ.get("SRDISCOVERY_NO_EXTENSIONS"):  # isolate the library (tests, debugging)
        return {}
    for ep in entry_points(group=EXTENSION_GROUP):
        try:
            ep.load()
        except Exception as exc:  # broken optional extension
            _EXTENSION_ERRORS[ep.name] = f"{type(exc).__name__}: {exc}"
    return dict(_EXTENSION_ERRORS)
