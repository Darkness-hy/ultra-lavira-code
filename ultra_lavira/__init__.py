"""Ultra-LaViRA: Geometry-contract tabletop manipulation (LA -> VA -> RA) for Franka Panda."""
from __future__ import annotations

import importlib

_EXPORTS = {
    "UltraLaViRAAgent": ("ultra_lavira.agent", "UltraLaViRAAgent"),
    "SomWebServer": ("ultra_lavira.som", "SomWebServer"),
    "evaluate_and_rank": ("ultra_lavira.grasp_geom", "evaluate_and_rank"),
    "expand_text_prompts": ("ultra_lavira.detector", "expand_text_prompts"),
    "perceive_scene": ("ultra_lavira.detector", "perceive_scene"),
    "quick_depth_watch": ("ultra_lavira.detector", "quick_depth_watch"),
    "rank_targets": ("ultra_lavira.grasp_geom", "rank_targets"),
    "refine_for_grasp": ("ultra_lavira.grasp_geom", "refine_for_grasp"),
    "render_som": ("ultra_lavira.som", "render_som"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(list(globals().keys()) + __all__))
