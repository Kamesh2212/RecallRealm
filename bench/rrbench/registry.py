"""System names → adapters. Competitor adapters import lazily so each runs in its own extra."""

from __future__ import annotations

from rrbench.systems.base import MemorySystem


def make_system(name: str) -> MemorySystem:
    from rrbench.systems.recipe import PRESETS, RecipeSystem

    if name in PRESETS:
        return RecipeSystem(name)
    if name.startswith("recipe:"):
        return RecipeSystem(name[len("recipe:") :])
    if name in ("mempalace", "mempalace-raw"):
        from rrbench.systems.mempalace_sys import MemPalaceSystem

        return MemPalaceSystem(name)
    if name == "mem0":
        from rrbench.systems.mem0_sys import Mem0System

        return Mem0System()
    if name == "graphiti":
        from rrbench.systems.graphiti_sys import GraphitiSystem

        return GraphitiSystem()
    raise SystemExit(f"unknown system: {name}")
