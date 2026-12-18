"""System names → adapters. Competitor adapters import lazily so each runs in its own extra.

Only LLM-free systems are measured: RecallRealm uses no LLM, and its competitor is MemPalace.
"""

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
    if name == "recallrealm" or name.startswith("recallrealm:"):
        from rrbench.systems.recallrealm_sys import RecallRealmSystem

        return RecallRealmSystem(name.partition(":")[2])
    raise SystemExit(f"unknown system: {name}")
