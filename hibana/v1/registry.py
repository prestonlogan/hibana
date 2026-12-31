"""Target name -> engine. The only shared module that knows which engines exist."""

from __future__ import annotations

from importlib import import_module

ENGINES = ("glm54",)
OPTIONAL = ("nemochonk",)  # served by their v1 engine under HIBANA_ENGINE=v1, else by hibana/model


def _module(name: str, part: str):
    if name not in ENGINES + OPTIONAL:
        raise ValueError(f"no v1 engine for {name!r}; choose from {ENGINES + OPTIONAL}")
    return import_module(f"hibana.v1.models.{name}.{part}")


def serves(name: str, chosen: str | None) -> bool:
    """Whether a v1 engine serves the target; `chosen`: HIBANA_ENGINE."""
    return name in ENGINES or (name in OPTIONAL and chosen == "v1")


def engine(name: str):
    return _module(name, "engine").ENGINE


def settings(name: str):
    """`contract.LauncherSettings`: the launcher's defaults and refusals for this model (no torch import)."""
    return _module(name, "settings")


def chat(name: str):
    """`contract.Chat`: this model's tokenizer, template, stop tokens and chat format."""
    return _module(name, "chat")


def profile(name: str, profile: str, **how) -> dict[str, str]:
    """The profile's settings (no torch import: the launcher resolves them before the engine starts)."""
    return _module(name, "profiles").profile(profile, **how)
