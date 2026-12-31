"""Target name -> engine. The only shared module that knows which engines exist."""

from __future__ import annotations

from importlib import import_module

ENGINES = ("glm54",)


def _module(name: str, part: str):
    if name not in ENGINES:
        raise ValueError(f"no v1 engine for {name!r}; choose from {ENGINES}")
    return import_module(f"hibana.v1.models.{name}.{part}")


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
