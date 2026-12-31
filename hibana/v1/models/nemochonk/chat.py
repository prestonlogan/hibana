"""How NemoChonk talks: Mistral's tekken tokenizer and its chat framing, as the target registers them."""

from __future__ import annotations

from hibana.v1.models.nemochonk.target.config import EFFORTS, STOP_TOKENS

FORMAT = "mistral"
__all__ = ["EFFORTS", "FORMAT", "STOP_TOKENS", "template", "tokenizer"]


def tokenizer(snap):
    from hibana.target import get
    return get("nemochonk").tokenizer(snap)


def template(snap):
    from hibana.target import get
    return get("nemochonk").chat_template(snap)
