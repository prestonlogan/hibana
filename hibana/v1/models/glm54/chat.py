"""How GLM-5.4 talks: its snapshot tokenizer, chat template, and EOS stop tokens."""

from __future__ import annotations

from hibana.v1.models.glm54.target.config import STOP_TOKEN_IDS

FORMAT = "glm"
STOP_TOKENS = STOP_TOKEN_IDS
EFFORTS: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


def tokenizer(snap):
    from hibana.tokenizer import SnapshotTokenizer

    return SnapshotTokenizer(snap)


def template(snap):
    from hibana.api.chat_template import ChatTemplate

    return ChatTemplate(snap, chat_format=FORMAT, efforts=tuple(EFFORTS.items()))
