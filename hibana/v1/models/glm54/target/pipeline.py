"""Base helper methods shared by GLM-5.4 parallel executors."""

from __future__ import annotations

import torch.nn.functional as F

from hibana.v1.models.glm54.target.attention import rmsnorm
from hibana.v1.models.glm54.target.projections import linear


class Pipeline:
    """Minimal base for GLM-5.4 distributed models (`TensorParallel`)."""

    def draft_embed(self, ids):
        return F.embedding(ids.to(self.embed.device), self.embed).to(self.device)

    def greedy(self, hidden):
        logits = linear(rmsnorm(hidden, self.norm), self.head)
        return logits.argmax(dim=-1)
