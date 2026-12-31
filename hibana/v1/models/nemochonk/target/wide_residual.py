"""The three-stream residual: each layer writes its update to every stream and the next reads a weighted sum, normed.
One launch does the write, up to two reads and their norms."""

from __future__ import annotations

import torch

from hibana.kernels.wide_residual import rms_norm_cuda
from hibana.v1.models.nemochonk.target.kernels import nemochonk_ops

rms_norm = rms_norm_cuda


class Connection:
    def __init__(self, w, prefix: str, device: torch.device, max_forget: float):
        self.read_logit, self.write_logit, self.retention_logit = (
            w.get(f"{prefix}.{n}").to(device).float().contiguous()
            for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"))
        self.max_forget = float(max_forget)

    def _run(self, streams, update, extra, out_streams, reads, eps: float, write: bool):
        """`reads`: (logit, norm weight) of one or two reads. Returns their normed rows."""
        outs = [torch.empty((streams.shape[0], w.shape[0]), dtype=w.dtype, device=w.device) for _, w in reads]
        (logit1, norm1), (logit2, norm2) = reads[0], reads[-1]
        if streams.shape[0]:
            nemochonk_ops.wide_write_read_rms(
                streams, update, update if extra is None else extra, self.write_logit, self.retention_logit, out_streams,
                logit1, norm1, outs[0], logit2, norm2, outs[-1], eps, self.max_forget, write, extra is not None, len(reads) == 2)
        return outs

    def read(self, streams: torch.Tensor, reads, eps: float) -> list[torch.Tensor]:
        return self._run(streams, streams, None, streams, reads, eps, False)

    def write_and_read(self, streams: torch.Tensor, update: torch.Tensor, reads, eps: float, *,
                       extra: torch.Tensor | None = None, inplace: bool = True) -> tuple[torch.Tensor, list[torch.Tensor]]:
        out = streams if inplace else torch.empty_like(streams)
        return out, self._run(streams, update, extra, out, reads, eps, True)
