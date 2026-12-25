# SPDX-License-Identifier: Apache-2.0
"""Losslessly import a portable Hibana W3 container (`w3-b*.safetensors` + `w3-head.safetensors`)
into Hibana's fragment-packed `CalibratedWeights` checkpoint format (`manifest.json`).

Expected portable tensor layout per matrix prefix `<p>`:
  - `<p>.w3_codes`:     uint8 `[..., N, K/2]`, low nibble = even k, high nibble = odd k, codes 0..7
  - `<p>.w3_scale`:     float8_e4m3fn `[..., N, K/32]`
  - `<p>.w3_row_scale`: float32 `[..., N]`

No re-quantization is performed: codes and scales are bit-packed losslessly via `hibana.kernels.w3.pack_codes`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from hibana.kernels import w3
from hibana.model.nemochonk.config import SUBLAYER_BLOCKS, W3_EXPERT_CODEBOOKS_SHA256, W3_REVISION
from hibana.weights.mistral import drop_page_cache
from hibana.weights.w3_checkpoint import FORMAT_VERSION, save_weight

_BLOCK_RE = re.compile(r"^w3-b(\d+)\.safetensors$")


def unpack_nibbles(codes_u8: torch.Tensor) -> torch.Tensor:
    """`uint8 [..., N, K/2]` (low-nibble first) -> `uint8 [..., N, K]` with values in `0..7`."""
    lo = codes_u8 & 0x0F
    hi = (codes_u8 >> 4) & 0x0F
    return torch.stack((lo, hi), dim=-1).reshape(*codes_u8.shape[:-1], codes_u8.shape[-1] * 2)


def _sanitize_row_scale(scale_f8: torch.Tensor, row_f32: torch.Tensor, name: str) -> torch.Tensor:
    bad = row_f32 <= 0
    if not bad.any():
        return row_f32
    nz = (scale_f8.float().abs().amax(dim=-1) > 0) & bad
    if nz.any():
        raise ValueError(f"{name}: {int(nz.sum())} rows have non-positive row_scale with non-zero group scale")
    return row_f32.clamp_min(1e-12)


@torch.no_grad()
def pack_matrix(
    codes_u8: torch.Tensor,
    scale_f8: torch.Tensor,
    row_f32: torch.Tensor,
    *,
    codebook: str = "lloyd",
    device: torch.device,
    rows_per_chunk: int = 4096,
    name: str = "",
) -> w3.W3Weight:
    """Bit-losslessly pack a 2D `[N, K/2]` or 3D `[E, N, K/2]` portable W3 tensor into `W3Weight` on CPU."""
    levels = w3._codebook(codebook)
    k = codes_u8.shape[-1] * 2
    n = codes_u8.numel() // codes_u8.shape[-1]
    c2 = codes_u8.reshape(n, k // 2)
    s2 = scale_f8.reshape(n, k // w3.GROUP)
    r2 = _sanitize_row_scale(s2, row_f32.reshape(n).float(), name)

    planes_l, scales_l, rs_l = [], [], []
    step = max(128, (rows_per_chunk // 128) * 128)
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        q = unpack_nibbles(c2[lo:hi].to(device, non_blocking=True))
        sc = s2[lo:hi].to(device, non_blocking=True)
        rs = r2[lo:hi].to(device, non_blocking=True)
        m = w3.pack_codes(q, sc, rs, levels, rows_per_chunk=hi - lo)
        planes_l.append(m.planes.cpu())
        scales_l.append(m.scales.cpu())
        rs_l.append(m.row_scale.cpu())
        del q, sc, rs, m

    return w3.W3Weight(
        torch.cat(planes_l, dim=0).contiguous(),
        torch.cat(scales_l, dim=0).contiguous(),
        torch.cat(rs_l, dim=0).contiguous(),
        n,
        k,
        levels,
        w3.lut_of(levels),
    )


def _concat_parts(sd: dict[str, torch.Tensor], prefixes: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes = torch.cat([sd[f"{p}.w3_codes"] for p in prefixes], dim=0)
    scale = torch.cat([sd[f"{p}.w3_scale"] for p in prefixes], dim=0)
    rscale = torch.cat([sd[f"{p}.w3_row_scale"] for p in prefixes], dim=0)
    return codes, scale, rscale


def _verify_exact(codes_u8: torch.Tensor, scale_f8: torch.Tensor, row_f32: torch.Tensor, packed: w3.W3Weight, device: torch.device) -> None:
    """Verify exact bit-level code recovery and FP32 dequant parity on up to 256 rows."""
    rows = min(256, packed.out_features)
    k = packed.in_features
    c = unpack_nibbles(codes_u8.reshape(-1, k // 2)[:rows]).long()
    sc = scale_f8.reshape(-1, k // w3.GROUP)[:rows].float()
    rs = row_f32.reshape(-1)[:rows].float()
    lut = torch.tensor(packed.codebook, dtype=torch.float32)
    ref = lut[c.reshape(rows, k // w3.GROUP, w3.GROUP)] * (sc * rs.unsqueeze(-1)).unsqueeze(-1)
    ref = ref.reshape(rows, k)
    sub = w3.W3Weight(
        packed.planes[: rows // 32].to(device),
        packed.scales[: rows // 32].to(device),
        packed.row_scale[:rows].to(device),
        rows,
        k,
        packed.codebook,
        packed.lut,
    )
    if not torch.equal(w3.codes(sub).cpu(), c):
        raise RuntimeError("roundtrip code mismatch")
    diff = float((w3.dequantize(sub).cpu() - ref).abs().max().item())
    if diff > 1e-6:
        raise RuntimeError(f"roundtrip dequant mismatch: max_abs_diff={diff}")


def detect_expert_codebooks(codes_u8: torch.Tensor) -> tuple[str, str | None, str]:
    """Detect per-expert `lloyd` ('L') vs `zero8` ('Z') on a 3D `[E, N, K/2]` expert tensor.

    Returns `(uniform_codebook, per_expert_spec_or_None, summary)`.
    `lloyd` is symmetric (`c6/c1 ~ 1.00`), while `zero8` is asymmetric (`c6/c1 ~ 1.85`).
    """
    e = codes_u8.shape[0]
    sub = codes_u8[:, : min(256, codes_u8.shape[1]), :]
    q = unpack_nibbles(sub).reshape(e, -1)
    c1 = (q == 1).sum(dim=1).float().clamp_min(1.0)
    c6 = (q == 6).sum(dim=1).float()
    r61 = c6 / c1
    ambig = int(((r61 >= 1.20) & (r61 <= 1.40)).sum().item())
    if ambig > 0:
        raise ValueError(f"ambiguous codebook signature on {ambig}/{e} experts (r61 in [1.20, 1.40])")
    tags = "".join("Z" if float(v) > 1.30 else "L" for v in r61.tolist())
    n_z = tags.count("Z")
    n_l = e - n_z
    if n_z == 0:
        return "lloyd", None, f"lloyd({n_l}/{e})"
    if n_l == 0:
        return "zero8", None, f"zero8({n_z}/{e})"
    return "lloyd", tags, f"mixed(L={n_l}/Z={n_z})"


def check_expert_codebooks(detected: list[str], source_revision: str, log=print) -> str:
    """The sha256 of the detected per-expert tags (`detected`: one "<matrix>=<L|Z per expert>" each), compared with
    the pin when importing the pinned container: a histogram read the wrong way fails here instead of serving."""
    digest = hashlib.sha256("\n".join(detected).encode()).hexdigest()
    if source_revision != W3_REVISION:
        return digest
    if not W3_EXPERT_CODEBOOKS_SHA256:
        if log:
            log(f"WARNING: expert codebooks unchecked (no W3_EXPERT_CODEBOOKS_SHA256 pinned); detected sha256 {digest}")
    elif digest != W3_EXPERT_CODEBOOKS_SHA256:
        raise ValueError(f"expert codebooks detected in W3 {source_revision[:12]} hash to {digest}, not the pinned "
                         f"{W3_EXPERT_CODEBOOKS_SHA256}: some expert's lloyd/zero8 guess changed (per-layer summary above)")
    return digest


@torch.no_grad()
def import_container(
    source: Path,
    output: Path,
    *,
    target_revision: str,
    codebook: str = "lloyd",
    expert_w1_codebook: str | None = None,
    expert_w2_codebook: str | None = None,
    lm_head_codebook: str | None = None,
    auto_expert_codebook: bool = True,
    source_repo: str = "",
    source_revision: str = "",
    device: str = "cuda",
    rows_per_chunk: int = 16384,
    verify_roundtrip: bool = True,
    log=print,
) -> Path:
    if (output / "manifest.json").exists():
        raise FileExistsError(f"refusing to overwrite existing {output / 'manifest.json'}")
    output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    cb_lm = lm_head_codebook or codebook

    block_files = sorted(
        ((int(m.group(1)), p) for p in source.iterdir() if (m := _BLOCK_RE.match(p.name))),
        key=lambda item: item[0],
    )
    if not block_files:
        raise FileNotFoundError(f"no w3-b*.safetensors shards found in {source}")

    manifest: dict = {
        "format": FORMAT_VERSION,
        "target_revision": target_revision,
        "method": "hibana_w3_gptq_import",
        "source_repo": source_repo,
        "source_revision": source_revision,
        "weights": {},
    }

    t0 = time.perf_counter()
    checked_trunk = False
    checked_expert = False

    def _emit(
        name: str, c8: torch.Tensor, s8: torch.Tensor, r32: torch.Tensor, cb: str,
        check: bool = False, expert_spec: str | None = None,
    ) -> None:
        m = pack_matrix(c8, s8, r32, codebook=cb, device=dev, rows_per_chunk=rows_per_chunk, name=name)
        if check and verify_roundtrip:
            _verify_exact(c8, s8, r32, m, dev)
        entry = save_weight(output / f"{name}.safetensors", m)
        if expert_spec is not None:
            entry["expert_codebooks"] = expert_spec
            entry["expert_codebook_palette"] = {"L": "lloyd", "Z": "zero8"}
        manifest["weights"][name] = entry

    detected: list[str] = []

    def _pick_expert_cb(name: str, codes_u8: torch.Tensor, fixed: str | None) -> tuple[str, str | None, str]:
        if fixed is not None:
            return fixed, None, "fixed"
        if auto_expert_codebook:
            cb, spec, summary = detect_expert_codebooks(codes_u8)
            detected.append(f"{name}={spec or {'lloyd': 'L', 'zero8': 'Z'}[cb] * codes_u8.shape[0]}")
            return cb, spec, summary
        return codebook, None, "default"

    for blk_idx, path in block_files:
        tb = time.perf_counter()
        sd = load_file(str(path))
        sub_indices = {int(k.split(".")[1]) for k in sd if k.startswith("layers.")}
        if len(sub_indices) != 1:
            raise ValueError(f"{path.name}: expected exactly 1 sublayer index, got {sorted(sub_indices)}")
        sub_idx = next(iter(sub_indices))
        mapped_blk = SUBLAYER_BLOCKS[sub_idx]
        if mapped_blk != blk_idx:
            raise ValueError(f"{path.name}: layers.{sub_idx} maps to block {mapped_blk}, not {blk_idx}")

        is_gdp = f"layers.{sub_idx}.attention.wo_gate.w3_codes" in sd
        if is_gdp:
            qkvz = _concat_parts(sd, [
                f"layers.{sub_idx}.attention.wq",
                f"layers.{sub_idx}.attention.wk",
                f"layers.{sub_idx}.attention.wv",
                f"layers.{sub_idx}.attention.wo_gate",
            ])
            _emit(f"layers.{blk_idx}.mixer.qkvz", *qkvz, codebook, check=not checked_trunk)
            checked_trunk = True
            _emit(
                f"layers.{blk_idx}.mixer.out",
                sd[f"layers.{sub_idx}.attention.wo.w3_codes"],
                sd[f"layers.{sub_idx}.attention.wo.w3_scale"],
                sd[f"layers.{sub_idx}.attention.wo.w3_row_scale"],
                codebook,
            )
        else:
            wqkv = _concat_parts(sd, [
                f"layers.{sub_idx}.attention.wq",
                f"layers.{sub_idx}.attention.wk",
                f"layers.{sub_idx}.attention.wv",
            ])
            _emit(f"layers.{blk_idx}.mixer.wqkv", *wqkv, codebook, check=not checked_trunk)
            checked_trunk = True
            _emit(
                f"layers.{blk_idx}.mixer.wo",
                sd[f"layers.{sub_idx}.attention.wo.w3_codes"],
                sd[f"layers.{sub_idx}.attention.wo.w3_scale"],
                sd[f"layers.{sub_idx}.attention.wo.w3_row_scale"],
                codebook,
            )

        has_moe = f"layers.{sub_idx}.experts.w1.w3_codes" in sd
        moe_note = ""
        if has_moe:
            c1, s1, r1 = (sd[f"layers.{sub_idx}.experts.w1.{k}"] for k in ("w3_codes", "w3_scale", "w3_row_scale"))
            c2, s2, r2 = (sd[f"layers.{sub_idx}.experts.w2.{k}"] for k in ("w3_codes", "w3_scale", "w3_row_scale"))
            cb1, spec1, d1 = _pick_expert_cb(f"layers.{blk_idx}.experts.w1", c1, expert_w1_codebook)
            cb2, spec2, d2 = _pick_expert_cb(f"layers.{blk_idx}.experts.w2", c2, expert_w2_codebook)
            _emit(f"layers.{blk_idx}.experts.w1", c1, s1, r1, cb1, check=not checked_expert, expert_spec=spec1)
            _emit(f"layers.{blk_idx}.experts.w2", c2, s2, r2, cb2, check=not checked_expert, expert_spec=spec2)
            checked_expert = True
            moe_note = f" [w1={d1}, w2={d2}]"

        del sd
        drop_page_cache(path)
        if log:
            kind = ("GDP" if is_gdp else "Attn") + ("+MoE" if has_moe else "")
            log(f"  [b{blk_idx:02d}/{len(block_files) - 1:02d}] layers.{sub_idx:2d} -> block {blk_idx:2d} ({kind:8s}) "
                f"{time.perf_counter() - tb:.1f}s (total {time.perf_counter() - t0:.1f}s){moe_note}")
    if detected and not (expert_w1_codebook or expert_w2_codebook):
        digest = check_expert_codebooks(detected, source_revision, log)
        if log:
            log(f"  expert codebooks of {len(detected)} matrices: sha256 {digest}")

    head_path = source / "w3-head.safetensors"
    if head_path.is_file():
        th = time.perf_counter()
        sd = load_file(str(head_path))
        _emit("output", sd["output.w3_codes"], sd["output.w3_scale"], sd["output.w3_row_scale"], cb_lm, check=True)
        del sd
        drop_page_cache(head_path)
        if log:
            log(f"  [head] output ({cb_lm}) {time.perf_counter() - th:.1f}s")

    (output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    tot_gb = sum((output / e["file"]).stat().st_size for e in manifest["weights"].values()) / (1024**3)
    if log:
        log(f"imported {len(manifest['weights'])} matrices ({tot_gb:.2f} GiB) in {time.perf_counter() - t0:.1f}s -> {output}")
    return output


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True, help="Directory with w3-b*.safetensors + w3-head.safetensors")
    ap.add_argument("--output", type=Path, required=True, help="Destination Hibana W3 checkpoint directory")
    ap.add_argument("--codebook", default="lloyd", help="Codebook name for mixer projections (default: lloyd)")
    ap.add_argument("--expert-w1-codebook", default=None, help="Force codebook for experts.w1 (default: auto-detect)")
    ap.add_argument("--expert-w2-codebook", default=None, help="Force codebook for experts.w2 (default: auto-detect)")
    ap.add_argument("--lm-head-codebook", default=None, help="Override codebook for output LM head (default: --codebook)")
    ap.add_argument("--no-auto-expert-codebook", action="store_true", help="Disable per-expert lloyd/zero8 detection")
    ap.add_argument("--source-repo", default="", help="Optional HF repo ID recorded in manifest")
    ap.add_argument("--source-revision", default="", help="Optional HF revision recorded in manifest")
    ap.add_argument("--device", default="cuda", help="Packing device (cuda or cpu)")
    ap.add_argument("--rows-per-chunk", type=int, default=16384, help="Rows packed per GPU chunk")
    args = ap.parse_args()

    from hibana import target as targets

    t = targets.get("nemochonk")
    import_container(
        args.source,
        args.output,
        target_revision=t.model_revision,
        codebook=args.codebook,
        expert_w1_codebook=args.expert_w1_codebook,
        expert_w2_codebook=args.expert_w2_codebook,
        lm_head_codebook=args.lm_head_codebook,
        auto_expert_codebook=not args.no_auto_expert_codebook,
        source_repo=args.source_repo,
        source_revision=args.source_revision,
        device=args.device,
        rows_per_chunk=args.rows_per_chunk,
    )


if __name__ == "__main__":
    main()
