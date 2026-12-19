"""Low-rank adapters on the Flash-Next family's trunk projections (`FlashNext.attach_adapters`) on the pinned checkpoint:
every path adds them (prefill, plain decode and speculative verify, eager and in CUDA graphs, host and device
acceptance, the 3-bit decode copies), so the tokens the model emits with adapters carry the logprobs of the model with
them, not those of the model without them. With the BF16 trunk "with them" is the adapters merged into its weights; with
the 3-bit copies, which merge nothing, a prefill with the adapters attached (calls of more than 64 rows keep FP8)."""
import gc

import pytest
import torch

from hibana import target as targets
from hibana.engine.sampler import SamplingParams
from hibana.model.flashnext.linear import Adapter

PROMPTS = [
    "Return only JSON with keys city and country for the capital of France.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Explain in three sentences how a hash map resolves collisions.",
    "List the first five prime numbers separated by commas.",
]
LAYERS = 4  # adapters on the last four layers (three GDN, one attention: every adapted projection kind)


def chat(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.fixture(scope="module", params=[("flashnext", "bf16"), ("qwen4", "bf16"), ("flashnext", "w3")], ids=lambda p: "-".join(p))
def runtime(request):
    from hibana.cache.spec_budget import SpecConfig
    from hibana.engine import config
    from hibana.engine.executor import Executor
    from hibana.launch.settings import resolve
    name, numerics = request.param
    target = targets.get(name)
    try:
        snap = target.snapshot_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    numeric = dict(flashnext_trunk="bf16", w3_decode=False, w3_checkpoint=None)
    if numerics == "w3":
        current = resolve(name, "fast").w3_root / f"{name}-current"
        if not (current / "manifest.json").is_file():
            pytest.skip(f"no 3-bit checkpoint at {current}")
        numeric = dict(flashnext_trunk="fp8", w3_decode=True, w3_checkpoint=str(current.resolve()))
    gc.collect()
    torch.cuda.empty_cache()
    # Adapters on the last layers only: through many layers a perturbed model amplifies small differences between
    # forwards (row-count-dependent GEMMs, FP4 expert activations) into tenths of a nat.
    with config.using(config.current().replace(target=name, **numeric)):
        model = targets.load_model(target, snap)
        gen = torch.Generator(device="cuda").manual_seed(0)
        adapters = {}
        for name, lin in model.linears():
            if name.split(".", 2)[-1] in model.ADAPTER_TARGETS and int(name.split(".")[1]) >= len(model.layers) - LAYERS:
                n, k = lin.out_features, lin.in_features
                a = (torch.randn(8, k, device="cuda", generator=gen) / k ** 0.5).to(torch.bfloat16)
                b = (torch.randn(n, 8, device="cuda", generator=gen) * lin.weight.float().std()).to(torch.bfloat16)
                adapters[name] = Adapter(a, b, 16.0)  # about half the emitted tokens then move a nat or more
        model.attach_adapters(adapters)
        torch.cuda.empty_cache()
        ex = Executor(model, log=print, max_batch=4, max_context=8192, spec_config=SpecConfig("mtp", 4, "reconstruct", "bf16", None))
        ex.capture_graphs(log=print)
        ex.warmup(log=print)
    yield ex, target.tokenizer(snap), adapters, numerics
    ex.flush_cache()
    del ex, model
    gc.collect()
    torch.cuda.empty_cache()


def rescored(model, reqs) -> torch.Tensor:
    """Every emitted token's logprob under a stand-alone prefill of prompt + output."""
    out = []
    with torch.inference_mode():
        for r in reqs:
            ids = torch.tensor(r.prompt_ids + r.output_ids[:-1], device=model.device)
            lp = torch.log_softmax(model.logits(model.prefill(ids)["norm"][len(r.prompt_ids) - 1:]).float(), -1)
            out.append(lp.gather(1, torch.tensor(r.output_ids, device=model.device)[:, None]).squeeze(1))
    return torch.cat(out)


@pytest.mark.parametrize("graphs, device_accept", [(False, False), (True, False), (True, True)])
def test_adapters_decode_as_their_merged_weights(runtime, graphs, device_accept):
    ex, tok, adapters, numerics = runtime
    spec, model = ex.spec, ex.model
    vg, dg, da = spec.verify_graphs, spec.proposer.graphs, spec.device_accept
    spec.device_accept = device_accept
    ex.use_graphs = graphs
    if not graphs:
        spec.verify_graphs, spec.proposer.graphs = None, None
    try:
        ex.flush_cache()
        params = SamplingParams(max_new_tokens=32, logprobs=True)
        first = ex.generate(chat(tok, PROMPTS[0]), params)  # one request: plain decode steps as well as rounds
        reqs = [first] + ex.generate_batch([(chat(tok, p), params) for p in PROMPTS[1:]])
    finally:
        spec.verify_graphs, spec.proposer.graphs, spec.device_accept = vg, dg, da
        ex.use_graphs = True
    assert ex.spec.emitted > 0
    linears = dict(model.linears())
    saved = {name: linears[name].weight.clone() for name in adapters}
    try:
        merged = rescored(model, reqs) if numerics == "w3" else None
        model.attach_adapters({name: None for name in adapters})
        base = rescored(model, reqs)
        if merged is None:
            for name, ad in adapters.items():
                linears[name].weight += (ad.scale * ad.b.float() @ ad.a.float()).to(torch.bfloat16)
            merged = rescored(model, reqs)
    finally:
        for name, w in saved.items():
            linears[name].weight.copy_(w)
        model.attach_adapters(adapters)
    # The rescoring is a different forward (its GEMMs see other row counts, which the model amplifies), so
    # compare where the adapters matter: tokens the merged and base models give logprobs a nat apart.
    reported = torch.tensor([lp for r in reqs for lp in r.output_logprobs], device=merged.device)
    apart = (merged - base).abs() > 1.0
    closer = ((reported - merged).abs() < (reported - base).abs())[apart].float().mean().item()
    print(f"graphs={graphs} device_accept={device_accept}: {int(apart.sum())} of {len(reported)} tokens a nat apart, "
          f"closer to merged {closer:.3f}")
    assert apart.sum() >= 10 and closer > 0.75
