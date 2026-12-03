"""The NVFP4 verify-attention probe runs separately from the Flash-Next server."""

import json
import statistics
import sys

import torch

from hibana.kernels.verify_attn_cuda import verify_attention, verify_splits

device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(device)
if "RTX PRO 6000 Blackwell" not in props.name or (props.major, props.minor) != (12, 0):
    raise RuntimeError(f"expected an RTX PRO 6000 Blackwell, found {props.name}")
sms = props.multi_processor_count
baseline = sys.argv[1] == "baseline"
if baseline:
    limits = None
else:
    from hibana.hardware.tuning import tuning_for

    limits = tuning_for(device).verify_attention

torch.manual_seed(598)
fixtures = []
for batch, length in ((1, 65536), (4, 16384)):
    pages = batch * length
    q = torch.randn(batch * 16, 24, 256, device=device, dtype=torch.bfloat16)
    kv = tuple(torch.randint(0, 256, (pages, 1, 4, 128), device=device, dtype=torch.uint8) for _ in range(2))
    scales = torch.ones((pages, 1, 4, 16), device=device).to(torch.float8_e4m3fn)
    indptr = torch.arange(0, pages + 1, length, dtype=torch.int32, device=device)
    indices = torch.arange(pages, dtype=torch.int32, device=device)
    qo = torch.arange(0, batch * 16 + 1, 16, dtype=torch.int32, device=device)
    fixtures.append((batch, (q, kv, (scales, scales), indptr, indices, qo, 256 ** -0.5)))

samples = [[], [], []]
for batch, fixture in fixtures:
    default_splits = verify_splits(batch, 4, sms)
    splits = default_splits if limits is None else verify_splits(batch, 4, sms, limits)
    expected = verify_attention(*fixture, splits=default_splits)
    actual = verify_attention(*fixture, splits=splits)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.004)
    for sample in samples:
        for _ in range(5):
            verify_attention(*fixture, splits=splits)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(30):
            verify_attention(*fixture, splits=splits)
        end.record()
        end.synchronize()
        sample.append(start.elapsed_time(end) / 30)
print(json.dumps({"sms": sms, "verify_ms": [statistics.mean(sample) for sample in samples]}))
