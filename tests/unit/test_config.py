from types import SimpleNamespace

import pytest
import torch

from hibana import config


def test_layer_types_pattern(snapshot):
    cfg = config.load_model_config(snapshot)
    types = config.layer_types(cfg)
    assert types.count("full_attention") == 16
    assert types.count("linear_attention") == 48
    assert all(t == "full_attention" for t in types[3::4])


def test_check_without_gpu(snapshot):
    report = config.check(require_gpu=False)
    assert report["revision"] == config.MODEL_REVISION
    assert report["snapshot"] == str(snapshot)


@pytest.mark.parametrize("name, capability, total, expected", [
    ("NVIDIA GB10", (12, 1), 128, config.GB10),
    ("NVIDIA RTX PRO 6000 Blackwell", (12, 0), 95.6, config.RTX_PRO_6000),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), 95.6, config.RTX_PRO_6000),
    ("NVIDIA GeForce RTX 5090", (12, 0), 32, None),
    ("NVIDIA RTX PRO 6000 Blackwell", (12, 1), 95.6, None),
])
def test_hardware_profile_matches_device_name_and_capability(monkeypatch, name, capability, total, expected):
    from hibana.hardware import device_profile

    props = SimpleNamespace(name=name, major=capability[0], minor=capability[1], total_memory=int(total * 2**30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    if expected is None:
        with pytest.raises(RuntimeError, match="unsupported GPU"):
            device_profile("cuda:0")
    else:
        assert device_profile("cuda:0") is expected


def test_discrete_profile_requires_device_memory_even_on_large_host(monkeypatch):
    from hibana.hardware import device_profile

    props = SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell", major=12, minor=0, total_memory=80 * 2**30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    with pytest.raises(RuntimeError, match="90 GiB of device memory"):
        device_profile("cuda:0")
