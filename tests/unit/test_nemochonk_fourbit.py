"""Which NemoChonk layers HIBANA_NEMOCHONK_4BIT selects."""
import pytest

pytest.importorskip("torch")
from hibana.model.nemochonk.linear import fourbit_enabled  # noqa: E402


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HIBANA_NEMOCHONK_4BIT", raising=False)
    assert not fourbit_enabled("layers.0.attention", "gdp")


def test_families_and_the_drafter_are_separate(monkeypatch):
    monkeypatch.setenv("HIBANA_NEMOCHONK_4BIT", "gdp, shared")
    assert fourbit_enabled("layers.0.attention", "gdp") and fourbit_enabled("layers.5.shared_experts", "shared")
    assert not fourbit_enabled("layers.0.ffn", "ffn") and not fourbit_enabled("mtp_layers.0.attention", "gdp")
    monkeypatch.setenv("HIBANA_NEMOCHONK_4BIT", "mtp")
    assert fourbit_enabled("mtp_layers.0.attention", "gdp") and not fourbit_enabled("layers.0.attention", "gdp")
