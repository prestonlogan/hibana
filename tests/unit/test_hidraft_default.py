"""Whether a DFlash2 draft uses HiDraft (proposers/parallel.hidraft_on): HIBANA_HIDRAFT unset turns it on where
it applies, on one Spark; 1 requires it; 0 turns it off."""

from types import SimpleNamespace

import pytest

from hibana.engine.config import EngineConfig
from hibana.proposers import parallel

DRAFT = {'layer_types': ['sliding_attention'] * 5, 'rope_parameters': {'rope_type': 'default', 'rope_theta': 1e6}}


@pytest.fixture
def one_spark(monkeypatch):
    tp = SimpleNamespace(size=1)
    monkeypatch.setattr('hibana.distributed.get_tp_info', lambda: tp)
    monkeypatch.setattr('hibana.cache.ssd_store.memory_backed', lambda path: None)
    return tp


def target(family):
    return SimpleNamespace(family=family)


@pytest.mark.parametrize('value, expected', [(None, None), ('', None), ('1', True), ('0', False)])
def test_the_setting_has_three_states(value, expected):
    env = {} if value is None else {'HIBANA_HIDRAFT': value}
    assert EngineConfig.from_env(env).hidraft is expected


def test_the_former_names_are_still_read():
    cfg = EngineConfig.from_env({'HIBANA_DRAFT_PAGES': '0', 'HIBANA_DRAFT_RECENT': '256', 'HIBANA_DRAFT_PAGES_WAIT': '1'})
    assert (cfg.hidraft, cfg.hidraft_recent, cfg.hidraft_wait) == (False, 256, True)
    assert EngineConfig.from_env({'HIBANA_DRAFT_PAGES': '0', 'HIBANA_HIDRAFT': '1'}).hidraft  # the new name wins


def test_unset_turns_it_on_where_it_applies(one_spark):
    cfg = EngineConfig()
    for family in parallel.PAGE_TARGETS:
        assert parallel.hidraft_on(cfg, DRAFT, target(family), cuda=True)
    assert not parallel.hidraft_on(cfg, DRAFT, target('nemotron'), cuda=True)  # no queries returned: quietly off
    assert not parallel.hidraft_on(cfg, DRAFT, target('qwen38'), cuda=False)
    assert not parallel.hidraft_on(cfg, {**DRAFT, 'layer_types': ['full_attention'] * 5}, target('qwen38'), cuda=True)
    assert not parallel.hidraft_on(cfg, {**DRAFT, 'rope_parameters': {'rope_type': 'yarn'}}, target('qwen38'), cuda=True)
    one_spark.size = 2  # not run on two Sparks: off unless asked for
    assert not parallel.hidraft_on(cfg, DRAFT, target('qwen38'), cuda=True)
    assert parallel.hidraft_on(cfg.replace(hidraft=True), DRAFT, target('qwen38'), cuda=True)


def test_one_requires_it_and_zero_turns_it_off(one_spark):
    on, off = EngineConfig().replace(hidraft=True), EngineConfig().replace(hidraft=False)
    with pytest.raises(ValueError, match='HIBANA_HIDRAFT needs a target'):
        parallel.hidraft_on(on, DRAFT, target('nemotron'), cuda=True)
    assert not parallel.hidraft_on(off, DRAFT, target('qwen38'), cuda=True)


def test_a_memory_backed_directory_turns_it_off(monkeypatch, one_spark):
    monkeypatch.setattr('hibana.cache.ssd_store.memory_backed', lambda path: 'tmpfs')
    assert not parallel.hidraft_on(EngineConfig(), DRAFT, target('qwen38'), cuda=True)
    with pytest.raises(ValueError, match='NVMe'):
        parallel.hidraft_on(EngineConfig().replace(hidraft=True), DRAFT, target('qwen38'), cuda=True)
