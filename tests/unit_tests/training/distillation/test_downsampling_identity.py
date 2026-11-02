# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest

from megatron.training.distillation import utils
from megatron.training.distillation.cached_logits_loss import (
    LegacyTeacherTarDataset,
    TeacherTarDataset,
)
from megatron.training.utils import get_blend_and_blend_per_split


def _args(**overrides):
    values = dict(
        data_path=None,
        data_args_path=None,
        train_data_path=["1", "/dataset/source"],
        valid_data_path=None,
        test_data_path=None,
        per_split_data_args_path=None,
        train_data_down_sampling_prob_override=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _dataset(**overrides):
    blend, blend_per_split = get_blend_and_blend_per_split(
        _args(**overrides), allow_per_source_downsampling=True
    )
    return SimpleNamespace(blend=blend, blend_per_split=blend_per_split, random_seed=1234)


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_data_path": ["1", "/dataset/source", "0.5"]},
        {"train_data_down_sampling_prob_override": 0.5},
    ],
)
def test_cached_logits_rejects_effective_downsampling(overrides):
    with pytest.raises(ValueError, match="does not support training-data downsampling"):
        utils._blend_identifiers(_dataset(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_data_path": ["1", "/dataset/source", "1.0"]},
        {"train_data_down_sampling_prob_override": 1.0},
        {
            "train_data_path": ["1", "/dataset/source", "0.5"],
            "train_data_down_sampling_prob_override": 1.0,
        },
    ],
)
def test_probability_one_preserves_legacy_cached_logits_identity(overrides):
    assert utils._blend_identifiers(_dataset(**overrides)) == utils._blend_identifiers(_dataset())


def test_cached_logits_rejects_downsampling_from_python_configuration(monkeypatch):
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            dataset=SimpleNamespace(
                blend=None,
                random_seed=1234,
                blend_per_split=[(["source"], [1.0], [0.5]), None, None],
            )
        ),
        train=SimpleNamespace(train_samples=64),
        rng=SimpleNamespace(seed=1234),
    )
    monkeypatch.setattr(utils, "get_run_config", lambda: cfg)

    with pytest.raises(ValueError, match="does not support training-data downsampling"):
        utils.compute_dataset_hash()


@pytest.mark.parametrize("dataset_class", [TeacherTarDataset, LegacyTeacherTarDataset])
def test_ignore_hash_does_not_bypass_effective_dataset_guard(monkeypatch, dataset_class):
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            dataset=SimpleNamespace(
                blend=None,
                random_seed=1234,
                blend_per_split=[(["source"], [1.0], [0.5]), None, None],
            )
        )
    )
    monkeypatch.setattr(utils, "is_run_config_initialized", lambda: True)
    monkeypatch.setattr(utils, "get_run_config", lambda: cfg)

    with pytest.raises(ValueError, match="does not support training-data downsampling"):
        dataset_class("/unused", cp_rank=0, cp_size=1, dp_rank=0, dp_size=1, ignore_hash=True)


def test_effective_probability_one_is_supported(monkeypatch):
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            dataset=SimpleNamespace(blend_per_split=[(["source"], [1.0], [1.0]), None, None])
        )
    )
    monkeypatch.setattr(utils, "is_run_config_initialized", lambda: True)
    monkeypatch.setattr(utils, "get_run_config", lambda: cfg)
    utils.validate_cached_logits_dataset()
