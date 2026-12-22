"""The ``mlh4stv15`` recipe (KOM-1406): ``mlh4`` plus the short-term value head at weight 1.5."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from komugi.campaign.loop import LOSS_RECIPES, RECIPE_MLH4, RECIPE_MLH4_STV15, recipe_is_mlh
from komugi.train.losses import LossAssembler, LossConfig
from komugi.train.wiring import MLH4_RECIPE, MLH4_STV15_RECIPE


def test_it_is_mlh4_with_the_head_on_at_one_and_a_half() -> None:
    assert RECIPE_MLH4_STV15 == "mlh4stv15"
    assert LOSS_RECIPES["mlh4stv15"] is MLH4_STV15_RECIPE
    changed = {
        f.name: getattr(MLH4_STV15_RECIPE, f.name)
        for f in dataclasses.fields(LossConfig)
        if getattr(MLH4_STV15_RECIPE, f.name) != getattr(MLH4_RECIPE, f.name)
    }
    assert changed == {"short_term_value_enabled": True, "short_term_value_weight": 1.5}


def test_mlh4_is_unedited() -> None:
    assert LOSS_RECIPES[RECIPE_MLH4] is MLH4_RECIPE
    assert MLH4_RECIPE.mlh_weight == 4.0
    assert MLH4_RECIPE.short_term_value_enabled is False
    assert MLH4_RECIPE.short_term_value_weight == 0.0


def test_it_is_in_the_moves_left_family() -> None:
    assert recipe_is_mlh("mlh4stv15") is True


def test_the_total_gains_one_and_a_half_times_the_heads_error() -> None:
    logits = torch.tensor([[0.5, -0.5, 0.0], [0.0, 1.0, -1.0]], dtype=torch.float64)
    target = torch.tensor([[0.5, 0.25, 0.25], [0.0, 1.0, 0.0]], dtype=torch.float64)
    outputs = {
        "policy_logits": logits,
        "soft_policy_logits": logits,
        "wdl_logits": logits,
        "mlh": torch.tensor([0.25, 0.5], dtype=torch.float64),
        "short_term_value": torch.tensor([[0.5, -0.25, 0.75], [0.0, 0.0, 0.0]], dtype=torch.float64),
    }
    targets = {
        "policy_target": target,
        "wdl_target": target,
        "mlh_target": torch.tensor([0.5, 0.5], dtype=torch.float64),
        "short_term_value": torch.tensor([[0.25, 0.25, -0.25], [0.5, -0.5, 1.0]], dtype=torch.float64),
    }
    weight = torch.ones(2, dtype=torch.float64)
    base, base_heads = LossAssembler(MLH4_RECIPE)(outputs, targets, sample_weight=weight)
    total, heads = LossAssembler(MLH4_STV15_RECIPE)(outputs, targets, sample_weight=weight)
    # row 0: (0.0625 + 0.25 + 1.0) / 3 = 0.4375; row 1: (0.25 + 0.25 + 1.0) / 3 = 0.5; mean 0.46875
    assert float(heads["short_term_value"]) == pytest.approx(0.46875, abs=1e-12)
    assert "short_term_value" not in base_heads
    assert float(total) - float(base) == pytest.approx(1.5 * 0.46875, abs=1e-9)
    for head, loss in base_heads.items():
        assert float(heads[head]) == float(loss)
