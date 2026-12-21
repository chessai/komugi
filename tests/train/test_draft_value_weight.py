"""KOM-1357 (KOM-1349 Stage 2 U2): B's draft-row bootstrap mix and loss weight.

Design §3.1 items 1-4: :func:`~komugi.train.wiring.draft_bootstrap_target` and
:func:`~komugi.train.wiring.draft_row_weights`, the ``StepConfig``/
``CampaignConfig`` knobs that drive them, and the missing-``draft_outcome``
rule (design review T4) that keeps every existing hand-built train batch
trained exactly as before.

``_sample``/``_batch``/``_tiny_net`` below are the pattern
``tests/train/test_step_unit.py`` (l.86-122) uses, reimplemented here rather
than imported so this file stands on its own.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch

from komugi.campaign import bucket_loop
from komugi.campaign import loop as campaign_loop
from komugi.campaign.loop import CampaignConfig
from komugi.modes import MODE_FULL
from komugi.net import HeadsConfig, KomugiNet, NetConfig, TrunkConfig
from komugi.terminations import TERMINATION_DECISIVE, TERMINATION_DRAW
from komugi.train.losses import (
    HEAD_WDL,
    WDL_LOGITS,
    WDL_TARGET,
    LossAssembler,
    LossConfig,
)
from komugi.train.shards import stack_samples
from komugi.train.step import StepConfig, TrainStep
from komugi.train.wiring import (
    P0A_RECIPE,
    cap_row_weights,
    draft_bootstrap_target,
    draft_row_weights,
)

_PLANES = 4
_ACTIONS = 81

_WDL = torch.tensor(
    [[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=torch.float32
)
"""The literal batch's ``wdl_target`` column (s10 B)."""

_DRAFT_OUTCOME = torch.tensor(
    [
        [0.9510634, 0.0265881, 0.0223485],
        [0.0223485, 0.0265881, 0.9510634],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ],
    dtype=torch.float32,
)
"""Rows 0-1 are the H16 relabel vectors (s10 B); rows 2-3 are non-draft."""

_LOGITS = torch.tensor(
    [[0.5, 0, -0.5], [0.1, 0.2, 0.3], [0, 1, 0], [-1, 0, 1]], dtype=torch.float32
)
"""The literal batch's WDL logits (s10 B)."""

_TERMINATION = torch.tensor(
    [TERMINATION_DECISIVE, TERMINATION_DECISIVE, TERMINATION_DRAW, TERMINATION_DECISIVE],
    dtype=torch.int64,
)
"""The literal batch's ``termination`` column: row 2 is the lone draw."""


def _tiny_net(seed: int = 7) -> KomugiNet:
    """A one-block, 81-action net: big enough to wire, small enough to run."""
    trunk = TrunkConfig(in_planes=_PLANES, channels=8, blocks=1, gpool_every=3, seed=seed)
    heads = HeadsConfig(channels=8, num_actions=_ACTIONS, policy_planes=1, seed=seed)
    return KomugiNet(NetConfig(trunk=trunk, heads=heads))


def _sample(
    row: int,
    *,
    search_mode: int = MODE_FULL,
    termination: int = TERMINATION_DECISIVE,
) -> dict[str, torch.Tensor]:
    """One :data:`komugi.selfplay.records.SCHEMA`-shaped row, hand-built."""
    generator = torch.Generator().manual_seed(1000 + row)
    policy = torch.rand(_ACTIONS, generator=generator) + 0.05
    wdl = torch.zeros(3)
    wdl[row % 3] = 1.0
    return {
        "observation": torch.rand(
            (_PLANES, 9, 9), generator=generator, dtype=torch.float32
        ),
        "policy_target": policy / policy.sum(),
        "wdl_target": wdl,
        "mlh_target": torch.tensor(0.25 * (row + 1), dtype=torch.float32),
        "policy_kl": torch.tensor(0.5 * row, dtype=torch.float32),
        "ply": torch.tensor(row, dtype=torch.int64),
        "search_mode": torch.tensor(search_mode, dtype=torch.int64),
        "termination": torch.tensor(termination, dtype=torch.int64),
    }


def _batch(rows: int = 4) -> dict[str, torch.Tensor]:
    """Stack `rows` hand-built samples into a batch, no ``draft_outcome``."""
    return stack_samples([_sample(row) for row in range(rows)])


def _wdl_loss(target: torch.Tensor, weight: torch.Tensor) -> float:
    """One WDL-only pass through :class:`LossAssembler`, against `_LOGITS`."""
    assembler = LossAssembler(LossConfig(policy_enabled=False))
    _, per_head = assembler(
        {WDL_LOGITS: _LOGITS},
        {WDL_TARGET: target},
        sample_weight=torch.ones(4),
        head_sample_weight={HEAD_WDL: weight},
    )
    return float(per_head[HEAD_WDL])


def _step_config_calls(source: str) -> list[ast.Call]:
    """Return every ``StepConfig(...)`` call in `source`, parsed rather than grepped."""
    tree = ast.parse(textwrap.dedent(source))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "StepConfig"
    ]


def _wired_from_campaign(calls: list[ast.Call], field: str) -> list[ast.Call]:
    """Return the calls among `calls` that pass ``field=campaign.field``."""
    return [
        call
        for call in calls
        for keyword in call.keywords
        if keyword.arg == field
        and isinstance(keyword.value, ast.Attribute)
        and keyword.value.attr == field
        and isinstance(keyword.value.value, ast.Name)
        and keyword.value.value.id == "campaign"
    ]


def _campaign(root: Path) -> CampaignConfig:
    """A minimal valid single-iteration campaign rooted at `root`."""
    return CampaignConfig(
        iterations=1,
        run_seed=0,
        root=str(root),
        steps_per_iteration=1,
        batch_size=2,
        lr=1e-3,
        workers=1,
        games_per_worker=1,
    )


def test_bootstrap_target_literal() -> None:
    expected = torch.tensor(
        [
            [0.9608507, 0.0212705, 0.0178788],
            [0.0178788, 0.0212705, 0.9608507],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    out = draft_bootstrap_target(_WDL, _DRAFT_OUTCOME, 0.8)
    assert torch.allclose(out, expected, rtol=0, atol=1e-6)


def test_bootstrap_beta0_identity() -> None:
    out = draft_bootstrap_target(_WDL, _DRAFT_OUTCOME, 0.0)
    assert torch.equal(out, _WDL)


def test_draft_row_weights_literal() -> None:
    weights = draft_row_weights(_DRAFT_OUTCOME, 4.0)
    assert torch.equal(weights, torch.tensor([4.0, 4.0, 1.0, 1.0]))

    composed = weights * cap_row_weights(_TERMINATION, 0.25)
    assert torch.equal(composed, torch.tensor([4.0, 4.0, 0.25, 1.0]))


def test_wdl_loss_relative_literal() -> None:
    cap = cap_row_weights(_TERMINATION, 0.25)

    today = _wdl_loss(_WDL, draft_row_weights(_DRAFT_OUTCOME, 1.0) * cap)
    assert today == pytest.approx(0.6854399, abs=1e-6)

    boosted_target = draft_bootstrap_target(_WDL, _DRAFT_OUTCOME, 0.8)
    loss_c4 = _wdl_loss(boosted_target, draft_row_weights(_DRAFT_OUTCOME, 4.0) * cap)
    assert loss_c4 == pytest.approx(0.8012092, abs=1e-6)

    loss_c1 = _wdl_loss(boosted_target, draft_row_weights(_DRAFT_OUTCOME, 1.0) * cap)
    assert loss_c1 == pytest.approx(0.6959682, abs=1e-6)


def test_defaults_ignore_draft_outcome() -> None:
    cap = cap_row_weights(_TERMINATION, 0.25)
    at_defaults = _wdl_loss(
        draft_bootstrap_target(_WDL, _DRAFT_OUTCOME, 0.0),
        draft_row_weights(_DRAFT_OUTCOME, 1.0) * cap,
    )
    assert at_defaults == pytest.approx(0.6854399, abs=1e-6)

    net_h16 = _tiny_net()
    net_wdl_copy = _tiny_net()
    batch_h16 = _batch()
    batch_h16["draft_outcome"] = _DRAFT_OUTCOME
    batch_wdl_copy = _batch()
    batch_wdl_copy["draft_outcome"] = batch_wdl_copy[WDL_TARGET].clone()

    TrainStep(net_h16, LossAssembler(P0A_RECIPE), StepConfig(batch_size=4, lr=5e-3)).run(
        batch_h16
    )
    TrainStep(
        net_wdl_copy, LossAssembler(P0A_RECIPE), StepConfig(batch_size=4, lr=5e-3)
    ).run(batch_wdl_copy)

    for (name, a), (_, b) in zip(
        net_h16.named_parameters(), net_wdl_copy.named_parameters(), strict=True
    ):
        assert torch.equal(a, b), (
            f"{name} diverged: defaults must ignore draft_outcome entirely"
        )


def test_missing_column_default_ok() -> None:
    batch = _batch()
    assert "draft_outcome" not in batch
    metrics = TrainStep(
        _tiny_net(), LossAssembler(P0A_RECIPE), StepConfig(batch_size=4, lr=5e-3)
    ).run(batch)
    assert HEAD_WDL in metrics


def test_missing_column_nondefault_refused() -> None:
    batch = _batch()
    step = TrainStep(
        _tiny_net(),
        LossAssembler(P0A_RECIPE),
        StepConfig(batch_size=4, lr=5e-3, draft_value_weight=4.0),
    )
    with pytest.raises(KeyError, match="draft_outcome"):
        step.run(batch)


def test_campaign_fields_reach_step(tmp_path: Path) -> None:
    base = _campaign(tmp_path)
    assert base.draft_bootstrap_beta == 0.0
    assert base.draft_value_weight == 1.0
    custom = dataclasses.replace(base, draft_bootstrap_beta=0.8, draft_value_weight=4.0)
    assert custom.draft_bootstrap_beta == 0.8
    assert custom.draft_value_weight == 4.0

    for fn in (campaign_loop.run_campaign, bucket_loop._trainer_for):
        calls = _step_config_calls(inspect.getsource(fn))
        assert len(calls) == 1, f"{fn.__name__} builds {len(calls)} StepConfigs"
        for field in ("draft_bootstrap_beta", "draft_value_weight"):
            wired = _wired_from_campaign(calls, field)
            assert len(wired) == 1, (
                f"{fn.__name__}'s StepConfig does not pass {field}=campaign.{field}"
            )


def test_refusals() -> None:
    for bad_beta in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="draft_bootstrap_beta"):
            StepConfig(batch_size=2, lr=1e-3, draft_bootstrap_beta=bad_beta)
        with pytest.raises(ValueError, match="draft_bootstrap_beta"):
            CampaignConfig(
                iterations=1,
                run_seed=0,
                root="r",
                steps_per_iteration=1,
                batch_size=2,
                lr=1e-3,
                workers=1,
                games_per_worker=1,
                draft_bootstrap_beta=bad_beta,
            )
    for bad_c in (0.5, 17.0, float("nan")):
        with pytest.raises(ValueError, match="draft_value_weight"):
            StepConfig(batch_size=2, lr=1e-3, draft_value_weight=bad_c)
        with pytest.raises(ValueError, match="draft_value_weight"):
            CampaignConfig(
                iterations=1,
                run_seed=0,
                root="r",
                steps_per_iteration=1,
                batch_size=2,
                lr=1e-3,
                workers=1,
                games_per_worker=1,
                draft_value_weight=bad_c,
            )


_EXPECTED_TARGET = torch.tensor(
    [
        [0.9608507, 0.0212705, 0.0178788],
        [0.0178788, 0.0212705, 0.9608507],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=torch.float32,
)
"""KOM-1357 review F1/F2.

``_nondefault_sample``/``_nondefault_batch`` are this file's ``_sample``/
``_batch`` under non-colliding names: they differ (literal per-row
``wdl_target``/``termination`` from the global s10 B tensors, rather than
the row-parity pattern the existing helpers build), so review F1's "a
second capture chains the spies" pitfall note applies only to ``_capture``
below, not to these.
"""


def _nondefault_sample(row: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1000 + row)
    policy = torch.rand(_ACTIONS, generator=g) + 0.05
    return {
        "observation": torch.rand((_PLANES, 9, 9), generator=g, dtype=torch.float32),
        "policy_target": policy / policy.sum(),
        "wdl_target": _WDL[row].clone(),
        "mlh_target": torch.tensor(0.25 * (row + 1), dtype=torch.float32),
        "policy_kl": torch.tensor(0.5 * row, dtype=torch.float32),
        "ply": torch.tensor(row, dtype=torch.int64),
        "search_mode": torch.tensor(MODE_FULL, dtype=torch.int64),
        "termination": _TERMINATION[row].clone(),
    }


def _nondefault_batch(with_column: bool) -> dict[str, torch.Tensor]:
    batch = stack_samples([_nondefault_sample(r) for r in range(4)])
    if with_column:
        batch["draft_outcome"] = _DRAFT_OUTCOME.clone()
    return batch


_REAL_CALL = LossAssembler.__call__


def _capture(monkeypatch: pytest.MonkeyPatch, **knobs: Any) -> dict[str, Any]:
    """Run one step and record the WDL target and every head multiplier the
    assembler was handed."""
    seen: dict[str, Any] = {}
    real = _REAL_CALL  # the unpatched method: a second capture must not chain spies

    def spy(
        self: LossAssembler,
        outputs: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
        **kw: Any,
    ) -> Any:
        seen["target"] = targets[WDL_TARGET].clone()
        seen["weights"] = {k: v.clone() for k, v in kw["head_sample_weight"].items()}
        return real(self, outputs, targets, **kw)

    monkeypatch.setattr(LossAssembler, "__call__", spy)
    TrainStep(
        _tiny_net(),
        LossAssembler(P0A_RECIPE),
        StepConfig(batch_size=4, lr=5e-3, cap_row_value_weight=0.25, **knobs),
    ).run(_nondefault_batch(with_column=True))
    return seen


def test_nondefault_step_applies_mix_and_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _capture(monkeypatch, draft_bootstrap_beta=0.8, draft_value_weight=4.0)
    assert torch.allclose(arm["target"], _EXPECTED_TARGET, rtol=0, atol=1e-6)
    assert torch.equal(arm["weights"][HEAD_WDL], torch.tensor([4.0, 4.0, 0.25, 1.0]))


def test_nondefault_step_touches_only_the_wdl_head(monkeypatch: pytest.MonkeyPatch) -> None:
    today = _capture(monkeypatch)
    arm = _capture(monkeypatch, draft_bootstrap_beta=0.8, draft_value_weight=4.0)
    assert set(arm["weights"]) == set(today["weights"])
    for head, weight in today["weights"].items():
        if head != HEAD_WDL:
            assert torch.equal(arm["weights"][head], weight), head


def test_missing_column_beta_only_refused() -> None:
    step = TrainStep(
        _tiny_net(),
        LossAssembler(P0A_RECIPE),
        StepConfig(batch_size=4, lr=5e-3, draft_bootstrap_beta=0.8),
    )
    with pytest.raises(KeyError, match="draft_outcome"):
        step.run(_nondefault_batch(with_column=False))
