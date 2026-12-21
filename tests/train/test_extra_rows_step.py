"""KOM-1412 (KOM-1410 design section 5, unit 1): extra WDL rows in the train step.

``_tiny_net``/``_sample``/``_batch`` follow ``tests/train/test_draft_value_weight.py``
(itself the ``tests/train/test_step_unit.py`` pattern), reimplemented here so this
file stands on its own.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from komugi.modes import MODE_FULL
from komugi.net import HeadsConfig, KomugiNet, NetConfig, TrunkConfig
from komugi.telemetry.journal import read_records
from komugi.telemetry.records import IterationMetrics
from komugi.terminations import TERMINATION_DECISIVE
from komugi.train.losses import LossAssembler
from komugi.train.shards import stack_samples
from komugi.train.step import (
    EXTRA_ROWS_KEY,
    EXTRA_WDL_KEY,
    TOTAL_KEY,
    ExtraRows,
    StepConfig,
    TrainStep,
    extra_wdl_loss,
    training_iteration,
)
from komugi.train.wiring import P0A_RECIPE

_PLANES = 4
_ACTIONS = 81

_EXTRA_TARGET = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.25, 0.25]], dtype=torch.float32)
"""Two extra rows' WDL targets: a sure win, and a half win."""


def _tiny_net(seed: int = 7) -> KomugiNet:
    """A one-block, 81-action net: big enough to wire, small enough to run."""
    trunk = TrunkConfig(in_planes=_PLANES, channels=8, blocks=1, gpool_every=3, seed=seed)
    heads = HeadsConfig(channels=8, num_actions=_ACTIONS, policy_planes=1, seed=seed)
    return KomugiNet(NetConfig(trunk=trunk, heads=heads))


def _sample(row: int) -> dict[str, torch.Tensor]:
    """One :data:`komugi.selfplay.records.SCHEMA`-shaped row, hand-built."""
    generator = torch.Generator().manual_seed(1000 + row)
    policy = torch.rand(_ACTIONS, generator=generator) + 0.05
    wdl = torch.zeros(3)
    wdl[row % 3] = 1.0
    return {
        "observation": torch.rand((_PLANES, 9, 9), generator=generator, dtype=torch.float32),
        "policy_target": policy / policy.sum(),
        "wdl_target": wdl,
        "mlh_target": torch.tensor(0.25 * (row + 1), dtype=torch.float32),
        "policy_kl": torch.tensor(0.5 * row, dtype=torch.float32),
        "ply": torch.tensor(row, dtype=torch.int64),
        "search_mode": torch.tensor(MODE_FULL, dtype=torch.int64),
        "termination": torch.tensor(TERMINATION_DECISIVE, dtype=torch.int64),
    }


def _batch(rows: int = 4) -> dict[str, torch.Tensor]:
    """Stack `rows` hand-built samples into a batch."""
    return stack_samples([_sample(row) for row in range(rows)])


def _extra(rows: int = 2, seed: int = 5) -> ExtraRows:
    """`rows` extra observations (seeded) with the first `rows` of `_EXTRA_TARGET`."""
    generator = torch.Generator().manual_seed(seed)
    observation = torch.rand((rows, _PLANES, 9, 9), generator=generator, dtype=torch.float32)
    return ExtraRows(observation=observation, wdl_target=_EXTRA_TARGET[:rows].clone())


def _step(net: KomugiNet, assembler: Any = None) -> TrainStep:
    """A P0A step at batch size 4."""
    return TrainStep(
        net,
        cast(LossAssembler, assembler) if assembler is not None else LossAssembler(P0A_RECIPE),
        StepConfig(batch_size=4, lr=5e-3),
    )


class _HookedExtra:
    """KOM-1405's replay mechanism, copied from the replay script: forward
    hooks append the extra rows to the net's input, cut every output back to the
    batch, and the wrapped assembler adds ``(k / B) x`` their WDL cross-entropy
    to the total."""

    def __init__(self, net: KomugiNet, extra: ExtraRows, batch_rows: int) -> None:
        self.extra, self.batch_rows = extra, batch_rows
        self.logits: torch.Tensor | None = None
        self.seen: list[float] = []
        net.register_forward_pre_hook(self.before)
        net.register_forward_hook(self.after)

    def before(self, net: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        (x,) = args
        return (torch.cat([x, self.extra.observation.to(x.dtype)]),)

    def after(self, net: torch.nn.Module, args: Any, out: Any) -> Any:
        self.logits = out.wdl_logits[self.batch_rows :]
        return type(out)(**{k: getattr(out, k)[: self.batch_rows] for k in out._fields})


class _WithExtra:
    """The assembler wrapper of KOM-1405's replay."""

    def __init__(self, base: LossAssembler, hooked: _HookedExtra) -> None:
        self.base, self.hooked = base, hooked

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def __call__(self, *args: Any, **kw: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        total, per_head = self.base(*args, **kw)
        h = self.hooked
        assert h.logits is not None
        y = h.extra.wdl_target
        loss = -(y * torch.log_softmax(h.logits.float(), -1)).sum(-1).mean()
        h.logits = None
        h.seen.append(float(loss.detach()))
        rows = int(h.extra.observation.shape[0])
        return total + loss * (rows / h.batch_rows), per_head


class _RecordingSource:
    """A list source that records every index drawn from it."""

    def __init__(self, rows: int) -> None:
        self.samples = [_sample(row) for row in range(rows)]
        self.drawn: list[int] = []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self.drawn.append(index)
        return self.samples[index]


def _params(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in net.state_dict().items()}


def test_extra_wdl_loss_literal() -> None:
    logits = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, -2.0]], dtype=torch.float32)
    # row 0: log 3 = 1.0986123; row 1: logsumexp(2, 0, -2) = 2.1429316, so
    # 0.5 x 0.1429316 + 0.25 x 2.1429316 + 0.25 x 4.1429316 = 1.6429316; mean 1.3707719
    assert float(extra_wdl_loss(logits, _EXTRA_TARGET)) == pytest.approx(1.3707719, abs=1e-6)


def test_extra_wdl_loss_is_float32_for_half_logits() -> None:
    logits = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, -2.0]], dtype=torch.float16)
    loss = extra_wdl_loss(logits, _EXTRA_TARGET)
    assert loss.dtype == torch.float32
    # These float16 values are exact in float32, so the float32 path gives this
    # value bit for bit; a half-precision log_softmax lands about 1e-4 away
    # (KOM-1412 review finding 1: the old 1e-3 tolerance could not fail).
    assert torch.equal(loss, extra_wdl_loss(logits.float(), _EXTRA_TARGET))


def test_extra_wdl_loss_is_float32_for_a_float64_target() -> None:
    logits = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, -2.0]], dtype=torch.float32)
    loss = extra_wdl_loss(logits, _EXTRA_TARGET.double())
    assert loss.dtype == torch.float32
    assert torch.equal(loss, extra_wdl_loss(logits, _EXTRA_TARGET))


def test_extra_rows_compare_by_identity() -> None:
    first, second = _extra(), _extra()
    assert (first == second) is False
    assert (first == first) is True


def test_the_step_equals_kom1405s_hooked_replay() -> None:
    net = _tiny_net()
    reference = copy.deepcopy(net)
    extra = _extra()
    metrics = _step(net).run(_batch(), extra)

    hooked = _HookedExtra(reference, extra, batch_rows=4)
    expected = _step(reference, _WithExtra(LossAssembler(P0A_RECIPE), hooked)).run(_batch())

    assert set(metrics) == set(expected) | {EXTRA_WDL_KEY}
    assert metrics[TOTAL_KEY] == expected[TOTAL_KEY]
    assert metrics[EXTRA_WDL_KEY] == hooked.seen[0]
    for name, value in _params(net).items():
        assert torch.equal(value, _params(reference)[name]), f"{name} differs from the hooked replay"


def test_the_extra_rows_change_the_update() -> None:
    plain, with_extra = _tiny_net(), _tiny_net()
    _step(plain).run(_batch())
    _step(with_extra).run(_batch(), _extra())
    after_plain, after_extra = _params(plain), _params(with_extra)
    assert any(not torch.equal(after_plain[k], after_extra[k]) for k in after_plain)


def test_without_extra_rows_nothing_changes(tmp_path: Path) -> None:
    net_a, net_b = _tiny_net(), _tiny_net()
    first = _step(net_a).run(_batch())
    second = _step(net_b).run(_batch(), None)
    assert first == second
    assert EXTRA_WDL_KEY not in first
    for name, value in _params(net_a).items():
        assert torch.equal(value, _params(net_b)[name])

    net = _tiny_net()
    journal = tmp_path / "journal.jsonl"
    training_iteration(net, _RecordingSource(6), _step(net), steps=2, rng_seed=3, journal_path=journal)
    extras = read_records(journal, IterationMetrics).records[0].extras
    assert EXTRA_ROWS_KEY not in extras
    assert not any("extra" in key for key in extras)


def test_the_iteration_keys_rows_by_global_step_and_leaves_the_batches_alone(tmp_path: Path) -> None:
    asked: list[int] = []

    def rows_for(index: int) -> ExtraRows:
        asked.append(index)
        return _extra(seed=index)

    plain_source, extra_source = _RecordingSource(6), _RecordingSource(6)
    net_a, net_b = _tiny_net(), _tiny_net()
    training_iteration(net_a, plain_source, _step(net_a), steps=3, rng_seed=9, global_step_base=10)
    journal = tmp_path / "journal.jsonl"
    history = training_iteration(
        net_b, extra_source, _step(net_b), steps=3, rng_seed=9, global_step_base=10,
        journal_path=journal, extra_rows=rows_for,
    )
    assert asked == [10, 11, 12]
    assert extra_source.drawn == plain_source.drawn
    assert all(EXTRA_WDL_KEY in entry for entry in history)
    extras = read_records(journal, IterationMetrics).records[0].extras
    assert extras[EXTRA_ROWS_KEY] == 6.0
    assert extras["loss_extra_wdl"] == history[-1][EXTRA_WDL_KEY]
    for suffix in ("_first_decile", "_last_decile", "_step_std"):
        assert f"loss_extra_wdl{suffix}" in extras


def test_the_iteration_refuses_a_malformed_row_set_with_the_named_valueerror() -> None:
    net = _tiny_net()
    bad = ExtraRows(observation=torch.tensor(1.0), wdl_target=torch.tensor([[1.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="at least one row"):
        training_iteration(
            net, _RecordingSource(6), _step(net), steps=1, rng_seed=1, extra_rows=lambda index: bad
        )


def test_a_single_target_row_for_two_observations_is_refused() -> None:
    net = _tiny_net()
    before = _params(net)
    bad = ExtraRows(
        observation=torch.zeros((2, _PLANES, 9, 9)), wdl_target=torch.tensor([[1.0, 0.0, 0.0]])
    )
    with pytest.raises(ValueError, match=r"must have shape \(2, 3\)"):
        _step(net).run(_batch(), bad)
    for name, value in _params(net).items():
        assert torch.equal(value, before[name])


def test_a_repeated_iteration_trains_the_same() -> None:
    def rows_for(index: int) -> ExtraRows:
        return _extra(seed=index)

    nets = [_tiny_net(), _tiny_net()]
    runs = [
        training_iteration(net, _RecordingSource(6), _step(net), steps=2, rng_seed=4, extra_rows=rows_for)
        for net in nets
    ]
    assert runs[0] == runs[1]
    for name, value in _params(nets[0]).items():
        assert torch.equal(value, _params(nets[1])[name])


@pytest.mark.parametrize(
    ("observation", "target", "match"),
    [
        (torch.zeros((0, _PLANES, 9, 9)), torch.zeros((0, 3)), "at least one row"),
        (torch.zeros((2, _PLANES, 9, 8)), _EXTRA_TARGET, "does not match"),
        (torch.zeros((2, _PLANES, 9, 9)), torch.tensor([[1.0, 0.0], [0.0, 1.0]]), "shape"),
        (torch.zeros((2, _PLANES, 9, 9)), torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.25, 0.0]]), "sum to 1"),
        (torch.zeros((2, _PLANES, 9, 9)), torch.tensor([[1.5, -0.5, 0.0], [1.0, 0.0, 0.0]]), "non-negative"),
        (torch.zeros((2, _PLANES, 9, 9)), torch.tensor([[float("nan"), 0.0, 1.0], [1.0, 0.0, 0.0]]), "finite"),
        (torch.full((2, _PLANES, 9, 9), float("nan")), _EXTRA_TARGET, "observation must be finite"),
    ],
)
def test_malformed_extra_rows_are_refused_before_the_step(
    observation: torch.Tensor, target: torch.Tensor, match: str
) -> None:
    net = _tiny_net()
    before = _params(net)
    with pytest.raises(ValueError, match=match):
        _step(net).run(_batch(), ExtraRows(observation=observation, wdl_target=target))
    for name, value in _params(net).items():
        assert torch.equal(value, before[name])
