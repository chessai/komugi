"""KOM-1418 (KOM-1410 S, design revision 4, sections 2 and 4): the draft net served beside the main one.

On rows whose observation has plane 112 or 113 set (either side drafting) the served WDL is the draft net's, shifted by the seam in
Black's frame (plane 114), clipped, draw mass kept -- KOM-1402 gate B1's correction. Policy and moves-left stay the main net's on every
row; a row with both planes clear is the main net's reply exactly. Without a draft route nothing changes.
"""

from __future__ import annotations

import copy
from contextlib import nullcontext
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch
from torch import nn

from komugi.campaign import game_stats
from komugi.net import HeadsConfig, KomugiNet, NetConfig, NetOutput, TrunkConfig
from komugi.selfplay import inference
from komugi.selfplay.inference import (
    DRAFT_PLANE_BLACK,
    DRAFT_PLANE_WHITE,
    SIDE_TO_MOVE_PLANE,
    AsyncEvaluator,
    DraftRoute,
    InferenceConfig,
    InProcessEvaluator,
    route_draft_wdl,
)
from komugi.selfplay.worker import _DRAFT_PLANE_BLACK, _DRAFT_PLANE_WHITE

IN_PLANES = 128
NUM_ACTIONS = 81
BOARD = 9
SEAM = 0.19287
_LITERAL_DN_PROBS: tuple[tuple[float, float, float], ...] = ((0.5, 0.2, 0.3), (0.5, 0.2, 0.3), (0.9, 0.05, 0.05), (0.9, 0.05, 0.05))
"""Draft-net probabilities for the four literal rows: White to move, Black to move, White to move, Black to move."""
_LITERAL_ROUTED: tuple[tuple[float, float, float], ...] = (
    (0.403565, 0.2, 0.396435),
    (0.596435, 0.2, 0.203565),
    (0.803565, 0.05, 0.146435),
    (0.95, 0.05, 0.0),
)
"""Hand-computed: w - l = 0.2 -> White 0.2 - c = 0.00713, Black 0.2 + c = 0.39287 (rest 0.8); w - l = 0.85 -> White 0.85 - c = 0.65713 (rest 0.95),
Black 1.04287 clipped to rest 0.95."""


def _net(seed: int) -> KomugiNet:
    trunk = TrunkConfig(in_planes=IN_PLANES, channels=8, blocks=1, gpool_every=3, seed=seed)
    heads = HeadsConfig(channels=8, num_actions=NUM_ACTIONS, policy_planes=1, seed=seed)
    return KomugiNet(NetConfig(trunk=trunk, heads=heads))


def _config(forward_graph: str = "off", in_planes: int = IN_PLANES) -> InferenceConfig:
    return InferenceConfig(in_planes=in_planes, num_actions=NUM_ACTIONS, max_batch=8, forward_graph=forward_graph)


def _obs(rows: list[tuple[bool, bool, bool]], seed: int = 3) -> npt.NDArray[np.float32]:
    """One observation per (white drafting, black drafting, black to move), other planes random."""
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((len(rows), IN_PLANES, BOARD, BOARD)).astype(np.float32)
    for i, (white, black, black_to_move) in enumerate(rows):
        obs[i, DRAFT_PLANE_WHITE] = 1.0 if white else 0.0
        obs[i, DRAFT_PLANE_BLACK] = 1.0 if black else 0.0
        obs[i, SIDE_TO_MOVE_PLANE] = 1.0 if black_to_move else 0.0
    return obs


_MIXED: list[tuple[bool, bool, bool]] = [
    (True, True, False), (True, True, True), (True, False, False), (False, True, True),
    (False, False, False), (False, False, True),
]
"""Both drafting x2 colours, only White drafting, only Black drafting, then two post-draft rows."""


def _b1_reference(probs: npt.NDArray[np.float64], black_to_move: npt.NDArray[np.bool_], corr: float) -> npt.NDArray[np.float64]:
    """An independent transcription of KOM-1402 gate B1's correction (corr in Black's frame)."""
    out = np.empty_like(probs)
    for i, v in enumerate(probs):
        rest = 1.0 - v[1]
        x = float(np.clip(v[0] - v[2] + (corr if black_to_move[i] else -corr), -rest, rest))
        out[i] = [(rest + x) / 2, v[1], (rest - x) / 2]
    return out


def _main_out(rows: int) -> NetOutput:
    out: NetOutput = _net(7)(torch.zeros(rows, IN_PLANES, BOARD, BOARD))
    return out


def test_the_planes_are_the_workers() -> None:
    """The server's draft predicate reads the same planes as PendingRow.in_draft."""
    assert (DRAFT_PLANE_WHITE, DRAFT_PLANE_BLACK, SIDE_TO_MOVE_PLANE) == (112, 113, 114)
    assert (_DRAFT_PLANE_WHITE, _DRAFT_PLANE_BLACK) == (DRAFT_PLANE_WHITE, DRAFT_PLANE_BLACK)
    assert (game_stats.DRAFT_PLANE_WHITE, game_stats.DRAFT_PLANE_BLACK) == (DRAFT_PLANE_WHITE, DRAFT_PLANE_BLACK)


def test_route_literal() -> None:
    """Four draft rows, hand-computed, including a clipped Black row."""
    obs = torch.from_numpy(_obs([(True, True, False), (True, True, True), (True, False, False), (False, True, True)]))
    logits = torch.log(torch.tensor(_LITERAL_DN_PROBS, dtype=torch.float32))
    with torch.no_grad():
        out = route_draft_wdl(_main_out(4), logits, obs, SEAM)
    got = torch.softmax(out.wdl_logits, dim=-1).double().numpy()
    assert np.abs(got - np.array(_LITERAL_ROUTED)).max() < 1e-6


def test_route_matches_b1_on_random_rows() -> None:
    """64 random draft-net rows at each colour equal B1's transcribed correction."""
    rng = np.random.default_rng(11)
    probs = rng.dirichlet((1.0, 1.0, 1.0), size=128)
    black = np.array([i % 2 == 1 for i in range(128)])
    obs = torch.from_numpy(_obs([(True, i % 3 != 0, bool(black[i])) for i in range(128)]))
    with torch.no_grad():
        out = route_draft_wdl(_main_out(128), torch.log(torch.from_numpy(probs).float()), obs, SEAM)
    got = torch.softmax(out.wdl_logits, dim=-1).double().numpy()
    assert np.abs(got - _b1_reference(probs, black, SEAM)).max() < 2e-6


def test_non_draft_rows_and_other_heads_are_the_main_nets_exactly() -> None:
    """Rows with planes 112 and 113 clear keep the main net's WDL logits; policy and moves-left are untouched everywhere."""
    obs = torch.from_numpy(_obs(_MIXED))
    main = _main_out(len(_MIXED))
    with torch.no_grad():
        out = route_draft_wdl(main, torch.zeros(len(_MIXED), 3), obs, SEAM)
    assert torch.equal(out.wdl_logits[4:], main.wdl_logits[4:].float())
    assert not torch.equal(out.wdl_logits[:4], main.wdl_logits[:4].float())
    assert out.policy_logits is main.policy_logits
    assert out.moves_left is main.moves_left


@pytest.mark.parametrize("white,black", [(True, False), (False, True), (True, True)])
def test_either_side_drafting_routes(white: bool, black: bool) -> None:
    """One plane is enough: the predicate is "either side", not "the mover"."""
    obs = torch.from_numpy(_obs([(white, black, False)]))
    probs = torch.tensor([[0.6, 0.1, 0.3]])
    with torch.no_grad():
        out = route_draft_wdl(_main_out(1), torch.log(probs), obs, 0.0)
    assert torch.softmax(out.wdl_logits, dim=-1)[0].tolist() == pytest.approx([0.6, 0.1, 0.3], abs=1e-6)


def test_the_seam_sign_follows_plane_114() -> None:
    """Black to move adds the seam to w - l, White to move subtracts it."""
    obs = torch.from_numpy(_obs([(True, True, False), (True, True, True)]))
    probs = torch.tensor([[0.4, 0.2, 0.4], [0.4, 0.2, 0.4]])
    with torch.no_grad():
        out = route_draft_wdl(_main_out(2), torch.log(probs), obs, 0.1)
    wdl = torch.softmax(out.wdl_logits, dim=-1)
    assert float(wdl[0, 0] - wdl[0, 2]) == pytest.approx(-0.1, abs=1e-6)
    assert float(wdl[1, 0] - wdl[1, 2]) == pytest.approx(0.1, abs=1e-6)


def test_the_in_process_evaluator_serves_the_route() -> None:
    """Draft rows carry the routed draft-net WDL; every other value equals the main-only evaluator's exactly."""
    main, dn = _net(7), _net(11)
    obs = _obs(_MIXED)
    legal = np.ones((len(_MIXED), NUM_ACTIONS), dtype=np.bool_)
    plain = InProcessEvaluator(_net(7), _config()).evaluate(obs, legal)
    routed = InProcessEvaluator(main, _config(), DraftRoute(dn, SEAM)).evaluate(obs, legal)
    with torch.no_grad():
        dn_probs = torch.softmax(_net(11).eval()(torch.from_numpy(obs)).wdl_logits, dim=-1).double().numpy()
    black = np.array([b for _, _, b in _MIXED])
    assert np.abs(routed.wdl[:4] - _b1_reference(dn_probs[:4], black[:4], SEAM)).max() < 2e-6
    assert np.array_equal(routed.wdl[4:], plain.wdl[4:])
    assert np.array_equal(routed.policy_logits, plain.policy_logits)
    assert np.array_equal(routed.moves_left, plain.moves_left)


def test_no_draft_route_is_todays_evaluator() -> None:
    """Review finding 3: with no route, draft rows included, the served WDL is the main net's own softmax, bit for bit."""
    obs = _obs(_MIXED)
    legal = np.ones((len(_MIXED), NUM_ACTIONS), dtype=np.bool_)
    a = InProcessEvaluator(_net(7), _config()).evaluate(obs, legal)
    b = InProcessEvaluator(_net(7), _config(), None).evaluate(obs, legal)
    assert np.array_equal(a.wdl, b.wdl) and np.array_equal(a.policy_logits, b.policy_logits) and np.array_equal(a.moves_left, b.moves_left)
    with torch.no_grad():
        own = torch.softmax(_net(7).eval()(torch.from_numpy(obs)).wdl_logits.float(), dim=-1).numpy()
    assert np.array_equal(a.wdl, own)


def test_serve_forward_without_a_route_is_the_models_own_output() -> None:
    """Review finding 3: _serve_forward(model, None, x) returns the model's output object itself."""
    sentinel = object()

    class _Stub(nn.Module):
        def forward(self, x: torch.Tensor) -> Any:
            return sentinel

    assert inference._serve_forward(_Stub(), None, torch.zeros(1, IN_PLANES, BOARD, BOARD)) is sentinel


def _poisoned() -> KomugiNet:
    net = _net(7)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.fill_(float("nan"))
    return net


def test_a_nonfinite_main_net_is_refused_on_an_all_draft_batch() -> None:
    """Review finding 1: a NaN main net is refused on a batch of draft rows only, as it is without a route."""
    obs = _obs([(True, True, False), (True, False, True)])
    legal = np.ones((2, NUM_ACTIONS), dtype=np.bool_)
    with pytest.raises(RuntimeError, match="non-finite wdl"):
        InProcessEvaluator(_poisoned(), _config()).evaluate(obs, legal)
    with pytest.raises(RuntimeError, match="non-finite wdl"):
        InProcessEvaluator(_poisoned(), _config(), DraftRoute(_net(11), SEAM)).evaluate(obs, legal)


def test_draft_rows_do_not_depend_on_the_main_nets_finite_wdl() -> None:
    """The finiteness fold adds exactly zero: draft-row logits are identical under two different finite main WDLs, and a -inf
    main logit (a finite softmax, accepted without a route) leaves them finite and unchanged."""
    obs = torch.from_numpy(_obs(_MIXED))
    dn = torch.randn(len(_MIXED), 3, generator=torch.Generator().manual_seed(5))
    a, b = _main_out(len(_MIXED)), _main_out(len(_MIXED))
    b = b._replace(wdl_logits=b.wdl_logits + 3.0)
    c = a._replace(wdl_logits=torch.tensor([[float("-inf"), 0.0, 0.0]] * len(_MIXED)))
    with torch.no_grad():
        ra, rb, rc = (route_draft_wdl(m, dn, obs, SEAM).wdl_logits for m in (a, b, c))
    assert torch.equal(ra[:4], rb[:4]) and torch.equal(ra[:4], rc[:4])
    assert bool(torch.isfinite(ra[:4]).all())


_SHARING = "shares storage|is the main net itself"


def _sharing_one_buffer(main: KomugiNet) -> KomugiNet:
    """A separate draft net whose first BatchNorm running_mean IS the main net's (KOM-1425: buffers are checked too)."""
    dn = _net(11)
    name = next(n for n, m in main.named_modules() if isinstance(m, nn.BatchNorm2d))
    dn.get_submodule(name).running_mean = main.get_submodule(name).running_mean
    shared = {t.untyped_storage().data_ptr() for t in main.buffers()} & {t.untyped_storage().data_ptr() for t in dn.buffers()}
    assert len(shared) == 1
    assert not {t.untyped_storage().data_ptr() for t in main.parameters()} & {t.untyped_storage().data_ptr() for t in dn.parameters()}
    return dn


@pytest.mark.parametrize("share", ["same_object", "shallow_copy", "one_buffer"])
def test_a_draft_net_sharing_the_main_nets_storage_is_refused(share: str) -> None:
    """Review finding 2 (and KOM-1425): apply_state would rewrite a draft net that is, or shares any parameter or buffer storage
    with, the main net."""
    main = _net(7)
    dn = {"same_object": lambda: main, "shallow_copy": lambda: copy.copy(main), "one_buffer": lambda: _sharing_one_buffer(main)}[share]()
    with pytest.raises(ValueError, match=_SHARING):
        InProcessEvaluator(main, _config(), DraftRoute(dn, SEAM))
    with pytest.raises(ValueError, match=_SHARING):
        AsyncEvaluator(main, _config(), DraftRoute(dn, SEAM))


def test_two_meta_nets_are_not_refused_for_sharing() -> None:
    """KOM-1425: meta tensors report data_ptr() 0 with non-zero nbytes(); two separate meta nets share no memory."""
    main, dn = _net(7).to("meta"), _net(11).to("meta")
    assert all(t.untyped_storage().data_ptr() == 0 and t.untyped_storage().nbytes() > 0 for t in main.parameters())
    inference._check_draft_route(DraftRoute(dn, SEAM), main, _config())


def test_the_async_evaluator_routes_on_its_cpu_path() -> None:
    """AsyncEvaluator hands the route to its serial evaluator."""
    obs = _obs(_MIXED)
    legal = np.ones((len(_MIXED), NUM_ACTIONS), dtype=np.bool_)
    expected = InProcessEvaluator(_net(7), _config(), DraftRoute(_net(11), SEAM)).evaluate(obs, legal)
    got = AsyncEvaluator(_net(7), _config(), DraftRoute(_net(11), SEAM)).evaluate(obs, legal)
    assert np.array_equal(got.wdl, expected.wdl)
    assert np.array_equal(got.policy_logits, expected.policy_logits)


class _CountingNet(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self.inner = _net(seed)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> NetOutput:
        self.calls += 1
        result: NetOutput = self.inner(x)
        return result


class _FakeStream:
    def wait_stream(self, other: Any) -> None:
        return None


class _FakeGraph:
    def replay(self) -> None:
        return None


def _fake_graph_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference, "_new_cuda_stream", lambda: _FakeStream())
    monkeypatch.setattr(inference, "_current_cuda_stream", lambda: _FakeStream())
    monkeypatch.setattr(inference, "_cuda_stream_scope", lambda stream: nullcontext())
    monkeypatch.setattr(inference, "_new_cuda_graph", lambda: _FakeGraph())
    monkeypatch.setattr(inference, "_cuda_graph_capture", lambda g: nullcontext())


def test_the_captured_forward_includes_the_draft_net(monkeypatch: pytest.MonkeyPatch) -> None:
    """The graph runner's warmup and capture run the draft net too, and capture the routed output."""
    _fake_graph_aliases(monkeypatch)
    dn = _CountingNet(11)
    dn.eval()
    main = _net(7)
    main.eval()
    real_input = inference._GraphRunner._capture_input

    def _seeded(runner: Any) -> torch.Tensor:
        """Review finding 4: capture over draft rows (0-5, Black on odd rows) and two post-draft rows, not over zeros."""
        runner._static_in[:6, DRAFT_PLANE_WHITE] = 1.0
        runner._static_in[1::2, SIDE_TO_MOVE_PLANE] = 1.0
        captured: torch.Tensor = real_input(runner)
        return captured

    monkeypatch.setattr(inference._GraphRunner, "_capture_input", _seeded)
    runner = inference._GraphRunner(main, _config("on"), torch.device("cpu"), DraftRoute(dn, SEAM))
    assert dn.calls == inference._GRAPH_WARMUP_ITERS + 1, "every warmup forward and the capture itself run the draft net"
    x = runner._static_in
    with torch.inference_mode():
        expected = route_draft_wdl(main(x), dn.inner(x).wdl_logits, x, SEAM)
    got = runner.outputs(8)
    assert torch.equal(got.wdl_logits, expected.wdl_logits), "the captured output is the routed one"
    assert torch.equal(got.policy_logits, expected.policy_logits)
    assert not torch.equal(got.wdl_logits[:6], main(x).wdl_logits[:6].float()), "draft rows were routed"


def test_a_draft_net_moved_after_capture_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review finding 6: the draft net is pinned like the main net."""
    _fake_graph_aliases(monkeypatch)
    dn = _net(11).eval()
    runner = inference._GraphRunner(_net(7).eval(), _config("on"), torch.device("cpu"), DraftRoute(dn, SEAM))
    runner.require_device(torch.device("cpu"))
    dn.to("meta")
    with pytest.raises(RuntimeError, match="draft net moved"):
        runner.require_device(torch.device("cpu"))


def test_the_runner_refuses_a_draft_net_in_train_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """A draft net left in train mode would capture BatchNorm's batch statistics: refused like the main net."""
    _fake_graph_aliases(monkeypatch)
    dn = _net(11)
    dn.train()
    with pytest.raises(RuntimeError, match="train mode"):
        inference._GraphRunner(_net(7).eval(), _config("on"), torch.device("cpu"), DraftRoute(dn, SEAM))


@pytest.mark.parametrize("planes", [4, 114])
def test_a_route_without_the_draft_planes_is_refused(planes: int) -> None:
    """An evaluator with fewer than 115 planes cannot read the predicate (114 is the boundary: plane 114 is the 115th)."""
    with pytest.raises(ValueError, match=f"in_planes is {planes}"):
        InProcessEvaluator(_net(7), _config(in_planes=planes), DraftRoute(_net(11), SEAM))


@pytest.mark.parametrize("seam", [float("nan"), float("inf"), 1.0, -1.5])
def test_a_bad_seam_is_refused(seam: float) -> None:
    with pytest.raises(ValueError, match="draft seam"):
        AsyncEvaluator(_net(7), _config(), DraftRoute(_net(11), seam))


def test_a_draft_net_on_another_device_is_refused() -> None:
    """Both nets serve from one device."""
    dn = _net(11).to("meta")
    with pytest.raises(ValueError, match="both must serve from one device"):
        InProcessEvaluator(_net(7), _config(), DraftRoute(dn, SEAM))


def test_serve_shard_forwards_the_draft_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The spawned entry point hands draft_factory to ShardServer.serve."""
    seen: dict[str, Any] = {}

    def fake_serve(self: Any, stop_event: Any, *, swap: Any = None, draft_factory: Any = None) -> None:
        seen["swap"], seen["draft_factory"] = swap, draft_factory

    monkeypatch.setattr(inference.ShardServer, "serve", fake_serve)

    def factory() -> DraftRoute:
        return DraftRoute(_net(11), SEAM)

    inference.serve_shard(lambda: _net(7), _config(), [], None, draft_factory=factory)  # type: ignore[arg-type]
    assert seen == {"swap": None, "draft_factory": factory}


def test_the_shard_server_builds_its_evaluator_with_the_draft_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """ShardServer.serve calls the draft factory and hands its route to the evaluator; without one, no route."""
    built: list[Any] = []

    class _Recording(AsyncEvaluator):
        def __init__(self, model: nn.Module, config: InferenceConfig, draft: DraftRoute | None = None) -> None:
            built.append(draft)
            super().__init__(model, config, draft)

    monkeypatch.setattr(inference, "AsyncEvaluator", _Recording)
    monkeypatch.setattr(inference, "serve_pipelined", lambda *args, **kwargs: None)
    route = DraftRoute(_net(11), SEAM)
    import threading

    stop = threading.Event()
    stop.set()
    inference.ShardServer(lambda: _net(7), _config(), []).serve(stop, draft_factory=lambda: route)  # type: ignore[arg-type]
    inference.ShardServer(lambda: _net(7), _config(), []).serve(stop)  # type: ignore[arg-type]
    assert built == [route, None]
