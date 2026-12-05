"""Unit tests for the KOM-1233 U1 per-batch CPU trims.

Three independent seams, each pinned against a *frozen copy* of the code it
replaces rather than against a hand-picked example, so a byte-level
regression in any of them fails loudly instead of merely looking plausible:

* :func:`~komugi.selfplay.inference._sparse_indices`'s one-pass rewrite
  (design review M2, §4.5) against the row loop it replaces;
* :func:`~komugi.selfplay.inference._gather`'s single-write rewrite (§4.3,
  m6) against the per-row ``np.stack`` it replaces;
* :class:`~komugi.selfplay.inference._GraphRunner`'s ``claim``/``replay``
  split (§4.2, B1) against the refusal order and messages ``run`` used to
  produce, through the same CPU-driven ``_GraphRunner`` fixture
  ``test_forward_graph_unit.py`` uses (the five ``_new_cuda_*``/``_cuda_*``
  alias seams make the capture recipe drivable without a GPU).

What runs only on a non-ROCm CUDA pod -- the pinned staging pair actually
holding memory, the token composing with it -- is marked
:data:`_SKIP_NO_GPU` and skips cleanly in this sandbox (design §8.2's gate has
no CUDA); the gate's only allowed skip is the ROCm-only one, not this file's.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Iterator

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.net import HeadsConfig, KomugiNet, NetConfig, TrunkConfig
from komugi.selfplay import inference
from komugi.selfplay.inference import (
    AsyncEvaluator,
    InferenceConfig,
    InProcessEvaluator,
    Slots,
    _Admission,
    _gather,
    _gather_for,
    _sparse_indices,
)

IN_PLANES = 4
NUM_ACTIONS = 81
BOARD = 9
MAX_BATCH = 12

_GRAPH_GPU = torch.cuda.is_available() and torch.version.hip is None
_SKIP_NO_GPU = pytest.mark.skipif(
    not _GRAPH_GPU, reason="needs a non-ROCm CUDA device (KOM-048 finding D1)"
)


def _tiny_net() -> KomugiNet:
    trunk = TrunkConfig(in_planes=IN_PLANES, channels=8, blocks=1, gpool_every=3, seed=7)
    heads = HeadsConfig(channels=8, num_actions=NUM_ACTIONS, policy_planes=1, seed=7)
    net = KomugiNet(NetConfig(trunk=trunk, heads=heads))
    net.eval()
    return net


def _config(forward_graph: str = "off", sparse_policy: bool = False) -> InferenceConfig:
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=MAX_BATCH,
        forward_graph=forward_graph,
        sparse_policy=sparse_policy,
    )


def _batch(
    rows: int, seed: int = 48
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    obs = (rng.standard_normal((rows, IN_PLANES, BOARD, BOARD)) + 4.0).astype(np.float32)
    legal = np.ones((rows, NUM_ACTIONS), dtype=np.bool_)
    return obs, legal


# --------------------------------------------------------------------------
# 4.5 -- the one-pass sparse index, against a frozen copy of the row loop
# --------------------------------------------------------------------------


def _row_loop_sparse_indices(
    legal: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Today's ``_sparse_indices``, frozen here as the reference (pre-U1)."""
    if legal.ndim != 2:
        raise ValueError(f"legal must be (N, A), got {legal.shape!r}")
    counts: npt.NDArray[np.int64] = np.count_nonzero(legal, axis=1).astype(np.int64)
    if not bool((counts > 0).all()):
        empty = [int(row) for row in np.flatnonzero(counts == 0)]
        raise ValueError(
            f"sparse policy refuses K=0: rows {empty} have no legal actions. "
            f"A position with no legal move is never evaluated -- the search "
            f"refuses it first -- so this is a caller bug, not an edge case"
        )
    width = int(counts.max())
    index = np.zeros((legal.shape[0], width), dtype=np.int64)
    for row in range(legal.shape[0]):
        ids = np.flatnonzero(legal[row])
        index[row, : ids.size] = ids
    return index, counts


def _random_legal(rng: np.random.Generator, n: int, a: int, p: float) -> npt.NDArray[np.bool_]:
    mask = rng.random((n, a)) < p
    for row in range(n):
        if not mask[row].any():
            mask[row, 0] = True
    return np.asarray(mask, dtype=np.bool_)


@pytest.mark.parametrize("a", [81, 37_341])
@pytest.mark.parametrize(
    "shape_kind", ["k1", "all_legal", "mixed", "wide_rows"]
)
def test_one_pass_sparse_indices_match_the_row_loop_reference(
    a: int, shape_kind: str
) -> None:
    """Byte-equal to the row loop on every shape this ticket's review tried.

    K=1 (the narrowest legal case), all-legal (the widest), mixed K across
    1-56 rows, and -- separately -- a batch wide enough to exercise A=37,341
    (the production action space). ``index`` and ``counts`` are compared by
    bytes, dtype and shape, both with and without a prefilled ``out=``.
    """
    rng = np.random.default_rng(hash((a, shape_kind)) % (2**32))
    if shape_kind == "k1":
        n = 20
        legal = np.zeros((n, a), dtype=np.bool_)
        legal[np.arange(n), rng.integers(0, a, size=n)] = True
    elif shape_kind == "all_legal":
        n = 5
        legal = np.ones((n, a), dtype=np.bool_)
    elif shape_kind == "mixed":
        n = 56
        legal = _random_legal(rng, n, a, p=0.01)
    else:
        n = 1
        legal = _random_legal(rng, n, a, p=0.02)

    want_index, want_counts = _row_loop_sparse_indices(legal)
    got_index, got_counts = _sparse_indices(legal)
    assert got_index.dtype == want_index.dtype
    assert got_index.shape == want_index.shape
    assert np.array_equal(got_index, want_index)
    assert got_counts.dtype == want_counts.dtype
    assert np.array_equal(got_counts, want_counts)

    # out= prefilled with garbage: the result must still match...
    width = want_index.shape[1]
    garbage = np.full((n * width + 7,), -999, dtype=np.int64)
    out_index, out_counts = _sparse_indices(legal, out=garbage)
    assert np.array_equal(out_index, want_index)
    assert np.array_equal(out_counts, want_counts)
    # ...and `out_index` must be a VIEW of `garbage`, not a fresh allocation:
    # writing through one must be visible through the other.
    out_index[0, 0] = -777
    assert garbage[0] == -777, "out= must write into the caller's own buffer"


def test_one_pass_sparse_indices_refuse_k0_with_the_same_message() -> None:
    """The one-pass form raises the row loop's exact K=0 message."""
    legal = np.ones((4, 10), dtype=np.bool_)
    legal[2] = False
    with pytest.raises(ValueError) as reference:
        _row_loop_sparse_indices(legal)
    with pytest.raises(ValueError) as got:
        _sparse_indices(legal)
    assert str(got.value) == str(reference.value)


# --------------------------------------------------------------------------
# 4.3 -- _gather writes once, against a frozen copy of the stacked gather
# --------------------------------------------------------------------------


def _old_gather(
    slots_map: dict[int, Slots], served: list[_Admission]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Today's ``_gather``, frozen here as the reference (pre-U1)."""
    obs_rows: list[npt.NDArray[np.float32]] = []
    legal_rows: list[npt.NDArray[np.bool_]] = []
    for admission in served:
        entry = slots_map[admission.worker_id]
        for row in range(admission.rows):
            obs_rows.append(np.array(entry.obs[row], dtype=np.float32))
            legal_rows.append(np.array(entry.legal[row], dtype=np.bool_))
    return np.stack(obs_rows), np.stack(legal_rows)


@pytest.fixture
def slot_map() -> Iterator[dict[int, Slots]]:
    """Two real (small, shared-memory-backed) segments, closed afterwards.

    ``create_slots`` is cheap -- a few KB per segment at this ``max_wave`` --
    and is what every other unit suite in this module uses for a real
    :class:`Slots` without spawning a worker (see ``test_pipelined_unit.py``'s
    ``_slot_map``).
    """
    config = InferenceConfig(
        in_planes=IN_PLANES, num_actions=NUM_ACTIONS, max_batch=8, max_wave=4
    )
    slots_map: dict[int, Slots] = {}
    try:
        for worker_id in (0, 1, 2):
            slots_map[worker_id] = inference.create_slots(config)
        yield slots_map
    finally:
        for entry in slots_map.values():
            entry.close()
            entry.shm.unlink()


def _fill_slot(slots: Slots, rows: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for row in range(rows):
        slots.obs[row] = rng.standard_normal((IN_PLANES, BOARD, BOARD)).astype(np.float32)
        slots.legal[row] = rng.random(NUM_ACTIONS) < 0.5


def test_gather_writes_the_bytes_the_stacked_gather_wrote(
    slot_map: dict[int, Slots],
) -> None:
    """Byte-equal to the stacked gather, with and without ``out=``.

    Three waves -- 1, 4 and 2 rows -- across three workers, so the admitted
    list covers a single-row ticket and multi-row tickets both (design review
    m6).
    """
    _fill_slot(slot_map[0], 1, seed=1)
    _fill_slot(slot_map[1], 4, seed=2)
    _fill_slot(slot_map[2], 2, seed=3)
    served = [
        _Admission(worker_id=0, ticket=1, rows=1),
        _Admission(worker_id=1, ticket=1, rows=4),
        _Admission(worker_id=2, ticket=1, rows=2),
    ]

    want_obs, want_legal = _old_gather(slot_map, served)
    got_obs, got_legal = _gather(slot_map, served)
    assert np.array_equal(got_obs, want_obs)
    assert np.array_equal(got_legal, want_legal)

    out = np.full((7, IN_PLANES, BOARD, BOARD), -123.0, dtype=np.float32)
    out_obs, out_legal = _gather(slot_map, served, out=out)
    assert out_obs is out
    assert np.array_equal(out_obs, want_obs)
    assert np.array_equal(out_legal, want_legal)


class _StagingStub:
    """A :class:`~komugi.selfplay.inference._StagesBatches` that records asks."""

    def __init__(self, buf: npt.NDArray[np.float32]) -> None:
        self._buf = buf
        self.handed_rows: int | None = None
        self.last_view: npt.NDArray[np.float32] | None = None

    def staging(self, rows: int) -> npt.NDArray[np.float32] | None:
        self.handed_rows = rows
        self.last_view = self._buf[:rows]
        return self.last_view

    def launch(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> inference.ForwardHandle:
        raise AssertionError("this stub is only ever asked to gather, never to launch")


def test_the_pipelined_loop_gathers_into_a_launcher_staging_buffer(
    slot_map: dict[int, Slots],
) -> None:
    """``serve_pipelined``'s two gather sites both go through ``_gather_for``.

    Exercised here one level below the running server: ``_gather_for`` is the
    exact function both ``serve_pipelined`` gather sites (§4.6's steady state
    and its drain) call, and the question this test answers -- does the
    object a :class:`_StagesBatches` launcher hands back reach the batch
    ``launcher.launch`` is about to receive, by identity -- is answered at
    that seam rather than by threading a real server, doorbells and all,
    through the same assertion.
    """
    _fill_slot(slot_map[0], 1, seed=10)
    _fill_slot(slot_map[1], 1, seed=11)
    served = [
        _Admission(worker_id=0, ticket=1, rows=1),
        _Admission(worker_id=1, ticket=1, rows=1),
    ]
    buf = np.zeros((4, IN_PLANES, BOARD, BOARD), dtype=np.float32)
    stub = _StagingStub(buf)

    obs, legal = _gather_for(stub, slot_map, served)

    assert stub.handed_rows == 2
    assert obs is stub.last_view, "the gathered batch must be the exact staging view"
    want_obs, _ = _old_gather(slot_map, served)
    assert np.array_equal(obs, want_obs)


def test_a_launcher_without_staging_still_allocates_fresh(
    slot_map: dict[int, Slots],
) -> None:
    """A launcher with no ``staging`` method (every stub, the eager path).

    ``_gather_for`` must not raise or require the method -- ``isinstance``
    against :class:`_StagesBatches` is ``False`` and it falls back to
    allocating, exactly as :func:`_gather` always has.
    """

    class _PlainLauncher:
        def launch(
            self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
        ) -> inference.ForwardHandle:
            raise AssertionError("not used")

    _fill_slot(slot_map[0], 1, seed=20)
    served = [_Admission(worker_id=0, ticket=1, rows=1)]
    obs, legal = _gather_for(_PlainLauncher(), slot_map, served)
    assert obs.shape == (1, IN_PLANES, BOARD, BOARD)


# --------------------------------------------------------------------------
# 4.2 -- claim/replay, and the CPU-only path's no-pin no-token guarantee
# --------------------------------------------------------------------------


class _FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name

    def wait_stream(self, other: "_FakeStream") -> None:
        return None


class _FakeGraph:
    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


def _fake_runner(monkeypatch: pytest.MonkeyPatch) -> inference._GraphRunner:
    """A :class:`_GraphRunner` on the CPU, through the module's alias seams.

    Same technique ``test_forward_graph_unit.py``'s ``_fake_runner`` uses: the
    five ``_new_cuda_*``/``_cuda_*`` aliases exist exactly so the capture
    recipe (and, here, ``claim``/``replay``) is drivable without a GPU.
    """
    graph = _FakeGraph()
    monkeypatch.setattr(inference, "_new_cuda_stream", lambda: _FakeStream("side"))
    monkeypatch.setattr(inference, "_current_cuda_stream", lambda: _FakeStream("current"))
    monkeypatch.setattr(inference, "_cuda_stream_scope", lambda stream: nullcontext())
    monkeypatch.setattr(inference, "_new_cuda_graph", lambda: graph)
    monkeypatch.setattr(inference, "_cuda_graph_capture", lambda g: nullcontext())
    return inference._GraphRunner(_tiny_net(), _config(forward_graph="on"), torch.device("cpu"))


def test_claim_refuses_a_too_wide_batch_before_marking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``claim`` raises the same width message ``run`` always has, unmarked.

    The companion of ``test_the_runner_refuses_a_batch_wider_than_the_capture``
    in ``test_forward_graph_unit.py``, aimed at ``claim`` directly rather than
    at ``run`` (which now just calls it): the width check, and the fact that
    a refused claim never marks the token, both have to survive the split.
    """
    runner = _fake_runner(monkeypatch)
    with pytest.raises(ValueError, match="captured at a fixed shape"):
        runner.claim(MAX_BATCH + 1)
    assert not runner.token.outstanding, "a refused claim must not mark the token"


def test_claim_refuses_an_unread_replay_with_the_token_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``claim`` twice without a read raises exactly what a bare double ``mark()`` does.

    String-equal, not just "a RuntimeError naming KOM-048": ``claim`` must not
    wrap or reword the handshake's own message (design review, §4.2's table).
    """
    runner = _fake_runner(monkeypatch)
    runner.claim(2)
    with pytest.raises(RuntimeError) as from_claim:
        runner.claim(2)

    token = inference._ReplayToken()
    token.mark()
    with pytest.raises(RuntimeError) as bare:
        token.mark()

    assert str(from_claim.value) == str(bare.value)
    assert "KOM-048" in str(from_claim.value)


def test_a_cpu_evaluator_never_pins_and_never_holds_a_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CPU-only path: no pinning, no token, a plain ``_ReadyHandle``.

    This sandbox has no CUDA, so this is also what every ``AsyncEvaluator``
    constructed in it actually exercises: ``pin_memory`` is patched to raise,
    so any call to it -- staging allocation included -- fails the test loudly
    rather than merely going unexercised. ``staging()`` must answer ``None``,
    three sequential ``launch().result()`` calls must succeed, and two
    launches may be left unread at once (no token to refuse the second one),
    all producing the same bytes :class:`InProcessEvaluator` would.
    """

    def _raise(self: torch.Tensor) -> torch.Tensor:
        raise AssertionError("pin_memory() must never be called on the CPU path")

    monkeypatch.setattr(torch.Tensor, "pin_memory", _raise)

    config = _config(forward_graph="off")
    evaluator = AsyncEvaluator(_tiny_net(), config)
    obs, legal = _batch(3)

    assert evaluator.staging(3) is None

    for _ in range(3):
        got = evaluator.launch(obs, legal).result()
        want = InProcessEvaluator(_tiny_net(), config).evaluate(obs, legal)
        for field in ("policy_logits", "wdl", "moves_left"):
            assert np.array_equal(getattr(got, field), getattr(want, field)), field

    first = evaluator.launch(obs, legal)
    second = evaluator.launch(obs, legal)  # two unread launches: legal, no token
    first.result()
    second.result()


# --------------------------------------------------------------------------
# 4.2 -- GPU-only: the pinned staging pair actually holding memory
# --------------------------------------------------------------------------


def _cuda_evaluators() -> tuple[AsyncEvaluator, AsyncEvaluator]:
    device = torch.device("cuda")
    eager = AsyncEvaluator(_tiny_net().to(device), _config("off"))
    graphed = AsyncEvaluator(_tiny_net().to(device), _config("on"))
    return eager, graphed


@_SKIP_NO_GPU
def test_eager_cuda_launches_still_carry_no_token() -> None:
    """``forward_graph="off"`` on CUDA: unchanged by this ticket (B1).

    No width limit and no token, so two launches may be left unread at once --
    the eager branch :meth:`AsyncEvaluator._launch_eager` is, byte for byte,
    what ``launch`` always did on this path.
    """
    eager, _ = _cuda_evaluators()
    obs, legal = _batch(4)
    first = eager.launch(obs, legal)
    second = eager.launch(obs, legal)
    first.result()
    second.result()
    assert eager.staging(4) is None


@_SKIP_NO_GPU
def test_a_refused_graphs_launch_leaves_the_unread_batch_intact() -> None:
    """A launch refused for an unread predecessor must not touch its buffer.

    Launch A, try to launch B before reading A (refused by the token), then
    read A: its bytes must still agree with evaluating A alone, eagerly --
    proof the refused B never reached the staging write or the replay.
    """
    _, graphed = _cuda_evaluators()
    eager, _ = _cuda_evaluators()
    obs_a, legal_a = _batch(4, seed=1)
    handle = graphed.launch(obs_a, legal_a)
    obs_b, legal_b = _batch(4, seed=2)
    with pytest.raises(RuntimeError, match="KOM-048"):
        graphed.launch(obs_b, legal_b)
    got = handle.result()
    want = eager.evaluate(obs_a, legal_a)
    for field in ("policy_logits", "wdl", "moves_left"):
        assert np.allclose(
            np.asarray(getattr(got, field), dtype=np.float64),
            np.asarray(getattr(want, field), dtype=np.float64),
            rtol=1e-5,
            atol=1e-5,
        ), field


@_SKIP_NO_GPU
def test_a_too_wide_graphs_launch_is_refused_by_name_and_the_next_succeeds() -> None:
    """The width ValueError, then a normal launch right after -- no latch."""
    _, graphed = _cuda_evaluators()
    too_wide_obs, too_wide_legal = _batch(MAX_BATCH + 1)
    with pytest.raises(ValueError, match="max_batch"):
        graphed.launch(too_wide_obs, too_wide_legal)
    obs, legal = _batch(3)
    got = graphed.evaluate(obs, legal)
    assert np.all(np.isfinite(np.asarray(got.wdl)))


@_SKIP_NO_GPU
def test_k0_is_refused_before_width_on_the_graphs_path() -> None:
    """K=0 beats width: the sparse index runs, and raises, before ``claim``."""
    device = torch.device("cuda")
    config = InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=MAX_BATCH,
        sparse_policy=True,
        forward_graph="on",
    )
    graphed = AsyncEvaluator(_tiny_net().to(device), config)
    obs, _ = _batch(MAX_BATCH + 1)
    legal = np.ones((MAX_BATCH + 1, NUM_ACTIONS), dtype=np.bool_)
    legal[0, :] = False  # K=0 on row 0, in a batch that is ALSO too wide
    with pytest.raises(ValueError, match="K=0") as excinfo:
        graphed.launch(obs, legal)
    assert "captured at a fixed shape" not in str(excinfo.value)


@_SKIP_NO_GPU
def test_staging_buffers_never_serve_a_previous_batch() -> None:
    """X, Y, Z, X again: the second X is bitwise equal to the first.

    X(``MAX_BATCH``), Y(7), Z(1), X again -- each read immediately via
    ``evaluate``, so the alternating staging pair cycles through widths other
    than X's between the two X launches. If a pair's leftover bytes from Y or
    Z ever leaked into the next launch that reused it, the two X answers
    would disagree.
    """
    _, graphed = _cuda_evaluators()
    obs_x, legal_x = _batch(MAX_BATCH, seed=56)
    first_x = graphed.evaluate(obs_x, legal_x)
    graphed.evaluate(*_batch(7, seed=7))
    graphed.evaluate(*_batch(1, seed=1))
    second_x = graphed.evaluate(obs_x, legal_x)
    for field in ("policy_logits", "wdl", "moves_left"):
        assert np.array_equal(
            np.asarray(getattr(first_x, field)), np.asarray(getattr(second_x, field))
        ), field
