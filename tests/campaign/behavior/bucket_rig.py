"""The async-loop bucket rig: a fake self-play supervisor (KOM-1240 U5r).

:class:`FakeSupervisor` stands in for
:class:`~komugi.selfplay.orchestrate.SelfPlaySupervisor` everywhere U5c/U5d/U6b
drive the campaign's async loop in-process: same constructor, same ``start``/
``poll``/``publish``/``stop`` surface, but no process is ever spawned. It
closes a bucket by writing the real on-disk artifacts a lane's workers would
have (shard rows at the real schema, lane-done markers, ``CLOSED``), and acks a
publish by writing the real :class:`~komugi.selfplay.asyncloop.SwapAck` log,
digested exactly as the trainer and the server digest a checkpoint.

**The digest, and the bug this module exists not to repeat.** A checkpoint's
``model_state`` holds both the optimiser-touched parameters and BatchNorm's
running-statistics buffers. The trainer
(:func:`~komugi.train.step.training_iteration`) and the inference server digest
only :func:`~komugi.train.digest.parameter_keys` of their own net -- the
parameters, never the buffers -- because a buffer can drift on a frozen net
and a parameter cannot. An earlier draft of this rig digested
``sorted(checkpoint.model_state)``, which includes the buffers, so its
``publish()`` acked a sha256 the trainer and the server would never produce:
every default ack mismatched, which is exactly what trips CROSS_ROLE. Hence
:meth:`FakeSupervisor.publish`'s one rule: build ``net = model_factory()``
once, in the constructor, and digest with
``canonical_digest(state, parameter_keys(net))`` -- never the full state dict.

This module imports only :mod:`komugi.selfplay.asyncloop`,
:class:`~komugi.selfplay.orchestrate.SupervisorStatus`,
:mod:`komugi.train.checkpoint`, :mod:`komugi.train.digest`, and
``test_tripwires``' ``_schema_row`` (the sibling-module idiom
``test_close_iteration_crash.py`` already uses). It does **not** import
``komugi.campaign.bucket_loop`` -- that module has no ``run_bucket_campaign``
until U5c, and every caller here drives the campaign loop by name on an
already-imported module (:func:`install_fast_trainer`'s own contract).

``config``, ``selfplay`` and ``inference`` are accepted and used
structurally (``config.orchestrator.workers``, ``config.root``,
``config.first_bucket``, ``config.end_bucket``, ``selfplay.games_in_flight``,
``inference.shards``) rather than imported by type, which is what keeps this
module's own import list to the four items above: the real
:class:`~komugi.selfplay.orchestrate.SupervisorConfig`,
:class:`~komugi.config.SelfPlayConfig` and
:class:`~komugi.selfplay.inference.InferenceConfig` satisfy that shape, and so
does any test double that does.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import pytest
import test_tripwires
import torch

from komugi.selfplay.asyncloop import (
    SWAP_ACKS_DIRNAME,
    LaneDone,
    SwapAck,
    append_swap_ack,
    bucket_shard_root,
    is_closed,
    read_bucket_spec,
    reset_open_buckets,
    write_closed,
    write_lane_done,
)
from komugi.selfplay.orchestrate import SupervisorStatus, worker_shard_dir
from komugi.selfplay.records import SCHEMA
from komugi.selfplay.worker import game_id
from komugi.train.checkpoint import load_checkpoint_file, save_checkpoint
from komugi.train.digest import Digest, canonical_digest, parameter_keys
from komugi.train.shards import ShardWriter

ModelFactory = Callable[[], torch.nn.Module]
FatalWhen = Callable[["FakeSupervisor"], "str | None"]

_PARAMETER_GAIN: float = 1.25
_PARAMETER_SHIFT: float = 0.01
"""How :func:`install_fast_trainer`'s stand-in moves every parameter.

Multiply-then-shift so two calls never return to a fixed point (a pure
multiply has 0.0 as one, and the net's biases start at 0.0): the liveness
digest must see the net move every time this stand-in runs, the same reason
``test_close_iteration_crash.py``'s own ``train`` closure mutates this way.
"""


class FakeSupervisor:
    """A same-surface stand-in for :class:`SelfPlaySupervisor`, no process spawned.

    Args:
        model_factory: Builds the net whose parameter keys every ack is
            digested over. Called exactly once, here, so a factory that is
            expensive to build (the campaign's real net) is paid for once per
            instance -- exactly as the real supervisor's own constructor pays
            for ``require_module_level_factory`` once rather than per publish.
        config: Duck-typed as ``root: str``, ``first_bucket: int``,
            ``end_bucket: int``, ``orchestrator.workers: int`` -- exactly
            :class:`~komugi.selfplay.orchestrate.SupervisorConfig`'s shape.
        selfplay: Duck-typed as ``games_in_flight: int``.
        inference: Duck-typed as ``shards: int``.
        rows_per_lane: How many rows :meth:`poll` writes to each lane when it
            closes a bucket (half that many, rounded down, for a bucket named
            in `hold_partial`).
        drop_acks: Shard indices :meth:`publish` writes no ack line for at
            all -- the "ack never arrives" case SWAP_STALLED exists to catch.
        wrong_digest: Shard indices whose ack is ``ok=True`` with a sha256
            that does **not** match the file's real digest -- the CROSS_ROLE
            case: a server that claims success on the wrong weights.
        refuse: Shard indices whose ack is ``ok=False``, as a server refusing
            a swap it loaded the file for but rejected.
        hold_partial: Bucket numbers :meth:`poll` leaves open on purpose: it
            writes half of `rows_per_lane` rows to each lane and no lane-done
            marker at all, so the bucket can never reach ``CLOSED``.
        fatal_when: Checked once per :meth:`poll`, after that pass's buckets
            close, and given `self`; a non-``None`` return becomes
            ``SupervisorStatus.fatal`` and ends the run (``running=False``),
            mirroring the real supervisor's one-shot fatal latch (review R1:
            once fatal is set, it stays set).
        draft_factory: The real supervisor's keyword (KOM-1423): recorded as
            :attr:`draft_factory`, never called -- this fake spawns no server.

    The contract leaves the knobs' exact shapes open; shard-indexed knobs as
    ``frozenset[int]`` and the one bucket-indexed knob (`hold_partial`) as
    ``frozenset[int]`` of bucket numbers is the simplest choice that lets a
    test name exactly which shard or bucket it is forcing.
    """

    instances: ClassVar[list["FakeSupervisor"]] = []
    """Every instance ever constructed, oldest first (never cleared here).

    A caller that monkeypatches ``SelfPlaySupervisor`` with this class has no
    other way to reach the instance the code under test built for itself --
    this registry is that handle, for U5c/U5d/U6b.
    """

    def __init__(
        self,
        model_factory: ModelFactory,
        config: Any,
        selfplay: Any,
        inference: Any,
        *,
        rows_per_lane: int = 4,
        drop_acks: frozenset[int] = frozenset(),
        wrong_digest: frozenset[int] = frozenset(),
        refuse: frozenset[int] = frozenset(),
        hold_partial: frozenset[int] = frozenset(),
        fatal_when: FatalWhen | None = None,
        draft_factory: Any = None,
    ) -> None:
        """Validate nothing a real construction would reject; build the net once."""
        self.draft_factory = draft_factory
        self.config = config
        self.selfplay = selfplay
        self.inference = inference
        self.rows_per_lane = rows_per_lane
        self.drop_acks = drop_acks
        self.wrong_digest = wrong_digest
        self.refuse = refuse
        self.hold_partial = hold_partial
        self.fatal_when = fatal_when

        self._param_keys = parameter_keys(model_factory())
        self._started = False
        self._running = False
        self._ack_dir = ""
        self._closed: list[int] = []
        self._processed: set[int] = set()
        self._fatal: str | None = None
        self._publish_count = 0
        self.publish_envs: list[dict[str, str]] = []
        """One ``dict(os.environ)`` snapshot per :meth:`publish` call, in order."""

        type(self).instances.append(self)

    @property
    def closed(self) -> tuple[int, ...]:
        """Return every bucket closed so far, ascending."""
        return tuple(self._closed)

    def start(self) -> None:
        """Resume from disk exactly as the real supervisor's ``start`` does.

        Raises:
            RuntimeError: If called more than once.
        """
        if self._started:
            raise RuntimeError("FakeSupervisor.start() may be called only once")
        self._started = True
        reset_open_buckets(self.config.root, self.config.first_bucket)
        self._ack_dir = str(Path(self.config.root) / SWAP_ACKS_DIRNAME)
        self._running = True

    def poll(self) -> SupervisorStatus:
        """Close every bucket whose gate is open, then report the snapshot.

        See the class docstring for exactly what closing a bucket writes.
        """
        if self._running:
            self._advance()
        return SupervisorStatus(
            running=self._running,
            incarnation=0 if self._started else -1,
            closed=self.closed,
            restarts=0,
            restart_history=(),
            fatal=self._fatal,
            publish_count=self._publish_count,
            ack_dir=self._ack_dir,
        )

    def publish(self, path: str) -> int:
        """Load `path`, ack every shard, and return the publish count.

        Raises:
            RuntimeError: If called before :meth:`start`.
            ValueError: If `path` does not verify as a checkpoint.
        """
        if not self._started:
            raise RuntimeError("FakeSupervisor.publish() called before start()")
        checkpoint = load_checkpoint_file(path)
        if checkpoint is None:
            raise ValueError(f"{path} does not verify as a checkpoint")
        digest = canonical_digest(checkpoint.model_state, self._param_keys)
        self._publish_count += 1
        count = self._publish_count
        for shard in range(self.inference.shards):
            if shard in self.drop_acks:
                continue
            append_swap_ack(self._ack_dir, self._ack_for(shard, count, path, checkpoint.step, digest))
        self.publish_envs.append(dict(os.environ))
        return count

    def _ack_for(
        self, shard: int, count: int, path: str, ema_step: int, digest: Digest
    ) -> SwapAck:
        """Return shard `shard`'s ack for publish `count`, honouring its knobs."""
        now = time.time()
        pid = os.getpid()
        if shard in self.refuse:
            return SwapAck(
                shard=shard,
                publish=count,
                path=path,
                ema_step=None,
                sha256=None,
                param_count=None,
                data_ptr_stable=False,
                ok=False,
                error="refused by FakeSupervisor.refuse",
                applied_at=now,
                pid=pid,
            )
        sha256 = digest.sha256[::-1] if shard in self.wrong_digest else digest.sha256
        return SwapAck(
            shard=shard,
            publish=count,
            path=path,
            ema_step=ema_step,
            sha256=sha256,
            param_count=digest.scalars,
            data_ptr_stable=True,
            ok=True,
            error=None,
            applied_at=now,
            pid=pid,
        )

    def stop(self, timeout_s: float | None = None) -> None:
        """End the run without touching a tripwire; idempotent after start.

        Raises:
            RuntimeError: If called before :meth:`start`.
        """
        if not self._started:
            raise RuntimeError("FakeSupervisor.stop() called before start()")
        self._running = False

    def _advance(self) -> None:
        """Close every bucket whose spec exists and is not yet handled."""
        workers = self.config.orchestrator.workers
        lanes = self.selfplay.games_in_flight
        for bucket in range(self.config.first_bucket, self.config.end_bucket):
            if bucket in self._processed or is_closed(self.config.root, bucket):
                continue
            if read_bucket_spec(self.config.root, bucket) is None:
                continue
            self._close_or_hold(bucket, workers, lanes)
        if len(self._closed) >= self.config.end_bucket - self.config.first_bucket:
            self._running = False
        if self.fatal_when is not None and self._fatal is None:
            reason = self.fatal_when(self)
            if reason is not None:
                self._fatal = reason
                self._running = False

    def _close_or_hold(self, bucket: int, workers: int, lanes: int) -> None:
        """Write one bucket's rows (and markers, unless held), per the knobs."""
        partial = bucket in self.hold_partial
        full_count = self.rows_per_lane
        count = full_count // 2 if partial else full_count
        shard_root = bucket_shard_root(self.config.root, bucket)
        for worker in range(workers):
            for lane in range(lanes):
                lane_arg = lane if lanes > 1 else None
                directory = Path(worker_shard_dir(str(shard_root), worker, 0, lane_arg))
                opened_at = time.time()
                # `index` runs across every lane of a worker's bucket so no two
                # rows this pass writes collide; the real `game_id` packing
                # already keeps different workers (and, via the `bucket *
                # lanes` term, different buckets) apart on its own (contract
                # leaves the exact formula open; this is the simplest one that
                # is unique within everything one `FakeSupervisor` ever writes).
                base_index = (bucket * lanes + lane) * full_count
                with ShardWriter(directory, SCHEMA, samples_per_shard=max(count, 1)) as writer:
                    for offset in range(count):
                        row = dict(test_tripwires._schema_row(offset))
                        row["game_id"] = torch.tensor(
                            game_id(worker, 0, base_index + offset), dtype=torch.int64
                        )
                        writer.append(row)
                if partial:
                    continue
                finished_at = time.time()
                write_lane_done(
                    self.config.root,
                    LaneDone(
                        bucket=bucket,
                        worker_id=worker,
                        lane=lane,
                        incarnation=0,
                        games=1,
                        rows=count,
                        pid=os.getpid(),
                        opened_at=opened_at,
                        finished_at=finished_at,
                        game_starts=(opened_at,),
                    ),
                )
        self._processed.add(bucket)
        if partial:
            return
        write_closed(self.config.root, bucket, workers, lanes)
        self._closed.append(bucket)


def install_fast_trainer(
    monkeypatch: pytest.MonkeyPatch,
    loop_module: ModuleType,
    *,
    history: tuple[dict[str, float], ...],
) -> None:
    """Patch `loop_module.training_iteration` with a stand-in that genuinely trains.

    `loop_module` is the module whose module-level ``training_iteration`` name
    gets patched (callers pass ``komugi.campaign.bucket_loop``, imported by
    name there for exactly this reason). The rig itself never imports that
    module -- see this file's docstring -- so a caller already holding it
    passes it in.

    As in ``test_close_iteration_crash.py:115-177``'s own ``train`` closure:
    every parameter is moved (so the liveness digest always sees learning),
    and a checkpoint is published at the loop's own ``global_step_base +
    steps``, under the loop's own ``checkpoint_dir`` and ``iteration``. Unlike
    that closure, self-play is not patched here -- :class:`FakeSupervisor` is
    this rig's answer to that half, driven directly by whatever campaign loop
    `loop_module` names.
    """

    def train(net: Any, source: Any, step: Any, **kwargs: Any) -> list[dict[str, float]]:
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.mul_(_PARAMETER_GAIN).add_(_PARAMETER_SHIFT)
        save_checkpoint(
            kwargs["checkpoint_dir"],
            int(kwargs["global_step_base"]) + int(kwargs["steps"]),
            dict(net.state_dict()),
            step.optimizer.state_dict(),
            {"iteration": int(kwargs["iteration"]), "role": "train"},
        )
        return [dict(entry) for entry in history]

    monkeypatch.setattr(loop_module, "training_iteration", train)
