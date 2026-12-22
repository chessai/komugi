// KOM-1471: what a progress event shows while the mate check runs. The search
// picks its move by what it has proven at the root (search.ts's
// inTreeMateRootPick): a move proven won first, and none proven lost while
// another is left. Every event must show that move, and `pv` must start with
// it. `topMoves` ranks by the scores alone, so its first entry is the move an
// event showed before it knew of the proofs. The positions are synthetic
// (support/kom1471_roots.ts, fixtures/kom1471_tier.json), and the evaluator
// and the backend are fake.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { before, test } from 'node:test';

import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { registerMateSolver } from '../src/mate.ts';
import { registeredMateModule } from '../src/mate/registry.ts';
import type { WorkerProgressEvent, WorkerReplyOk } from '../src/protocol.ts';
import { inTreeMateRootFlags, inTreeMateRootPick } from '../src/search/search.ts';
import { selectAction } from '../src/search/select.ts';
import { b1Root } from './support/kom1471_roots.ts';
import type { G1Root } from './support/kom1471_roots.ts';

type EngineOptions = NonNullable<ConstructorParameters<typeof WorkerEngine>[0]>;

// One event, and what the search's tree held when it was sent.
interface Seen {
  event: WorkerProgressEvent;
  pick: number; // the action the search's own rule chooses
  leader: number; // topMoves' first
  outcome: number; // of the event's move: 1 proven won, -1 proven lost, else 0
  left: number; // the root's moves that are not proven lost
  tried: boolean; // whether the search has tried the event's move
}

function evaluator(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

// One search on a new engine whose init landed on one-thread wasm, where
// 'auto' has the check on, and its events.
async function watch(root: G1Root, fields: object, options: EngineOptions = {}): Promise<{ seen: Seen[]; reply: WorkerReplyOk }> {
  const seen: Seen[] = [];
  const onProgress = (event: WorkerProgressEvent): void => {
    const { root: node, config, bias, inTreeMate: run } = engine.tree!;
    const plain = selectAction(node!, config, { bias });
    const outcome = (index: number): number => (run === null ? 0 : run.edgeOutcome(node!, index));
    const index = node!.actions.indexOf(event.bestAction);
    // A mask of every move, not null: with null the rule notes its choice in
    // the search's stats.
    const every = new Uint8Array(node!.width).fill(1);
    const flags = run === null ? null : inTreeMateRootFlags(node!, run);
    seen.push({
      event,
      pick: node!.actions[flags === null ? plain : inTreeMateRootPick(node!, config, bias, flags, every, plain)]!,
      leader: event.topMoves![0]!.action,
      outcome: outcome(index),
      left: Array.from(every.keys()).filter((i) => outcome(i) >= 0).length,
      tried: node!.children.has(index),
    });
  };
  const engine: WorkerEngine = new WorkerEngine({ clock: () => 0, onProgress, ...options });
  engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  const session = async () => ({ warmup: async () => undefined, run: async () => undefined });
  const init = await engine.init(
    { id: 'i', modelUrl: 'model.onnx', modelSha256: 'sha-a' },
    {
      sessionFactory: { setNumThreads: () => undefined, createWebgpu: session, createWasm: session },
      gpu: undefined,
      isolated: false,
      hardwareConcurrency: 8,
      now: () => 0,
      createBatchBackend: async () => evaluator(),
    },
  );
  assert.ok(!('err' in init) && init.backend === 'wasm' && init.threads === 1, JSON.stringify(init));
  const { fen, history, profile } = root;
  const reply = await engine.handleFast({ id: 'r', fen, history, rules: profile, topN: 1, ...fields }, evaluator());
  assert.ok(!('err' in reply), JSON.stringify(reply));
  return { seen, reply };
}

// What holds for every event of every search.
function assertShowsThePick({ seen, reply }: { seen: Seen[]; reply: WorkerReplyOk }): void {
  for (const { event, pick, outcome, left } of seen) {
    const at = `after ${event.playouts} playouts`;
    assert.ok(event.pv.length > 0, `${at}: pv is empty`);
    assert.equal(event.pv[0], event.bestSan, `${at}: pv starts with another move`);
    assert.ok(outcome >= 0 || left === 0, `${at}: ${event.bestSan} is proven lost, and ${left} moves are not`);
    assert.equal(event.bestAction, pick, `${at}: not the move the search would pick`);
  }
  // The last event stands where the playouts ended: it shows the move the
  // search went on to test.
  const { tactical, playouts } = reply.stats;
  assert.equal(seen.at(-1)!.event.playouts, playouts);
  assert.deepEqual(tactical!.dropMateRefuted, []);
  assert.equal(seen.at(-1)!.event.bestAction, tactical!.overridden ?? reply.action);
}

const CASUAL = { sims: 100, batch: 2, progressEveryPlayouts: 2 };

before(() => assert.equal(registerMateSolver(), 'registered'));

test('no event shows a move proven lost while another is left, or an empty pv', async () => {
  const { seen, reply } = await watch(b1Root(0), { ...CASUAL, inTreeMate: 'auto' });
  assert.ok(reply.stats.inTreeMate!.checks > 0);
  assert.equal(seen.length, 50);
  assertShowsThePick({ seen, reply });
  // The scores alone led to a lost move, and with every tried move lost the
  // search would play one it has not tried: pv is then that move alone.
  assert.ok(seen.some(({ event, leader }) => leader !== event.bestAction));
  const untried = seen.filter(({ tried }) => !tried);
  assert.ok(untried.length > 0);
  for (const { event } of untried) assert.deepEqual(event.pv, [event.bestSan]);
});

test('an event shows a move proven won while another still leads, and the line after it', async () => {
  const { tier5 } = JSON.parse(readFileSync(new URL('./fixtures/kom1471_tier.json', import.meta.url), 'utf8')) as {
    tier5: G1Root[];
  };
  // Without the look for a mate of its own, which would play it at once.
  const options = { inTreeMate: { plies: 5, budget: 500, wasm: registeredMateModule()!, rootOwnMate: false } };
  const { seen, reply } = await watch(tier5[2]!, { sims: 100, batch: 1, progressEveryPlayouts: 1 }, options);
  assertShowsThePick({ seen, reply });
  const behind = seen.filter(({ event, leader, outcome }) => outcome > 0 && leader !== event.bestAction);
  assert.ok(behind.length > 0);
  for (const { event } of behind) assert.ok(event.pv.length > 1, `after ${event.playouts} playouts: ${event.pv.join(' ')}`);
});

test('with the check off an event shows the move that leads', async () => {
  const { seen, reply } = await watch(b1Root(5), { ...CASUAL, inTreeMate: false });
  assert.equal(reply.stats.inTreeMate, undefined);
  assert.equal(seen.length, 50);
  assertShowsThePick({ seen, reply });
  for (const { event, leader } of seen) assert.equal(event.bestAction, leader);
});
