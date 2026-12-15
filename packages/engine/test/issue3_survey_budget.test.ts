// Issue #3: the post-search refutation survey (search.ts's TacticalSurvey)
// must check the move the search is about to play (and every replacement
// for a refuted one) before anything but its transition cap can end it, and
// must stop the rest of the scan at a `maxMs` deadline, a user stop, or (in
// a ponder search) at once, instead of running its whole transition cap. Fake evaluator throughout (a
// policy-biased copy where the search must be steered onto one root edge),
// and fake clocks that only move when the test moves them.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import type { WorkerReply, WorkerReplyOk, WorkerRequest } from '../src/protocol.ts';
import { RepetitionRule } from '../src/repetition.ts';
import { MatchNode } from '../src/search/node.ts';
import { DEFAULT_TRANSITION_CAP, type MatchTactical, TacticalSurvey } from '../src/search/search.ts';
import { MatchGameState } from '../src/search/state.ts';

// search.ts's SURVEY_POLL_INTERVAL (transitions between two deadline polls),
// restated so this file also loads against a search.ts without it.
const POLL_INTERVAL = 32;

// A committed oracle position (default rules, drafting closed, White to
// move, 293 legal moves). BLUNDER is a drop after which Black has an
// immediate Marshal capture, and the edges below it in action-id order cost
// more than DEFAULT_TRANSITION_CAP survey transitions, so an ascending scan
// never reaches it.
const BLUNDER_FEN = '9/1j7/r5knm/4w|j:r|1g1/9/9/3A2M2/2R2|I:C|3/2FN4F G1J2W2N2R1S2D4A1K1T1/i1w1n2s2f2d4c1a2t1 w 3 - 9';
const BLUNDER = 33352;

// A KOM_SEARCH fixture position (Black to move, 229 legal moves, drafting
// closed): no move allows a Marshal capture, and a full refutation pass
// costs 53,357 transitions, so a survey left alone always hits the cap.
const WIDE_FEN = '9/1m7/9/9/9/9/9/6M2/4F4 G1I1J2W2N3R2S2F1D4C1A2K1T1/g1i1j2w2n3r2s2f2d4c1a2k1t1 b 3 - 2';

type OkReply = WorkerReplyOk & { stats: WorkerReplyOk['stats'] & { tactical: MatchTactical } };

function asOk(reply: WorkerReply): OkReply {
  assert.ok(!('err' in reply), `expected an ok reply, got ${JSON.stringify(reply)}`);
  const ok = reply as OkReply;
  assert.ok(ok.stats.tactical !== null, 'discovery is on: tactical must be set');
  assert.equal(ok.stats.tactical.skippedReason, null, 'drafting is closed: the survey must run');
  return ok;
}

function gameOf(fen: string): Game {
  return new Game(boardFromFen(fen), RepetitionRule.PLACEMENT);
}

function legalOf(game: Game): number[] {
  const mask = game.validMoves();
  const out: number[] = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) out.push(i);
  return out;
}

// One root edge as the survey checks it: its own transition, then the
// opponent's replies in ascending order up to the first that wins for the
// opponent. Returns that cost and whether such a reply exists.
function edgeSurvey(game: Game, action: number): { cost: number; refuted: boolean } {
  const opponent = 1 - game.player;
  const g = game.clone();
  g.play(action);
  let cost = 1;
  const w = g.winState();
  if (w[0] !== 0 || w[1] !== 0 || w[2] !== 0) return { cost, refuted: false };
  for (const reply of legalOf(g)) {
    g.play(reply);
    cost += 1;
    const outcome = g.winState();
    g.undo();
    if (outcome[opponent] === 1) return { cost, refuted: true };
  }
  return { cost, refuted: false };
}

// The replies after `action` that win for the opponent (Marshal captures).
function winningReplies(game: Game, action: number): number[] {
  const opponent = 1 - game.player;
  const g = game.clone();
  g.play(action);
  return legalOf(g).filter((reply) => {
    g.play(reply);
    const outcome = g.winState();
    g.undo();
    return outcome[opponent] === 1;
  });
}

// The fake evaluator with the given policy logits overridden and `hidden`'s
// pushed far below, so the search spends its playouts on the raised root
// edges and never looks at the hidden replies: a network blind to the tactic
// the survey exists to catch. `onCall` runs once per batch (fake clocks
// advance there).
function logitEvaluator(
  logits: Array<[number, number]>,
  hidden: number[] = [],
  onCall: () => void = () => {},
): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => {
    onCall();
    return states.map((state) => {
      const e = leaf(state);
      if (logits.length === 0 && hidden.length === 0) return e;
      const policyLogits = Float32Array.from(e.policyLogits);
      for (const [action, logit] of logits) policyLogits[action] = logit;
      for (const action of hidden) policyLogits[action] = -30;
      return { ...e, policyLogits };
    });
  };
}

// `favoured` raised to logit 30, or the plain fake evaluator for null.
function biasedEvaluator(favoured: number | null, hidden: number[] = [], onCall: () => void = () => {}): MlhBatchEvaluator {
  return logitEvaluator(favoured === null ? [] : [[favoured, 30]], hidden, onCall);
}

test('precondition: BLUNDER allows a Marshal capture and lies past the cap in action-id order', () => {
  const game = gameOf(BLUNDER_FEN);
  const legal = legalOf(game);
  assert.ok(legal.includes(BLUNDER), 'BLUNDER must be legal');
  assert.equal(edgeSurvey(game, BLUNDER).refuted, true, 'BLUNDER must allow an immediate Marshal capture');
  assert.ok(winningReplies(game, BLUNDER).length > 0);
  let before = 0;
  for (const action of legal) {
    if (action >= BLUNDER) break;
    before += edgeSurvey(game, action).cost;
  }
  assert.ok(
    before >= DEFAULT_TRANSITION_CAP,
    `the edges before BLUNDER cost ${before} transitions, which must reach the cap ${DEFAULT_TRANSITION_CAP}`,
  );
});

for (const batch of [1, 8]) {
  test(`an unsafe chosen edge past the cap in action-id order is surveyed and overridden (batch ${batch})`, async () => {
    const engine = new WorkerEngine({ clock: () => 0 });
    const request: WorkerRequest = { id: `b${batch}`, fen: BLUNDER_FEN, sims: 64, batch };
    const hidden = winningReplies(gameOf(BLUNDER_FEN), BLUNDER);
    const reply = asOk(await engine.handleFast(request, biasedEvaluator(BLUNDER, hidden)));
    const tactical = reply.stats.tactical;
    assert.notEqual(reply.action, BLUNDER, 'the survey must keep the engine from playing BLUNDER');
    assert.equal(tactical.overridden, BLUNDER, 'the search must have chosen BLUNDER before the survey');
    assert.ok(tactical.refuted.includes(BLUNDER), `BLUNDER must be refuted, got ${JSON.stringify(tactical.refuted)}`);
  });
}

test('with the deadline already passed, the chosen edge is still surveyed and overridden', async () => {
  let now = 0;
  const engine = new WorkerEngine({ clock: () => now });
  const request: WorkerRequest = { id: 'd', fen: BLUNDER_FEN, sims: 1000, batch: 8, maxMs: 40 };
  const hidden = winningReplies(gameOf(BLUNDER_FEN), BLUNDER);
  const reply = asOk(await engine.handleFast(request, biasedEvaluator(BLUNDER, hidden, () => (now += 5))));
  assert.equal(reply.stats.deadlineHit, true, 'the deadline must end the playouts');
  assert.notEqual(reply.action, BLUNDER, 'the survey must keep the engine from playing BLUNDER');
  assert.equal(reply.stats.tactical.overridden, BLUNDER);
});

test('the survey stops within one poll interval of a deadline that passed during the playouts', async () => {
  let now = 0;
  const engine = new WorkerEngine({ clock: () => now });
  const request: WorkerRequest = { id: 'w', fen: WIDE_FEN, sims: 1000, batch: 8, maxMs: 12 };
  const reply = asOk(await engine.handleFast(request, biasedEvaluator(null, [], () => (now += 5))));
  assert.equal(reply.stats.deadlineHit, true, 'the deadline must end the playouts');
  const game = gameOf(WIDE_FEN);
  const width = legalOf(game).length;
  // rootWin probes every legal move once (no move wins outright here); the
  // rest is the refutation pass.
  const pass = reply.stats.tactical.candidateTransitions - width;
  const chosen = edgeSurvey(game, reply.action).cost;
  assert.equal(reply.stats.tactical.truncated, true, 'a survey cut short by the deadline is truncated');
  assert.ok(
    pass <= chosen + POLL_INTERVAL,
    `the refutation pass spent ${pass} transitions after the deadline; at most ${chosen} (the chosen edge) + ${POLL_INTERVAL} allowed`,
  );
});

test('a sims-only search reads no clock in the survey: same reply under a racing and a frozen clock', async () => {
  const run = async (clock: () => number) => {
    const engine = new WorkerEngine({ clock });
    const request: WorkerRequest = { id: 's', fen: WIDE_FEN, sims: 16, batch: 8 };
    const reply = asOk(await engine.handleFast(request, biasedEvaluator(null)));
    const { ms: _ms, ...stats } = reply.stats;
    return { action: reply.action, stats };
  };
  let t = 0;
  const racing = await run(() => (t += 1e9));
  const frozen = await run(() => 0);
  assert.deepEqual(racing, frozen);
  assert.equal(frozen.stats.tactical.truncated, true);
  assert.equal(
    frozen.stats.tactical.candidateTransitions,
    legalOf(gameOf(WIDE_FEN)).length + DEFAULT_TRANSITION_CAP,
    'with no deadline the refutation pass spends exactly its transition cap',
  );
});

// The survey on its own, over a bare root (every legal move, no statistics).
function surveyFixture(fen: string): { state: MatchGameState; root: MatchNode; legal: number[] } {
  const game = gameOf(fen);
  const state = new MatchGameState(game, { minPlacements: 10, isRoot: true });
  const legal = legalOf(game);
  const root = new MatchNode({
    toPlay: state.toPlay(),
    isTerminal: false,
    actions: Int32Array.from(legal),
    logits: new Float32Array(legal.length),
    wdlNet: new Float64Array(3),
    biasKey: 0,
  });
  return { state, root, legal };
}

test('TacticalSurvey: the first picked edge is checked in full even when shouldStop is already true', () => {
  const { state, root, legal } = surveyFixture(WIDE_FEN);
  const first = legal.length - 1;
  let polls = 0;
  const survey = new TacticalSurvey(DEFAULT_TRANSITION_CAP, () => {
    polls += 1;
    return true;
  });
  survey.refutationMask(state, root, () => first);
  const record = survey.record({});
  assert.equal(record.candidateTransitions, edgeSurvey(state.game, legal[first]!).cost);
  assert.equal(record.truncated, true);
  assert.equal(polls, 1);
});

test('TacticalSurvey: shouldStop is polled every POLL_INTERVAL transitions after the first edge', () => {
  const { state, root, legal } = surveyFixture(WIDE_FEN);
  const first = legal.length - 1;
  const firstCost = edgeSurvey(state.game, legal[first]!).cost;
  const K = 5;
  let polls = 0;
  const survey = new TacticalSurvey(DEFAULT_TRANSITION_CAP, () => {
    polls += 1;
    return polls >= K;
  });
  survey.refutationMask(state, root, () => first);
  const record = survey.record({});
  assert.equal(polls, K);
  assert.equal(record.truncated, true);
  assert.equal(record.candidateTransitions, firstCost + (K - 1) * POLL_INTERVAL);
});

test('TacticalSurvey: a refutation in the ascending pass that moves the pick checks the new pick next', () => {
  const { state, root, legal } = surveyFixture(BLUNDER_FEN);
  const blunder = legal.indexOf(BLUNDER);
  const safe = legal.findIndex((action) => !edgeSurvey(state.game, action).refuted);
  // The three-way rule's shape: one pick while nothing is refuted, another
  // once anything is (here BLUNDER, which an ascending pass never reaches).
  const pick = (allowed: Uint8Array): number => (allowed.every((x) => x === 1) ? safe : blunder);
  const survey = new TacticalSurvey(DEFAULT_TRANSITION_CAP);
  const allowed = survey.refutationMask(state, root, pick);
  const record = survey.record({});
  assert.equal(record.truncated, true, 'the cap must still end the pass');
  assert.equal(allowed[blunder], 0);
  assert.ok(record.refuted.includes(BLUNDER), `BLUNDER must be refuted, got ${JSON.stringify(record.refuted)}`);
});

// A second move that also allows a Marshal capture, raised just below
// BLUNDER: once BLUNDER is refuted, it is the search's next choice.
const BLUNDER2 = 4921;

test('under a passed deadline, every replacement for a refuted pick is surveyed too', async () => {
  const game = gameOf(BLUNDER_FEN);
  assert.equal(edgeSurvey(game, BLUNDER2).refuted, true, 'BLUNDER2 must allow an immediate Marshal capture');
  const hidden = [...winningReplies(game, BLUNDER), ...winningReplies(game, BLUNDER2)];
  let now = 0;
  const engine = new WorkerEngine({ clock: () => now });
  const request: WorkerRequest = { id: 'r', fen: BLUNDER_FEN, sims: 1000, batch: 8, maxMs: 40 };
  const evaluator = logitEvaluator([[BLUNDER, 30], [BLUNDER2, 29]], hidden, () => (now += 5));
  const reply = asOk(await engine.handleFast(request, evaluator));
  assert.equal(reply.stats.deadlineHit, true, 'the deadline must end the playouts');
  assert.notEqual(reply.stats.tactical.overridden, null, 'the first pick must have been refuted');
  assert.equal(
    edgeSurvey(game, reply.action).refuted,
    false,
    `the played move ${reply.action} allows an immediate Marshal capture`,
  );
});

test('TacticalSurvey: replacements are checked on a budget of their own, 3,000 positions in all', () => {
  const { state, root, legal } = surveyFixture(WIDE_FEN);
  // Once with the whole cap spent by the pass, once with the pass stopped.
  for (const shouldStop of [undefined, () => true]) {
    const survey = new TacticalSurvey(DEFAULT_TRANSITION_CAP, shouldStop);
    survey.refutationMask(state, root, () => 0);
    assert.equal(survey.record({}).truncated, true);
    let spent = 0;
    let checked = 0;
    for (let index = legal.length - 1; ; index--) {
      const { cost, refuted } = edgeSurvey(state.game, legal[index]!);
      const passes = survey.passesReplacement(state, root, index);
      if (spent + cost > 3000) {
        assert.equal(passes, null, 'out of budget');
        break;
      }
      assert.equal(passes, !refuted);
      spent += cost;
      checked += 1;
    }
    assert.ok(checked >= 1, `${checked} replacements checked`);
    assert.equal(survey.passesReplacement(state, root, 0), true, 'an edge the pass checked costs nothing');
  }
});

test('TacticalSurvey: each refutationMask call polls afresh (no threshold left over from an earlier call)', () => {
  const { state, root, legal } = surveyFixture(WIDE_FEN);
  const first = legal.length - 1;
  const firstCost = edgeSurvey(state.game, legal[first]!).cost;
  let stop = false;
  const survey = new TacticalSurvey(DEFAULT_TRANSITION_CAP, () => stop);
  survey.refutationMask(state, root, () => first);
  const before = survey.record({}).candidateTransitions;
  assert.equal(before, DEFAULT_TRANSITION_CAP, 'a never-firing stop leaves only the cap');
  stop = true;
  survey.refutationMask(state, root, () => first);
  assert.equal(survey.record({}).candidateTransitions - before, firstCost);
});

test('a user stop also ends the survey after the chosen move (stoppable request)', async () => {
  const engine = new WorkerEngine({ clock: () => 0 });
  let calls = 0;
  const request: WorkerRequest = { id: 'st', fen: WIDE_FEN, sims: 1000, batch: 8, stoppable: true };
  const evaluator = biasedEvaluator(null, [], () => {
    calls += 1;
    if (calls === 3) engine.handleStop({ id: 'stop', type: 'stop', target: 'st' });
  });
  const reply = asOk(await engine.handleFast(request, evaluator));
  assert.equal(reply.stats.stopReason, 'stop');
  const game = gameOf(WIDE_FEN);
  const pass = reply.stats.tactical.candidateTransitions - legalOf(game).length;
  assert.equal(reply.stats.tactical.truncated, true);
  assert.equal(pass, edgeSurvey(game, reply.action).cost, 'only the chosen move may be surveyed after a stop');
});

test('a ponder search surveys only the move it would play (counted on the ponder hit)', async () => {
  const engine = new WorkerEngine({ clock: () => 0 });
  const first = asOk(await engine.handleFast({ id: 'p1', fen: WIDE_FEN, history: [], sims: 16, batch: 4 }, biasedEvaluator(null)));
  await engine.ponderingPromise();
  const predicted = first.predictedReply;
  assert.ok(predicted !== undefined, 'expected a predicted reply to ponder on');
  if (predicted === undefined) return;
  const game = gameOf(WIDE_FEN);
  game.play(first.action);
  game.play(predicted.action);
  const request: WorkerRequest = {
    id: 'p2',
    fen: boardToFen(game.board),
    history: [first.san, predicted.san],
    sims: 16,
    batch: 4,
  };
  const reply = asOk(await engine.handleFast(request, biasedEvaluator(null)));
  assert.equal(reply.stats.pondered, true, 'the second request must be a ponder hit');
  const tactical = reply.stats.tactical;
  assert.equal(tactical.rootWitness, null);
  assert.equal(tactical.overridden, null);
  const pass = tactical.candidateTransitions - legalOf(game).length;
  assert.equal(tactical.truncated, true);
  assert.equal(pass, edgeSurvey(game, reply.action).cost, 'a ponder search must survey only its pick chain');
});
