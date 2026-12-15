// KOM-1355: the drop-mate defence together with the one-reply survey's
// limits (0.2.0, #3), with the reply's `topMoves`, and with gungijs's rule
// that capturing the Marshal is no escape from mate.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { fakeMovesLeft, fakeWdl } from '../src/fake_evaluator.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { generateRecords } from '../src/movegen.ts';
import type { WorkerReplyOk, WorkerRequest } from '../src/protocol.ts';
import { RepetitionRule } from '../src/repetition.ts';
import type { RulesProfile } from '../src/rules_config.ts';

// One play on a fresh engine whose policy prefers `order`, best first.
async function ask(order: readonly number[], req: Partial<WorkerRequest> & { fen: string }): Promise<WorkerReplyOk> {
  const policyLogits = new Float32Array(ACTION_SIZE);
  order.forEach((id, i) => {
    policyLogits[id] = 20 - i / 2;
  });
  const engine = new WorkerEngine({
    leafEvaluator: () => ({ policyLogits, wdl: fakeWdl(0), movesLeft: fakeMovesLeft(0) }),
  });
  engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  const reply = await engine.handleFast({ id: 'x', rules: 'ligungi', ...req }, engine.defaultBatchEvaluator());
  assert.ok(!('err' in reply), JSON.stringify(reply));
  return reply as WorkerReplyOk;
}

// Whether some reply to White's `action` wins for Black at once.
function losesAtOnce(fen: string, action: number, rules: RulesProfile = 'ligungi'): boolean {
  const game = new Game(boardFromFen(fen), RepetitionRule.FULL, 1, rules);
  game.play(action);
  return generateRecords(game.board, rules).some((rec) => {
    const child = game.clone();
    child.play(rec.id);
    return child.winState()[1] === 1;
  });
}

// White is under heavy threats here, and the policy ranks a run of moves that
// each allow a forced mate first. The node budget ends inside the run, and
// `maxMs: 0` ends the survey's sweep at once, so nothing has looked at 25087,
// which the next reply mates.
const THREATS =
  '1|f:d|2dw|s:i|2/2atmw|f:a|2/2|G:r|1|g:k|s1|j:r|1/c7j/4nM3/1W7/2J|F:J||F:I|A2|A:T|/1N3S2|R:D|/C2|S:K|5 ' +
  'W1N2R1D3/n2d2 w 3 - 31';
const ORDER = [33658, 33496, 33503, 33665, 33827, 34313, 34315, 33829, 33667, 33505, 25410, 25104, 25087];

test('a drop-mate replacement never loses at once', async () => {
  assert.equal(losesAtOnce(THREATS, 25087), true, 'the fixture: 25087 loses to one reply');
  for (const dropMateDefence of [false, true]) {
    const reply = await ask(ORDER, { fen: THREATS, sims: 1, maxMs: 0, config: { dropMateDefence } });
    assert.equal(losesAtOnce(THREATS, reply.action), false, `dropMateDefence ${dropMateDefence}: plays ${reply.action}`);
    // With the check on, it must still find the move that avoids the mate:
    // falling back to 33658 would mean the stopped survey had disabled it.
    assert.equal(reply.action, dropMateDefence ? 3372 : 33658, `dropMateDefence ${dropMateDefence}`);
  }
});

// Under gungijs, a reply that mates wins even when it leaves the replier's own
// Marshal in check. The engine must not play a "mate" that allows one.
test('gungijs: our own forced mate never loses to a mating reply', async () => {
  for (const [fen, falseMate] of [
    ['sf1c1|r:d|s1m/1|d:t|4gr1/2C2nWk1/6|n:w|G1/2|n:I|6/5M2S/T1|D:R|d|A:N|1A2/|F:D|2K1J3/2JR2F1i N2S1D2/j1f1d1a2 w 3 - 41', 14353],
    ['1a1a1fc2/r2|d:j||n:d|1r1i/s|j:n||k:g|1f3t/1J2w1mS1/M1n1w4/F4J3/2|F:A|3NTC/3W1RNK1/1W1|I:D:D|4R G1N1S1D2A1/s1d2 w 3 - 31', 33001],
  ] as const) {
    assert.equal(losesAtOnce(fen, falseMate, 'gungijs'), true, 'the fixture: the false mate loses to one reply');
    const reply = await ask([], { fen, rules: 'gungijs', sims: 16 });
    assert.notEqual(reply.action, falseMate);
    assert.equal(losesAtOnce(fen, reply.action, 'gungijs'), false, `plays ${reply.action}`);
  }
});

test('our own forced mate comes first in topMoves', async () => {
  const reply = await ask([], { fen: '7|G:D|M/7|G:D|1/8W/6|d:g|2/9/9/9/9/m8 -/d1 b 3 - 40', sims: 16, topN: 3 });
  assert.equal(reply.stats.tactical?.dropMateWitness, 34280);
  assert.equal(reply.action, 34280);
  assert.equal(reply.topMoves?.length, 3);
  assert.equal(reply.topMoves?.[0]?.action, 34280);
});
