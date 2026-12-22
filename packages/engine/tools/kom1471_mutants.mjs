#!/usr/bin/env node
// KOM-1471: shows that test/kom1471_root_tier.test.ts notices when the root
// own-mate tier is wrong. Each mutant below breaks one rule of the tier, in a
// copy of the package; the test must then fail in the cases named for it.
//
// Usage: node tools/kom1471_mutants.mjs   (about a minute per mutant)
//
// Prints `MUTANT <name> red|SURVIVED` for each and exits 0 when all are red.
// The copy is .kom1471-mut/ in the package; it is deleted at the end, and the
// real files are only read.

import { spawnSync } from 'node:child_process';
import { cpSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import process from 'node:process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const PACKAGE = fileURLToPath(new URL('..', import.meta.url));
const COPY = `${PACKAGE}.kom1471-mut/`;
const TEST = 'test/kom1471_root_tier.test.ts';

const TIER = 'src/search/root_tier.ts';
const CHECK = 'src/search/intree_mate.ts';
const SEARCH = 'src/search/search.ts';

// The two blocks MT4 swaps, as both search bodies have them.
const DROP_MATE_OWN = `    if (dropMate && !dropMateHook) {
      // D4: our own proven mate is played outright, like the 1-ply win.
      const own = dropMateOwn(state, DROP_MATE_OWN_NODE_BUDGET);
      timer?.lap('dropMateMs');
      if (own !== null) {
        return withInTreeMate(buildResult(tree, config, root, {
          action: own,
          playoutsUsed: 0,
          nodesAtEntry,
          evaluationsBefore,
          tactical: survey.record({ dropMate: { refuted: [], witness: own, skipped: null } }),
          deadlineHit: false,
        }, timer), tree, root, state);
      }
    }
  }
`;
const ROOT_TIER = `  // KOM-1471: the root own-mate tier, when the check has it on: a proven mate
  // of at most 5 plies that nothing above played is played outright too.
  if (tree.inTreeMate?.rootOwnMate === true) {
    const own = rootOwnMate(tree.inTreeMate, state, opts);
    timer?.lap('rootWinMs');
    if (own !== null) {
      return withInTreeMate(buildResult(tree, config, root, {
        action: own,
        playoutsUsed: 0,
        nodesAtEntry,
        evaluationsBefore,
        // The tier plays only with the survey on (its 'discovery' guard).
        tactical: survey!.record({ dropMate: dropMateIdle }),
        deadlineHit: false,
      }, timer), tree, root, state);
    }
  }
`;
// One body's hunk; `next` is what follows in that body alone.
const tierFirst = (next) => ({
  file: SEARCH,
  find: `${DROP_MATE_OWN}\n${ROOT_TIER}\n  let playoutsUsed = 0;\n${next}`,
  replace: `${ROOT_TIER}${DROP_MATE_OWN}\n  let playoutsUsed = 0;\n${next}`,
});

const T1 = 'T1: a 5-ply mate at the root is played before any playout (every body)';
const T1_TRAP = "T1: it plays the shortest line's first move, not another mating check (every body)";
const T1B = 'T1b: a mate dropMateOwn finds is still its move, and the tier does not run (every body)';
const T4_FIRST = 'T4 (a)-(c), (g), (i): draft, hook, rules, discovery and history skip the tier (every body)';
const T4_CAP = 'T4 (d): a 5-ply mate the ply cap could cut off is not played (every body)';
const T4_LENGTH =
  "T4 (e'), (h): the guards use the length found: a 3-ply mate reaches 6 squares and 3 turns (every body)";
const T6 = 'T6: a SAN names an action only when exactly one legal action has it';
const T9 = 'T9: a trap in the pre-check is counted, and the search plays its own move';

// Each hunk is one literal replacement, which must match `count` (default 1)
// times. `red` lists the tests that must fail.
export const MUTANTS = [
  {
    name: 'MT1 the ply-cap guard allows a mate that lands on the cap',
    red: [T4_CAP, T4_LENGTH],
    hunks: [{ file: TIER, find: '!(game.turns + plies < cap)', replace: '!(game.turns + plies <= cap)' }],
  },
  {
    name: 'MT2 the lowest-id check that mates within 5 is played, not the line\'s first move',
    red: [T1_TRAP],
    hunks: [
      {
        file: TIER,
        find: '    action = resolveTierAction(state, line[0]!);\n',
        replace: `    action = null;
    const moves = state.legalMask();
    for (let move = 0; move < moves.length && action === null; move++) {
      if (!moves[move]) continue;
      state.play(move);
      let mates = !state.isTerminal() && inCheck(game.board, game.board.turn, game.config);
      const replies = mates ? state.legalMask() : new Uint8Array(0);
      for (let reply = 0; reply < replies.length && mates; reply++) {
        if (!replies[reply]) continue;
        state.play(reply);
        try {
          mates = verifyOpponentMate(game.board.copy(), game.config, 4000, { maxPlies: 3, withLine: false }).verdict === 'MATE';
        } catch {
          mates = false;
        }
        state.undo();
      }
      state.undo();
      if (mates) action = move;
    }
`,
      },
    ],
  },
  {
    name: 'MT3 a SAN two actions share names the first of them',
    red: [T6],
    hunks: [{ file: TIER, find: '    if (found !== null) return null;\n', replace: '    if (found !== null) return found;\n' }],
  },
  {
    name: 'MT4 the tier runs before dropMateOwn',
    red: [T1B],
    hunks: [
      tierFirst('  if (root.width > 1) {\n    for (let i = 0; i < config.playouts; i++) {\n'),
      tierFirst('  let deadlineHit = false;\n'),
    ],
  },
  {
    name: 'MT5 the repetition guard always reaches 10 squares',
    red: [T4_LENGTH],
    hunks: [{ file: TIER, find: 'game.repeatedKeyWithin(2 * plies)', replace: 'game.repeatedKeyWithin(10)' }],
  },
  {
    name: 'MT6 no discovery guard',
    red: [T4_FIRST],
    hunks: [{ file: TIER, find: "  if (!opts.discovery) return 'discovery';\n", replace: '' }],
  },
  {
    name: 'MT7 no history guard',
    red: [T4_FIRST],
    hunks: [{ file: TIER, find: "  if (opts.inTreeMate?.historyPresent === false) return 'history';\n", replace: '' }],
  },
  {
    name: 'MT8 the 3-ply line search is skipped',
    red: [T1, T4_LENGTH],
    hunks: [
      {
        file: TIER,
        find: `  const three = verifyOpponentMate(board.copy(), config, budget3, { maxPlies: 3, withLine: true });
  run.stats.rootTierNodes += three.nodes;
  if (three.verdict === 'MATE' && three.line.length > 0) return three.line;
`,
        replace: '',
      },
    ],
  },
  {
    name: 'MT9 a solver failure in the pre-check is not counted',
    red: [T9],
    hunks: [{ file: CHECK, find: '    if (result.wasmFailure === true) this.stats.wasmFailures += 1;\n', replace: '' }],
  },
];

function applyHunks(mutant) {
  const texts = new Map();
  for (const { file, find, replace, count = 1 } of mutant.hunks) {
    const text = texts.get(file) ?? readFileSync(PACKAGE + file, 'utf8');
    const parts = text.split(find);
    if (parts.length - 1 !== count) {
      throw new Error(`${mutant.name}: a hunk matches ${parts.length - 1} times in ${file}, not ${count}`);
    }
    texts.set(file, parts.join(replace));
  }
  return texts;
}

function runTest() {
  const child = spawnSync(process.execPath, ['--test', '--test-reporter=tap', TEST], {
    cwd: COPY,
    encoding: 'utf8',
    maxBuffer: 1 << 28,
  });
  const failed = [];
  for (const line of child.stdout.split('\n')) {
    const match = /^\s*not ok \d+ - (.*)$/.exec(line);
    // The reporter escapes `#` and `\`; no test here has either in its name.
    if (match !== null) failed.push(match[1]);
  }
  return { status: child.status, failed };
}

// Runs every mutant in the copy; returns whether all are red.
export function runMutants(mutants, log) {
  rmSync(COPY, { recursive: true, force: true });
  try {
    mkdirSync(COPY);
    const configs = readdirSync(PACKAGE).filter((name) => /^tsconfig.*\.json$/.test(name));
    for (const name of ['src', 'test', 'tools', 'package.json', ...configs]) {
      cpSync(PACKAGE + name, COPY + name, { recursive: true });
    }
    // A red mutant means something only if the copy passes unchanged.
    const clean = runTest();
    if (clean.status !== 0) throw new Error(`the unchanged copy fails: ${clean.failed.join(' | ')}`);
    let allRed = true;
    for (const mutant of mutants) {
      const texts = applyHunks(mutant);
      for (const [file, text] of texts) writeFileSync(COPY + file, text);
      const { status, failed } = runTest();
      for (const file of texts.keys()) cpSync(PACKAGE + file, COPY + file);
      const red = status !== 0 && failed.length > 0 && mutant.red.every((name) => failed.includes(name));
      allRed &&= red;
      const cases = failed.filter((name) => !name.endsWith('.test.ts')).map((name) => name.split(':')[0]);
      log(`MUTANT ${mutant.name} ${red ? 'red' : 'SURVIVED'} [${cases.join('; ')}]`);
    }
    return allRed;
  } finally {
    rmSync(COPY, { recursive: true, force: true });
  }
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exit(runMutants(MUTANTS, console.log) ? 0 : 1);
}
