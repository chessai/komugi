// A SAN history that reaches the 512-ply cap from `game`'s position, played
// on `game`: each ply, the first enumerated move that does not end the game
// (the 512th may end it; the cap does anyway). Shared by the turn_cap tests.

import type { Game } from '../../src/game.ts';
import { sanRecords } from '../../src/san.ts';

export function historyToPly512(game: Game): string[] {
  const history: string[] = [];
  for (let ply = 0; ply < 512; ply++) {
    const pick = sanRecords(game.board).find(({ id }) => {
      game.play(id);
      const over = ply < 511 && game.winState().some((x) => x !== 0);
      game.undo();
      return !over;
    });
    if (pick === undefined) throw new Error(`no move keeps the game going at ply ${ply}`);
    history.push(pick.san);
    game.play(pick.id);
  }
  return history;
}
