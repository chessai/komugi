// Ports src/komugi/search/match/bias.py: design §A2's subtree-value-bias
// table, key -> (err_sum, weight_sum, gen) (docs/design/clientside-engine-port.md
// section 2.6).

export const WDL = 3;

export type BiasEntry = {
  errSum: Float64Array;
  weightSum: number;
  gen: number;
  // Copy-on-write bookkeeping (not in bias.py): the token of the one table
  // that may write this entry in place. Entries made elsewhere leave it out.
  owner?: number;
};

let nextToken = 1;

// SubtreeValueBias (bias.py:120-307). `entries` is public, not hidden behind
// an accessor: this port has no private-field convention elsewhere (Board's
// fields are all public too), and tests reconstructing a table from a
// recorded fixture (which has no equivalent of a from-scratch `update` replay)
// need to seed entries directly.
//
// Copy-on-write (not in bias.py): `share()` returns a snapshot Map that shares
// every entry object, and `adopt()` installs one. Each call gives the table a
// new token, so an entry it did not create or copy since then is copied on
// its first write (`writable`). A snapshot therefore costs one Map copy, not
// a copy of every entry, and no write on either side reaches the other. The
// snapshot Map itself must never be written; `adopt` copies it.
//
// Recency (not in bias.py): `update` moves its key to the end of `entries`,
// so the Map's order is creation order for never-updated entries and
// last-update order for the rest; `share`/`adopt` keep it. Only
// `evictToCap` reads it.
export class SubtreeValueBias {
  freeProp: number;
  weightFloor: number;
  entries: Map<number, BiasEntry>;
  private token = nextToken++;

  constructor(opts: { freeProp: number; weightFloor: number }) {
    this.freeProp = opts.freeProp;
    this.weightFloor = opts.weightFloor;
    this.entries = new Map();
  }

  keys(): number[] {
    return Array.from(this.entries.keys()).sort((a, b) => a - b);
  }

  entry(key: number): BiasEntry | undefined {
    return this.entries.get(key);
  }

  share(): Map<number, BiasEntry> {
    const snapshot = new Map(this.entries);
    this.token = nextToken++;
    return snapshot;
  }

  adopt(snapshot: Map<number, BiasEntry>): void {
    this.entries = new Map(snapshot);
    this.token = nextToken++;
  }

  private insert(key: number): BiasEntry {
    const stored: BiasEntry = { errSum: new Float64Array(WDL), weightSum: 0.0, gen: 0, owner: this.token };
    this.entries.set(key, stored);
    return stored;
  }

  private writable(key: number, stored: BiasEntry): BiasEntry {
    if (stored.owner === this.token) return stored;
    const copy: BiasEntry = {
      errSum: Float64Array.from(stored.errSum),
      weightSum: stored.weightSum,
      gen: stored.gen,
      owner: this.token,
    };
    this.entries.set(key, copy);
    return copy;
  }

  generation(key: number): number {
    return (this.entries.get(key) ?? this.insert(key)).gen;
  }

  // read (bias.py:174-190): the mean WDL error under `key`, or zeros below
  // weightFloor. This is the only place weightFloor is applied; storage
  // keeps a legitimately small positive weight_sum verbatim.
  read(key: number): Float64Array {
    const stored = this.entries.get(key);
    if (stored === undefined || stored.weightSum < this.weightFloor) {
      return new Float64Array(WDL);
    }
    const out = new Float64Array(WDL);
    for (let i = 0; i < WDL; i++) out[i] = stored.errSum[i]! / stored.weightSum;
    return out;
  }

  // update (bias.py:192-278): replace one node's contribution to `key`,
  // scaling the removal by free_prop ** (entry.gen - node.gen) so a removal
  // never takes out mass the entry has since decayed past (design §A2).
  update(opts: {
    key: number;
    contribution: Float64Array;
    weight: number;
    gen: number;
    delta: Float64Array;
    newWeight: number;
  }): { contribution: Float64Array; weight: number; gen: number } {
    const { key, contribution, weight, gen, delta, newWeight } = opts;
    for (let i = 0; i < WDL; i++) {
      if (!Number.isFinite(delta[i])) {
        throw new Error(
          `a non-finite subtree-value-bias update for key ${key}: delta=${Array.from(delta)}, ` +
            `new_weight=${newWeight}`,
        );
      }
    }
    if (!Number.isFinite(newWeight)) {
      throw new Error(`a non-finite subtree-value-bias update for key ${key}: new_weight=${newWeight}`);
    }
    const existing = this.entries.get(key);
    let stored: BiasEntry;
    if (existing === undefined) {
      stored = this.insert(key);
    } else {
      stored = this.writable(key, existing);
      // Last-update order: move the key to the end.
      this.entries.delete(key);
      this.entries.set(key, stored);
    }

    const scale = Math.pow(this.freeProp, stored.gen - gen);
    for (let i = 0; i < WDL; i++) stored.errSum[i]! -= scale * contribution[i]!;
    stored.weightSum -= scale * weight;
    for (let i = 0; i < WDL; i++) stored.errSum[i]! *= this.freeProp;
    stored.weightSum *= this.freeProp;
    stored.gen += 1;

    if (stored.weightSum < -1e-9) {
      throw new Error(
        `subtree-value-bias entry ${key} reached weight_sum=${stored.weightSum} after removing a ` +
          `contribution written at generation ${gen} from an entry now at generation ${stored.gen}`,
      );
    }
    if (stored.weightSum < 0.0) stored.weightSum = 0.0;

    const newContribution = new Float64Array(WDL);
    for (let i = 0; i < WDL; i++) newContribution[i] = newWeight * delta[i]!;
    for (let i = 0; i < WDL; i++) stored.errSum[i]! += newContribution[i]!;
    stored.weightSum += newWeight;
    return { contribution: newContribution, weight: newWeight, gen: stored.gen };
  }

  // decay_all (bias.py:280-299): design §A4's rehome decay, applied to every
  // entry including ones with no live node.
  decayAll(): void {
    for (const [key, existing] of this.entries) {
      const stored = this.writable(key, existing);
      for (let i = 0; i < WDL; i++) stored.errSum[i]! *= this.freeProp;
      stored.weightSum *= this.freeProp;
      stored.gen += 1;
    }
  }

  clear(): void {
    this.entries.clear();
  }

  // Not in bias.py: drops entries until at most `max` remain and returns how
  // many went: first never-updated (gen-0) entries, oldest first, then the
  // entries whose last update is oldest, whatever their update count. A
  // gen-0 entry has zero weight and error, so `read`, `generation` and
  // `update` treat its key exactly as a missing one and dropping it changes
  // nothing. Recency over count past that: each update scales an entry's sum
  // by freeProp (0.8), so after ten updates it already holds about 90% of the
  // weight it can ever reach, while an entry not written for a long time
  // covers move pairs the game has left. Call only between searches: a node holding a contribution to a
  // dropped gen>0 entry would remove it from a fresh one.
  evictToCap(max: number): number {
    const excess = this.entries.size - max;
    if (excess <= 0) return 0;
    let left = excess;
    for (const [key, stored] of this.entries) {
      if (left === 0) break;
      if (stored.gen === 0) {
        this.entries.delete(key);
        left -= 1;
      }
    }
    for (const key of this.entries.keys()) {
      if (left === 0) break;
      this.entries.delete(key);
      left -= 1;
    }
    return excess;
  }

  get size(): number {
    return this.entries.size;
  }
}
