// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
// Written from scratch for this bounty: exact line solving by forward/backward
// dynamic programming over block placements, propagation to a fixed point over
// dirty rows/columns, then depth-first search branching on the first unknown
// cell of the line with the fewest remaining placements. Deterministic: no
// wall clock, no randomness; the search is bounded by a count of line solves,
// never by time, so two runs of the program produce identical output.
export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

const DEBUG = process.env.MF_DEBUG === '1';
export function debug(...args: unknown[]): void {
  if (DEBUG) console.error(...args);
}

export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

/** The clues of one solved line (FILLED runs). */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * Solver for one puzzle. Reuses scratch buffers across line solves so the
 * search does not churn the allocator.
 */
export class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  /** Work spent, counted in line solves; the only budget the search obeys. */
  work = 0;
  /** Search nodes visited (diagnostic). */
  nodes = 0;
  maxDepth = 0;
  /** Hard stop for this puzzle, in line solves. */
  budget: number;
  outOfBudget = false;

  // Scratch, sized for the longest line / most clues of this puzzle.
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private cnt: Int32Array;
  private fwdCnt: Float64Array;
  private bwdCnt: Float64Array;
  private fracA: Float64Array;
  private fracB: Float64Array;
  private emptyBefore: Int32Array;
  private filledBefore: Int32Array;
  private canEmpty: Uint8Array;
  private fillMark: Int32Array;
  private lineBuf: Int8Array;
  private lineOut: Int8Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.budget = budget;
    const L = Math.max(puzzle.width, puzzle.height);
    let kMax = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > kMax) kMax = c.length;
    this.fwd = new Uint8Array((kMax + 1) * (L + 1));
    this.bwd = new Uint8Array((kMax + 1) * (L + 2));
    this.cnt = new Int32Array((kMax + 1) * (L + 1));
    this.fwdCnt = new Float64Array((kMax + 1) * (L + 1));
    this.bwdCnt = new Float64Array((kMax + 1) * (L + 2));
    this.fracA = new Float64Array(L);
    this.fracB = new Float64Array(L);
    this.emptyBefore = new Int32Array(L + 1);
    this.filledBefore = new Int32Array(L + 1);
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
    this.lineBuf = new Int8Array(L);
    this.lineOut = new Int8Array(L);
  }

  /**
   * Solve one line exactly: `line` (UNKNOWN/FILLED/EMPTY) against `clue`.
   * Writes every cell all consistent placements agree on into `out` and
   * returns true, or returns false when no placement fits (contradiction).
   * `line` and `out` are views of this.lineBuf / this.lineOut.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }

    // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i). Boundary: no block
    // fits in zero cells, so fwd[j][0] = 0 for j >= 1 (set explicitly: the
    // scratch buffer is reused across lines of different lengths).
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    // bwd[j][i]: blocks j..k-1 fit inside cells [i, L). Boundary: a block
    // cannot fit past the end, so bwd[j][L] = 0 for j < k (explicit, see above).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L]! - filledBefore[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e]! - emptyBefore[i]! === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    // canEmpty[c]: some placement leaves cell c empty.
    // fillMark: difference array over the cells each feasible block start covers.
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    canEmpty.fill(0);
    fillMark.fill(0);
    for (let j = 0; j <= k; j++) {
      const fb = j * W1;
      const bb = j * W2;
      for (let c = 0; c < L; c++) {
        if (fwd[fb + c] === 1 && bwd[bb + c + 1] === 1) canEmpty[c] = 1;
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const fbase = j * W1;
      const bbase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len]! - emptyBefore[s]! !== 0) continue;
        const e = s + len;
        let ok: boolean;
        if (j === 0) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[fbase + s - 1] === 1;
        if (!ok) continue;
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[bbase + e + 1] === 1;
        if (!ok) continue;
        fillMark[s]!++;
        fillMark[e]!--;
      }
    }
    let running = 0;
    for (let c = 0; c < L; c++) {
      running += fillMark[c]!;
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      const f = running > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /**
   * Per-cell fill fractions of a line: for each cell, the share of the line's
   * placements (consistent with its known cells) that fill it, from counting
   * DPs forward and backward. `out` gets one fraction per cell (0..1).
   * Returns the total placement count (capped). Counts are capped at 1e15 so
   * they stay exact in a float64; only the ratios are used.
   */
  fillFractions(line: Int8Array, clue: number[], out: Float64Array): number {
    // Two DP passes: count as two line solves of work, so the budget bounds
    // the scoring cost as well as the solving cost.
    this.work += 2;
    if (this.work > this.budget) this.outOfBudget = true;
    const L = line.length;
    const k = clue.length;
    const CAP = 1e15;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwdCnt;
    const bwd = this.bwdCnt;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? fwd[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
          if (j === 1) n += fwd[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) n += fwd[prev + s - 1]!;
        }
        fwd[base + i] = n > CAP ? CAP : n;
      }
    }
    const total = fwd[k * W1 + L]!;
    if (total === 0) {
      out.fill(0);
      return 0;
    }
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L]! - filledBefore[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let n = line[i] !== FILLED ? bwd[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && emptyBefore[e]! - emptyBefore[i]! === 0) {
          if (j === k - 1) n += bwd[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) n += bwd[next + e + 1]!;
        }
        bwd[base + i] = n > CAP ? CAP : n;
      }
    }
    // fillWays[c] = sum over blocks j and starts s covering c of
    // prefixWays(j, s) * suffixWays(j, s + len).
    out.fill(0);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        let pre: number;
        if (j === 0) pre = fwd[s]!;
        else pre = s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1]! : 0;
        if (pre === 0) continue;
        const e = s + len;
        let suf: number;
        if (j === k - 1) suf = bwd[k * W2 + e]!;
        else suf = e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1]! : 0;
        if (suf === 0) continue;
        const w = pre * suf > CAP ? CAP : pre * suf;
        for (let c = s; c < e; c++) {
          const v = out[c]! + w;
          out[c] = v > CAP ? CAP : v;
        }
      }
    }
    for (let c = 0; c < L; c++) out[c] = out[c]! / total;
    return total;
  }
  /** Number of placements of `clue` on `line` consistent with its known cells, capped at `cap`. Counts as one line solve of work, like solveLine. */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    this.work++;
    if (this.work > this.budget) this.outOfBudget = true;
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const cnt = this.cnt;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) cnt[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? cnt[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
          if (j === 1) n += cnt[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[prev + s - 1]!;
        }
        cnt[base + i] = n > cap ? cap : n;
      }
    }
    return cnt[k * W1 + L]!;
  }

  /** Whether a fully known grid satisfies every clue. */
  verify(grid: Int8Array): boolean {
    const W = this.width;
    const H = this.height;
    const line = new Int8Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x]!;
      if (!sameClue(lineClue(line.subarray(0, W)), this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
      if (!sameClue(lineClue(line.subarray(0, H)), this.cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place), starting from
   * the dirty rows/columns given. Returns 'solved' | 'stuck' | 'contradiction'.
   * Counts each line solve against the budget; on exhaustion returns 'stuck'
   * and sets outOfBudget.
   */
  propagate(
    grid: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
  ): 'solved' | 'stuck' | 'contradiction' {
    const W = this.width;
    const H = this.height;
    const lineBuf = this.lineBuf;
    const lineOut = this.lineOut;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          lineBuf[x] = grid[y * W + x]!;
          if (lineBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(lineBuf.subarray(0, W), this.rows[y]!, lineOut.subarray(0, W))) {
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (lineOut[x] !== lineBuf[x]) {
            grid[y * W + x] = lineOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          lineBuf[y] = grid[y * W + x]!;
          if (lineBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(lineBuf.subarray(0, H), this.cols[x]!, lineOut.subarray(0, H))) {
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (lineOut[y] !== lineBuf[y]) {
            grid[y * W + x] = lineOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  /**
   * All placements of `clue` on `line` consistent with its known cells, as
   * full FILLED/EMPTY rows, or null when there are more than `cap` of them.
   * Enumeration is a plain recursion over block starts, pruned by the known
   * cells; order is by increasing start, so it is deterministic.
   */
  enumeratePlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const out: Int8Array[] = [];
    const cur = new Int8Array(L);
    let aborted = false;
    const rec = (j: number, start: number): void => {
      if (aborted) return;
      if (out.length >= cap) {
        aborted = true;
        return;
      }
      if (j === k) {
        // Tail after the last block must hold no filled cell. `start` can
        // pass L when the last block ends exactly at the line's end.
        const from = start > L ? L : start;
        if (filledBefore[L]! - filledBefore[from]! > 0) return;
        for (let i = start; i < L; i++) cur[i] = EMPTY;
        out.push(cur.slice());
        return;
      }
      const len = clue[j]!;
      for (let s = start; s + len <= L; s++) {
        // Gap [start, s) must hold no filled cell; it only grows with s.
        if (filledBefore[s]! - filledBefore[start]! > 0) break;
        // The block's own cells must hold no empty cell.
        if (emptyBefore[s + len]! - emptyBefore[s]! > 0) continue;
        // The separator cell after the block must be empty-able; the next
        // block's gap check covers it, but the last block has no next block.
        if (s + len < L && line[s + len] === FILLED) continue;
        for (let i = start; i < s; i++) cur[i] = EMPTY;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        if (s + len < L) cur[s + len] = EMPTY;
        rec(j + 1, s + len + 1);
        if (aborted) return;
      }
    };
    rec(0, 0);
    return aborted ? null : out;
  }

  /**
   * The row/column with the fewest placements (2..cap), with its placements
   * enumerated, or null when every line with unknowns has more than `cap`
   * placements (or none has unknowns). `cells` are the line's grid indices.
   */
  placementBranch(grid: Int8Array, cap: number): { cells: number[]; placements: Int8Array[]; isRow: boolean; index: number } | null {
    const W = this.width;
    const H = this.height;
    const line = new Int8Array(Math.max(W, H));
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIndex = -1;
    // Counting placements costs a DP per line, so only lines with few
    // unknowns are considered: a line with many unknowns has far more than
    // `cap` placements anyway, and can never be the branch line.
    const MAX_UNKNOWN = 30;
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        line[x] = grid[y * W + x]!;
        if (line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0 || unknown > MAX_UNKNOWN) continue;
      const n = this.countPlacements(line.subarray(0, W), this.rows[y]!, cap);
      if (n >= 2 && n < bestCount) {
        bestCount = n;
        bestIsRow = true;
        bestIndex = y;
        if (n === 2) break;
      }
    }
    for (let x = 0; x < W && bestCount > 2; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        line[y] = grid[y * W + x]!;
        if (line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0 || unknown > MAX_UNKNOWN) continue;
      const n = this.countPlacements(line.subarray(0, H), this.cols[x]!, cap);
      if (n >= 2 && n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestIndex = x;
      }
    }
    if (bestIndex < 0 || bestCount >= cap) return null;
    const cells: number[] = [];
    if (bestIsRow) {
      for (let x = 0; x < W; x++) {
        line[x] = grid[bestIndex * W + x]!;
        cells.push(bestIndex * W + x);
      }
      const placements = this.enumeratePlacements(line.subarray(0, W), this.rows[bestIndex]!, cap);
      if (!placements) return null;
      return { cells, placements, isRow: true, index: bestIndex };
    }
    for (let y = 0; y < H; y++) {
      line[y] = grid[y * W + bestIndex]!;
      cells.push(y * W + bestIndex);
    }
    const placements = this.enumeratePlacements(line.subarray(0, H), this.cols[bestIndex]!, cap);
    if (!placements) return null;
    return { cells, placements, isRow: false, index: bestIndex };
  }

  /** First unknown cell of the row/column with the fewest unknown cells. */
  branchCell(grid: Int8Array): number {
    const W = this.width;
    const H = this.height;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Probing on `grid` (changed in place): line solving, then every unknown
   * cell tried both ways. A value that contradicts is ruled out (the other
   * trial's whole grid is adopted, since all its deductions follow from the
   * forced value); the cells both trials agree on are set. Repeats until a
   * full pass moves nothing. Returns 'solved' | 'stuck' | 'contradiction'.
   */
  probe(grid: Int8Array): 'solved' | 'stuck' | 'contradiction' {
    const W = this.width;
    const H = this.height;
    const status = this.propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (status !== 'stuck') return status;
    const trial = (cell: number, value: number): { grid: Int8Array; status: 'solved' | 'stuck' | 'contradiction' } => {
      const g = grid.slice();
      g[cell] = value;
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      rd[((cell / W) | 0)] = 1;
      cd[cell % W] = 1;
      return { grid: g, status: this.propagate(g, rd, cd) };
    };
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.outOfBudget) return 'stuck';
        if (grid[cell] !== UNKNOWN) continue;
        const a = trial(cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = trial(cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const st = this.propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /**
   * Depth-first search. `grid` is changed in place on success; on failure it
   * keeps whatever propagation settled (callers use a copy per branch).
   * `rowDirty` / `colDirty` say which lines the last assignment may affect.
   */
  search(
    grid: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
    depth: number,
  ): boolean {
    if (this.outOfBudget) return false;
    if (depth > 4000) return false;
    const W = this.width;
    const H = this.height;
    // Loop so that forced moves (a probed value, or cells both trials agree
    // on) re-enter propagation at this depth without growing the call stack.
    let rd = rowDirty;
    let cd = colDirty;
    for (;;) {
      this.nodes++;
      if (depth > this.maxDepth) this.maxDepth = depth;
      const status = this.propagate(grid, rd, cd);
      if (status === 'solved') return true;
      if (status === 'contradiction' || this.outOfBudget) return false;
      // Branch on a whole line when one has few placements left: fixing the
      // line fixes dozens of cells at once and propagates far harder than a
      // single cell guess. Fall back to a single cell when no line qualifies.
      const pb = this.placementBranch(grid, 64);
      if (pb) {
        // Order the placements by how likely they are under this line's own
        // fill fractions (cheap: one counting pass): a placement that agrees
        // with the line's majority pattern is tried first.
        const lineLen = pb.isRow ? W : H;
        for (let i = 0; i < lineLen; i++) this.lineBuf[i] = grid[pb.cells[i]!]!;
        this.fillFractions(
          this.lineBuf.subarray(0, lineLen),
          pb.isRow ? this.rows[pb.index]! : this.cols[pb.index]!,
          this.fracA,
        );
        const ordered = pb.placements
          .map((pl) => {
            let sc = 0;
            for (let i = 0; i < lineLen; i++) {
              const f = Math.min(0.999999999, Math.max(1e-9, this.fracA[i]!));
              sc += pl[i] === FILLED ? Math.log(f) : Math.log(1 - f);
            }
            return { pl, sc };
          })
          .sort((a, b) => b.sc - a.sc)
          .map((e) => e.pl);
        for (const placement of ordered) {
          const trial = grid.slice();
          for (let i = 0; i < pb.cells.length; i++) trial[pb.cells[i]!] = placement[i]!;
          const rd2 = new Uint8Array(H);
          const cd2 = new Uint8Array(W);
          if (pb.isRow) {
            rd2[pb.index] = 1;
            cd2.fill(1);
          } else {
            cd2[pb.index] = 1;
            rd2.fill(1);
          }
          if (this.search(trial, rd2, cd2, depth + 1)) {
            grid.set(trial);
            return true;
          }
          if (this.outOfBudget) return false;
        }
        return false;
      }
      const cell = this.branchCell(grid);
      if (cell < 0) return false;
      // Probe the branch cell before guessing it: try both values with
      // propagation. A side that contradicts forces the other value outright
      // (no subtree is explored for it); the cells both trials agree on are
      // set as well. Only when neither side contradicts do we branch, on the
      // trial grids themselves (they already carry their propagation).
      const cy = (cell / W) | 0;
      const cx = cell % W;
      const tryCell = (value: number): { grid: Int8Array; status: 'solved' | 'stuck' | 'contradiction' } => {
        const g = grid.slice();
        g[cell] = value;
        const rd2 = new Uint8Array(H);
        const cd2 = new Uint8Array(W);
        rd2[cy] = 1;
        cd2[cx] = 1;
        return { grid: g, status: this.propagate(g, rd2, cd2) };
      };
      const a = tryCell(FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return true;
      }
      const b = tryCell(EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return true;
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return false;
      if (a.status === 'contradiction' || b.status === 'contradiction') {
        grid.set(a.status === 'contradiction' ? b.grid : a.grid);
        rd = new Uint8Array(H).fill(1);
        cd = new Uint8Array(W).fill(1);
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        rd = new Uint8Array(H).fill(1);
        cd = new Uint8Array(W).fill(1);
        continue;
      }
      // Try the majority value first: the cell's fill fraction in its row and
      // in its column, averaged, estimates how likely FILLED is.
      for (let xx = 0; xx < W; xx++) this.lineBuf[xx] = grid[cy * W + xx]!;
      this.fillFractions(this.lineBuf.subarray(0, W), this.rows[cy]!, this.fracA);
      const rowF = this.fracA[cx]!;
      for (let yy = 0; yy < H; yy++) this.lineBuf[yy] = grid[yy * W + cx]!;
      this.fillFractions(this.lineBuf.subarray(0, H), this.cols[cx]!, this.fracB);
      const frac = (rowF + this.fracB[cy]!) / 2;
      const first = frac >= 0.5 ? a : b;
      const second = frac >= 0.5 ? b : a;
      for (const t of [first, second]) {
        const rd2 = new Uint8Array(H);
        const cd2 = new Uint8Array(W);
        rd2[cy] = 1;
        cd2[cx] = 1;
        if (this.search(t.grid, rd2, cd2, depth + 1)) {
          grid.set(t.grid);
          return true;
        }
        if (this.outOfBudget) return false;
      }
      return false;
    }
  }

  /** Solve the puzzle; returns a grid (UNKNOWN cells stay unknown). */
  solve(): Int8Array {
    const grid = new Int8Array(this.width * this.height);
    // Line solving first (cheap). Full probing pays off on small and medium
    // puzzles, where it settles most cells; on the big ones it leaves ~all
    // cells unknown and costs more than it saves, so it is skipped there.
    const first = this.propagate(
      grid,
      new Uint8Array(this.height).fill(1),
      new Uint8Array(this.width).fill(1),
    );
    let ok = first === 'solved';
    let probed: 'solved' | 'stuck' | 'contradiction' = first;
    if (!ok && first === 'stuck' && !this.outOfBudget && grid.length <= 2500) {
      probed = this.probe(grid);
      debug(`probe=${probed} work=${this.work} outOfBudget=${this.outOfBudget}`);
      ok = probed === 'solved';
    }
    if (!ok && probed === 'stuck' && !this.outOfBudget) {
      ok = this.search(
        grid,
        new Uint8Array(this.height).fill(1),
        new Uint8Array(this.width).fill(1),
        0,
      );
    }
    debug(`solved=${ok} work=${this.work} nodes=${this.nodes} maxDepth=${this.maxDepth} outOfBudget=${this.outOfBudget}`);
    return grid;
  }
}

