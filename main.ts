import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Solver, readPuzzle, FILLED, debug } from './solver.ts';
import type { Puzzle } from './solver.ts';

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget, in line solves, shared across the whole set: the search never
// reads the clock, so the budget is what keeps the run inside the 60 s wall
// and deterministic. Per-puzzle budgets are fixed by tier, so the small and
// medium puzzles always get the headroom they need and the big ones share
// what is left. Calibrated on the practice set: 800,000 work is ~20 s here,
// leaving room for a slower grading machine inside the 60 s wall.
const TOTAL_BUDGET = 800000;
const puzzles: { id: string; puzzle: Puzzle }[] = [];
for (const id of readdirSync(I).sort()) {
  puzzles.push({ id, puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) });
}
const small = puzzles.filter((p) => p.puzzle.width * p.puzzle.height <= 800).length;
const medium = puzzles.filter((p) => {
  const c = p.puzzle.width * p.puzzle.height;
  return c > 800 && c <= 2500;
}).length;
const big = puzzles.length - small - medium;
const bigShare = Math.max(
  0,
  Math.floor((TOTAL_BUDGET - small * 40000 - medium * 150000) / Math.max(1, big)),
);
let remaining = TOTAL_BUDGET;
for (const { id, puzzle } of puzzles) {
  const cells = puzzle.width * puzzle.height;
  // A puzzle's budget by tier; leftovers roll to later ones, and a puzzle
  // keeps at least a line-solving pass even if the budget is nearly spent.
  const tier = cells <= 800 ? 40000 : cells <= 2500 ? 150000 : bigShare;
  const budget = Math.max(0, Math.min(tier, remaining));
  const solver = new Solver(puzzle, budget);
  const grid = solver.solve();
  remaining -= solver.work;
  debug(`${id} ${puzzle.width}x${puzzle.height} work=${solver.work} budget=${budget} remaining=${remaining}`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
debug(`total remaining budget=${remaining}`);
