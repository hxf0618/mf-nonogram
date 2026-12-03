# Nonogram Solver — make.fun bounty entry

A nonogram (paint-by-numbers) solver written from scratch in TypeScript
(Node 22, no dependencies), built for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty
(`nonogram-solver-01-run-20261202`, $150 in USDC).

## How it works

`main.ts` (the entrypoint, run as `node /bot/main.ts`) reads every instance
under `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row). `solver.ts` holds the solver:

- **Exact line solving** by forward/backward dynamic programming over block
  placements: for each row/column, every cell all consistent placements agree
  on is settled; a line with no consistent placement is a contradiction.
- **Propagation** to a fixed point over dirty rows/columns.
- **Probing** (small/medium puzzles): every unknown cell tried both ways; a
  value that contradicts is ruled out, and cells both trials agree on are set.
- **Depth-first search**: branches on a whole line when one has few placements
  left (ordered by the line's own fill fractions), otherwise on a single cell
  — probed first, then tried in fill-fraction majority order.
- **Deterministic, clock-free budgeting**: the search is bounded by a count of
  line solves (800,000 across the set, split by puzzle tier), never by wall
  time, so two runs produce byte-identical output. No randomness, no network,
  no environment reads that affect the result.

## Local results (practice set, kit's `grade-local --driver process`)

- **Score 600,000** (6 of 10 instances solved: i001–i006; i007–i010 unsolved)
- All 10 instances answered in the stated format; both executions 11.5 s /
  11.7 s of the 60 s wall budget, reproduced byte for byte.
- The house baseline (line-guess 1.0.0) scores 200,000 on the same set.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`MF_DEBUG=1` prints per-puzzle work counts to stderr. The kit's local grader:

```sh
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot . --driver process
```

## License

MIT (see `LICENSE`).
