# Nonogram solver

A solver for make.fun's "Build the best nonogram solver" bounty
(`nonogram-solver-01-run-20261202`). It reads every puzzle in a set and
writes a grid satisfying every row and column clue, or its best partial
grid when the search budgets run out.

## Run

```
node main.ts
```

It reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths, as in
the kit's starter). One run answers all ten instances. No network, no
clock, no randomness from the environment: the run is deterministic, so
two executions on the same set produce byte-identical outputs.

## Method

`main.ts` (Node 22, erasable TypeScript only, no dependencies) solves
each puzzle in three phases, smallest grids first:

1. **Line solving + placement search.** Each line is solved exactly by
   dynamic programming (forward/backward feasibility over the block
   clues), propagated to a fixed point. Depth-first search then branches
   on the line with the fewest consistent placements, placing a whole
   line at a time, and falls back to branching on one cell of that line
   when it has very many placements.
2. **Probing search.** At each node, every unknown cell is tried both
   ways with line solving: a value that contradicts is ruled out, and
   cells both trials agree on are fixed. Depth-first search then
   branches on the most constrained cell. This cracks the 40–50 grids
   that phase 1 alone cannot finish.
3. **Alternating projections.** Each row and column is repeatedly
   replaced by its closest valid line (minimum-flip dynamic program),
   with random tie-breaking seeded from the puzzle itself and
   perturbation when the energy stalls. A lottery ticket for the 60–70
   grids; the best grid seen is kept.

Work is budgeted by counting line solves and search nodes, never by
wall time. When a puzzle's budgets run out, the most determined grid
seen is written out (unknown cells empty), so the instance stays
answered in the required format.

## Results (practice set, local machine)

| set | solved | score | wall |
| --- | --- | --- | --- |
| practice (kit) | 6 / 10 | 600,000 / 1,000,000 | ~8.5 s |
| fresh set 1 (generated) | 6 / 10 | 600,000 | ~7 s |
| fresh set 2 (generated) | 5 / 10 | 500,000 | ~11 s |

The 15–30 grids solve in milliseconds in phase 1; the 40–50 grids
solve in phases 1–2. The 60–70 grids are not reliably solved by any of
the three phases within the 60 s whole-set budget — the house baseline
(line-guess) scores 200,000 on the practice set, so 500,000–600,000 is
well above it.

## License

MIT. See `LICENSE`.
