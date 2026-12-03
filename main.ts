// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Three phases, all exact except the last, run in order per puzzle until
// one finds a grid satisfying every clue:
//
//   1. Line solving by dynamic programming (forward/backward feasibility
//      over the block clues), propagated to a fixed point, then depth-first
//      search branching on the line with the fewest consistent placements
//      (a whole line at a time), falling back to one cell of that line.
//   2. Probing search: at each node, every unknown cell is tried both
//      ways with line solving; a value that contradicts is ruled out, and
//      cells both trials agree on are fixed. Then depth-first search on
//      the most constrained cell. This is what cracks the 40-50 grids
//      that phase 1 alone cannot finish.
//   3. Alternating projections (a deterministic local search): each row
//      and column is repeatedly replaced by its closest valid line, with
//      random tie-breaking from a seed derived from the puzzle itself and
//      perturbation when the energy stalls. A lottery ticket for the
//      60-70 grids; the best grid seen is kept.
//
// Deterministic by construction: no clock, no Math.random, no environment
// input other than the puzzle files. Work is budgeted by counting line
// solves and search nodes, never by wall time, so two runs on the same
// set agree byte for byte. When a puzzle's budgets run out, the most
// determined grid seen is written out (unknown cells empty) so the
// instance stays answered in the required format.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one line of
//   block lengths per row, then one per column; an empty line's clue is 0)
// Output: /output/<id>/solution.txt (one line per row, '#' filled, '.'
//   empty). Paths come from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR,
//   defaulting to /input and /output.
import { createHash } from 'node:crypto';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// How many placements a line may have before phase 1 stops branching on
// whole lines and branches on one cell of it instead.
const PLACEMENT_CAP = 64;

// Line solves (phase 1) allowed per puzzle, by grid area. Phase 1's
// nodes each cost a full propagation, so this is counted in line solves
// like everything else; large grids get only a short look.
function phase1Budget(area: number): number {
  if (area <= 900) return 10000;
  if (area <= 2500) return 40000;
  return 5000;
}

// Line solves (phase 2) allowed per puzzle, by grid area. The whole set
// is 10 puzzles in a 60 s wall budget on 1 CPU; these caps keep a set
// far inside it while giving the mid-size grids room to search.
function probeBudget(area: number): number {
  if (area <= 900) return 30000;
  if (area <= 2500) return 120000;
  return 10000;
}

// Alternating-projection sweeps (phase 3) allowed per puzzle, by area.
function sweepBudget(area: number): number {
  if (area <= 900) return 100;
  if (area <= 2500) return 200;
  return 200;
}

function parsePuzzle(text: string): { width: number; height: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const first = lines[0].trim().split(/\s+/);
  const width = Number(first[0]);
  const height = Number(first[1]);
  const clue = (line: string): number[] => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// One line solved exactly: every placement of the blocks consistent with
// the line's known cells is considered; cells every placement agrees on
// are written to `out`. Returns false when no placement fits.
function solveLine(line: Uint8Array, clue: number[], out: Uint8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j][i]: blocks 0..j-1 fit in [0, i). bwd[j][i]: blocks j..k-1 fit in [i, L).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  // A cell may be empty when some split of the blocks leaves it uncovered;
  // it must be filled when every placement covers it (difference array
  // over the feasible block starts).
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const mustFill = run > 0;
    const mayEmpty = canEmpty[c] === 1;
    if (!mustFill && !mayEmpty) return false;
    out[c] = mustFill && mayEmpty ? UNKNOWN : mustFill ? FILLED : EMPTY;
  }
  return true;
}

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

// Line solving to a fixed point on `grid` (changed in place), starting
// from the dirty lines given (all of them when seedRow is negative).
// Returns 1 solved, 0 stuck, 2 contradiction. `work` counts line solves.
function propagate(p: Puzzle, grid: Uint8Array, work: { n: number }, seedRow: number, seedCol: number, workBudget: number): number {
  const W = p.width;
  const H = p.height;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRow < 0) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  }
  const rowBuf = new Uint8Array(W);
  const rowOut = new Uint8Array(W);
  const colBuf = new Uint8Array(H);
  const colOut = new Uint8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (work.n >= workBudget) {
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
        return 1;
      }
      work.n++;
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 2;
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (work.n >= workBudget) {
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
        return 1;
      }
      work.n++;
      if (!solveLine(colBuf, p.cols[x], colOut)) return 2;
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
  return verifyGrid(p, grid) ? 1 : 2;
}

// Whether a full grid satisfies every clue.
function verifyGrid(p: Puzzle, grid: Uint8Array): boolean {
  const W = p.width;
  const H = p.height;
  const lineOk = (get: (i: number) => number, len: number, clue: number[]): boolean => {
    let bi = 0;
    let run = 0;
    for (let i = 0; i < len; i++) {
      if (get(i) === FILLED) {
        run++;
      } else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  };
  for (let y = 0; y < H; y++) {
    if (!lineOk((x) => grid[y * W + x], W, p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!lineOk((y) => grid[y * W + x], H, p.cols[x])) return false;
  }
  return true;
}

function countUnknown(grid: Uint8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Number of placements of `clue` consistent with `line`, capped at cap+1.
function countPlacements(line: Uint8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const cnt = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (cnt[j * W1 + i - 1] > 0 && line[i - 1] !== FILLED) v += cnt[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[(j - 1) * W1 + s - 1];
      }
      cnt[j * W1 + i] = v > cap ? cap + 1 : v;
    }
  }
  return Math.min(cnt[k * W1 + L], cap + 1);
}

// Every placement of `clue` consistent with `line` (at most `cap` of
// them, in left-to-right order), each as a Uint8Array of FILLED/EMPTY.
function enumeratePlacements(line: Uint8Array, clue: number[], cap: number): Uint8Array[] {
  const L = line.length;
  const k = clue.length;
  const out: Uint8Array[] = [];
  const cur = new Uint8Array(L).fill(EMPTY);
  const rec = (j: number, pos: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      let blocked = false;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { blocked = true; break; }
      if (blocked) break;
      let fits = true;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { fits = false; break; }
      if (!fits) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---- Phase 1: placement-branching depth-first search ----

function searchPlacements(p: Puzzle, grid: Uint8Array, work: { n: number }, workBudget: number, best: { grid: Uint8Array; unknown: number }): boolean {
  if (work.n >= workBudget) return false;
  const status = propagate(p, grid, work, -1, -1, workBudget);
  if (status === 2) return false;
  if (status === 1) return true;
  if (work.n >= workBudget) return false;
  const unknown = countUnknown(grid);
  if (unknown < best.unknown) { best.unknown = unknown; best.grid.set(grid); }
  const W = p.width;
  const H = p.height;
  // Pick the line with the fewest consistent placements; ties go to the
  // line with fewer unknown cells. (Counts are capped, so a line whose
  // true count is over the cap still counts as the cap plus one.)
  let bestCount = Infinity;
  let bestUnknown = Infinity;
  let bestIsRow = true;
  let bestIndex = -1;
  const lineBuf = new Uint8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    let hasUnknown = false;
    let nUnknown = 0;
    for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]; if (lineBuf[x] === UNKNOWN) { hasUnknown = true; nUnknown++; } }
    if (!hasUnknown) continue;
    const c = countPlacements(lineBuf.subarray(0, W), p.rows[y], PLACEMENT_CAP);
    if (c < bestCount || (c === bestCount && nUnknown < bestUnknown)) {
      bestCount = c; bestUnknown = nUnknown; bestIsRow = true; bestIndex = y;
      if (c <= 2 && nUnknown <= 2) break;
    }
  }
  if (bestCount > 2) {
    for (let x = 0; x < W; x++) {
      let hasUnknown = false;
      let nUnknown = 0;
      for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === UNKNOWN) { hasUnknown = true; nUnknown++; } }
      if (!hasUnknown) continue;
      const c = countPlacements(lineBuf.subarray(0, H), p.cols[x], PLACEMENT_CAP);
      if (c < bestCount || (c === bestCount && nUnknown < bestUnknown)) {
        bestCount = c; bestUnknown = nUnknown; bestIsRow = false; bestIndex = x;
        if (c <= 2 && nUnknown <= 2) break;
      }
    }
  }
  if (bestIndex < 0) return false;
  if (bestCount <= PLACEMENT_CAP) {
    let line: Uint8Array;
    let clue: number[];
    if (bestIsRow) {
      line = grid.slice(bestIndex * W, (bestIndex + 1) * W);
      clue = p.rows[bestIndex];
    } else {
      line = new Uint8Array(H);
      for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIndex];
      clue = p.cols[bestIndex];
    }
    const placements = enumeratePlacements(line, clue, PLACEMENT_CAP);
    if (placements.length === 0) return false;
    for (const pl of placements) {
      const child = grid.slice();
      if (bestIsRow) {
        for (let x = 0; x < W; x++) child[bestIndex * W + x] = pl[x];
      } else {
        for (let y = 0; y < H; y++) child[y * W + bestIndex] = pl[y];
      }
      if (searchPlacements(p, child, work, workBudget, best)) { grid.set(child); return true; }
      if (work.n >= workBudget) return false;
    }
    return false;
  }
  // Too many placements: branch on the first unknown cell of that line.
  let cell = -1;
  if (bestIsRow) {
    for (let x = 0; x < W; x++) if (grid[bestIndex * W + x] === UNKNOWN) { cell = bestIndex * W + x; break; }
  } else {
    for (let y = 0; y < H; y++) if (grid[y * W + bestIndex] === UNKNOWN) { cell = y * W + bestIndex; break; }
  }
  if (cell < 0) return false;
  for (const v of [FILLED, EMPTY]) {
    const child = grid.slice();
    child[cell] = v;
    if (searchPlacements(p, child, work, workBudget, best)) { grid.set(child); return true; }
    if (work.n >= workBudget) return false;
  }
  return false;
}

// ---- Phase 2: probing search ----

// Line solving, then probing: each unknown cell tried both ways; a value
// that contradicts is ruled out, and cells both trials agree on are set.
// Returns 1 solved, 0 stuck (or budget out), 2 contradiction.
function probe(p: Puzzle, grid: Uint8Array, work: { n: number }, workBudget: number): number {
  let r = propagate(p, grid, work, -1, -1, workBudget);
  if (r !== 0 || work.n >= workBudget) return r;
  const W = p.width;
  const H = p.height;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.n >= workBudget) return 0;
      const y = Math.floor(cell / W);
      const x = cell % W;
      const trialF = grid.slice();
      trialF[cell] = FILLED;
      const rf = propagate(p, trialF, work, y, x, workBudget);
      if (rf === 1) { grid.set(trialF); return 1; }
      const trialE = grid.slice();
      trialE[cell] = EMPTY;
      const re = propagate(p, trialE, work, y, x, workBudget);
      if (work.n >= workBudget) return 0;
      if (re === 1 && rf === 2) { grid.set(trialE); return 1; }
      if (rf === 2 && re === 2) return 2;
      // Do not restart the scan after a fix: the cascade that follows
      // lives further down the grid, and re-trialling the cells already
      // passed would burn the work budget before reaching it.
      if (rf === 2) { grid.set(trialE); moved = true; continue; }
      if (re === 2) { grid.set(trialF); moved = true; continue; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && trialF[i] !== UNKNOWN && trialF[i] === trialE[i]) {
          grid[i] = trialF[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        r = propagate(p, grid, work, -1, -1, workBudget);
        if (r !== 0) return r;
      }
    }
  }
  return 0;
}

// The unknown cell to branch on: the first unknown cell of the line with
// the fewest unknown cells.
function branchCell(p: Puzzle, grid: Uint8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function searchProbing(p: Puzzle, grid: Uint8Array, work: { n: number }, workBudget: number, best: { grid: Uint8Array; unknown: number }): boolean {
  if (work.n >= workBudget) return false;
  const status = probe(p, grid, work, workBudget);
  if (status === 2 || work.n >= workBudget) return false;
  if (status === 1) return true;
  const unknown = countUnknown(grid);
  if (unknown < best.unknown) { best.unknown = unknown; best.grid.set(grid); }
  const cell = branchCell(p, grid);
  if (cell < 0) return false;
  for (const v of [FILLED, EMPTY]) {
    const child = grid.slice();
    child[cell] = v;
    if (searchProbing(p, child, work, workBudget, best)) { grid.set(child); return true; }
    if (work.n >= workBudget) return false;
  }
  return false;
}

// ---- Phase 3: alternating projections (deterministic local search) ----

// A mulberry32 generator, seeded from the puzzle so the run is
// deterministic: the same puzzle always takes the same steps.
function seededRandom(seedText: string): () => number {
  const hash = createHash('sha256').update(seedText).digest();
  let seed = hash.readUInt32LE(0) >>> 0;
  return function (): number {
    seed |= 0;
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Minimum flips to make `line` satisfy `clue`, and one closest valid
// line (random tie-breaks from `rng`). Scratch buffers are reused across
// calls. Any cell may be flipped: a block may cover an empty cell (one
// flip) and the gap cell before a block may be filled (one flip).
function makeClosest(maxL: number, maxK: number): {
  dist: (line: Uint8Array, L: number, clue: number[]) => number;
  closest: (line: Uint8Array, L: number, clue: number[], rng: () => number, target: Uint8Array) => number;
} {
  const INF = 1e9;
  const cost = new Float64Array((maxK + 1) * (maxL + 1));
  const emptyBefore = new Int32Array(maxL + 1);
  const filledBefore = new Int32Array(maxL + 1);
  const dist = (line: Uint8Array, L: number, clue: number[]): number => {
    const k = clue.length;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) cost[i] = filledBefore[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      for (let i = 1; i <= L; i++) {
        let best = cost[base + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
        const s = i - len;
        if (s >= 0) {
          const fillCost = emptyBefore[i] - emptyBefore[s];
          let prev = INF;
          if (j === 1) prev = cost[s];
          else if (s >= 1) prev = cost[(j - 1) * W1 + s - 1] + (line[s - 1] === FILLED ? 1 : 0);
          if (prev < INF) {
            const v = prev + fillCost;
            if (v < best) best = v;
          }
        }
        cost[base + i] = best;
      }
    }
    return cost[k * W1 + L];
  };
  const closest = (line: Uint8Array, L: number, clue: number[], rng: () => number, target: Uint8Array): number => {
    const d = dist(line, L, clue);
    const k = clue.length;
    const W1 = L + 1;
    target.fill(EMPTY);
    let j = k;
    let i = L;
    while (j > 0) {
      if (i <= 0 || cost[j * W1 + i] >= INF) break;
      const len = clue[j - 1];
      const skip = cost[j * W1 + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
      const s = i - len;
      let place = INF;
      if (s >= 0) {
        const fillCost = emptyBefore[i] - emptyBefore[s];
        let prev = INF;
        if (j === 1) prev = cost[s];
        else if (s >= 1) prev = cost[(j - 1) * W1 + s - 1] + (line[s - 1] === FILLED ? 1 : 0);
        if (prev < INF) place = prev + fillCost;
      }
      const cur = cost[j * W1 + i];
      const canSkip = skip === cur;
      const canPlace = place === cur;
      if (!canSkip && !canPlace) break;
      const takePlace = canSkip && canPlace ? rng() < 0.5 : canPlace;
      if (takePlace) {
        for (let t = s; t < s + len; t++) target[t] = FILLED;
        i = j === 1 ? s : s - 1;
        j--;
      } else {
        i--;
      }
    }
    return d;
  };
  return { dist, closest };
}

// Energy of a grid: the flips needed to satisfy every row and column.
function gridEnergy(p: Puzzle, grid: Uint8Array, distFn: (line: Uint8Array, L: number, clue: number[]) => number): number {
  const W = p.width;
  const H = p.height;
  const buf = new Uint8Array(Math.max(W, H));
  let e = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    e += distFn(buf, W, p.rows[y]);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    e += distFn(buf, H, p.cols[x]);
  }
  return e;
}

function projections(p: Puzzle, seedText: string, maxSweeps: number, best: { grid: Uint8Array; unknown: number }): boolean {
  const W = p.width;
  const H = p.height;
  const rng = seededRandom(seedText);
  const maxK = Math.max(...p.rows.map((c) => c.length), ...p.cols.map((c) => c.length));
  const { dist, closest } = makeClosest(Math.max(W, H), maxK);
  const grid = best.grid.slice();
  // Unknown cells start empty; the sweeps then shape the grid.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  const buf = new Uint8Array(Math.max(W, H));
  const tgt = new Uint8Array(Math.max(W, H));
  let bestE = gridEnergy(p, grid, dist);
  let bestGrid = grid.slice();
  let sinceImprove = 0;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
      closest(buf, W, p.rows[y], rng, tgt);
      for (let x = 0; x < W; x++) grid[y * W + x] = tgt[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
      closest(buf, H, p.cols[x], rng, tgt);
      for (let y = 0; y < H; y++) grid[y * W + x] = tgt[y];
    }
    let e = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
      e += dist(buf, W, p.rows[y]);
    }
    if (e === 0) {
      best.grid.set(grid);
      best.unknown = 0;
      return true;
    }
    if (e < bestE) {
      bestE = e;
      bestGrid = grid.slice();
      sinceImprove = 0;
    } else {
      sinceImprove++;
    }
    if (sinceImprove >= 25) {
      grid.set(bestGrid);
      const n = Math.max(5, Math.floor((W * H * 3) / 100));
      for (let t = 0; t < n; t++) {
        const i = Math.floor(rng() * W * H);
        grid[i] = grid[i] === FILLED ? EMPTY : FILLED;
      }
      sinceImprove = 0;
    }
  }
  // Keep the best grid found, as a partial answer.
  const unk = countUnknown(bestGrid);
  if (unk < best.unknown) {
    best.unknown = unk;
    best.grid.set(bestGrid);
  }
  return false;
}

// ---- Driver ----

function solvePuzzle(p: Puzzle, seedText: string): Uint8Array {
  const grid = new Uint8Array(p.width * p.height);
  const best = { grid: grid.slice(), unknown: grid.length };
  const work = { n: 0 };
  // Phase 1: placement-branching search.
  if (searchPlacements(p, grid, work, phase1Budget(p.width * p.height), best)) return grid;
  // Phase 2: probing search, from scratch. Phase 1's best grid may sit
  // on a dead-end branch, so it must not seed an exact search.
  const work2 = { n: 0 };
  const grid2 = new Uint8Array(p.width * p.height);
  if (searchProbing(p, grid2, work2, probeBudget(p.width * p.height), best)) return grid2;
  // Phase 3: alternating projections from the best partial grid.
  if (projections(p, seedText, sweepBudget(p.width * p.height), best)) return best.grid;
  return best.grid;
}

function gridText(p: Puzzle, grid: Uint8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(IN).sort();
// Smallest grids first: cheap wins are banked before the big searches.
const puzzles = ids.map((id) => {
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  return { id, p, text, area: p.width * p.height };
});
puzzles.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
for (const { id, p, text } of puzzles) {
  const grid = solvePuzzle(p, text);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(p, grid));
}
