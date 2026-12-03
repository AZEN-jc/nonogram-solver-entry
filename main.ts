// A nonogram solver for make.fun's nonogram-solver-01-run-20261202.
//
// One program answers all 10 puzzles of a set in a single run: exact line
// solving by dynamic programming, propagation to a fixed point, full
// probing, and depth-first search that branches on whole lines — at each
// node the line (row or column) with the fewest consistent placements is
// enumerated, and each placement is tried in turn. The search is budgeted
// by counted work (line solves, placement counts, enumerated placements),
// never by the wall clock, so two runs on one set write the same bytes.
//
// A grid is an Int8Array of width x height cells, row-major:
// 0 unknown, 1 filled, 2 empty. Clues are one array of block lengths per
// row (top to bottom) and per column (left to right); an empty line's clue
// is [].
//
// Strategy, per puzzle, in order:
//   1. propagate the empty grid to a fixed point;
//   2. probe: every unknown cell tried both ways, a value that contradicts
//      is ruled out, cells both trials agree on are kept;
//   3. line-placement search, filled-first bias coming from the planted
//      densities (0.49-0.66): placements are tried in order of increasing
//      block starts, which tends to put filled cells early.
// A puzzle whose work budget runs out is answered with its partial grid
// (unknowns written empty): a valid answer worth 0 points, never a missing
// file, so the entry still passes the every-instance-answered gate.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Exact line solving
// ---------------------------------------------------------------------------

// Scratch buffers for one line solve, grown on demand and reused. Line
// solving is strictly sequential (no re-entrancy), so one shared set is
// safe. Sizes are for the largest line seen so far.
const scr = {
  emp: new Int32Array(0),
  fil: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
  cnt: new Int32Array(0),
  capL: 0,
  capK: 0,
};

function ensureScratch(L, k) {
  if (L <= scr.capL && k <= scr.capK) return;
  const nL = Math.max(L, scr.capL * 2, 16);
  const nK = Math.max(k, scr.capK * 2, 8);
  scr.emp = new Int32Array(nL + 1);
  scr.fil = new Int32Array(nL + 1);
  scr.fwd = new Uint8Array((nK + 1) * (nL + 1));
  scr.bwd = new Uint8Array((nK + 1) * (nL + 2));
  scr.canEmpty = new Uint8Array(nL);
  scr.fillMark = new Int32Array(nL + 1);
  scr.cnt = new Int32Array((nK + 1) * (nL + 1));
  scr.capL = nL;
  scr.capK = nK;
}

// Prefix counts of EMPTY and FILLED in `line` (length L), into scr.emp/fil.
function prefixCounts(line, L) {
  const emp = scr.emp;
  const fil = scr.fil;
  emp[0] = 0;
  fil[0] = 0;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
}

// Forward feasibility into scr.fwd: fwd[j * W1 + i] is 1 when the first j
// blocks fit in cells [0, i), covering every filled cell there.
// Backward feasibility into scr.bwd: bwd[j * W2 + i] is 1 when blocks
// j..k-1 fit in cells [i, L), covering every filled cell there.
// Returns false when the line is contradictory (no placement fits).
function lineTables(line, clue, L, k) {
  const emp = scr.emp;
  const fil = scr.fil;
  const fwd = scr.fwd;
  const bwd = scr.bwd;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) fwd[i] = fil[i] === 0 ? 1 : 0;
  // Boundary cells the loops below never write: j blocks cannot fit in an
  // empty prefix, and blocks still to place cannot fit in an empty suffix.
  // The scratch is reused across calls, so a stale 1 here would wrongly
  // claim a placement exists.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && emp[i] - emp[s] === 0) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fil[L] - fil[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      else {
        const e = i + len;
        if (e <= L && emp[e] - emp[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  return true;
}

// Solve one line exactly: `line` (cells) against `clue`, writing the cells
// every consistent placement agrees on into `out` (FILLED, EMPTY, or
// UNKNOWN where placements disagree). Answers false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  prefixCounts(line, L);
  if (!lineTables(line, clue, L, k)) return false;
  const emp = scr.emp;
  const fwd = scr.fwd;
  const bwd = scr.bwd;
  const canEmpty = scr.canEmpty;
  const fillMark = scr.fillMark;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emp[s + len] - emp[s] !== 0) continue;
      const left = s === 0 ? j === 0 : line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = e === L ? j === k - 1 : line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (line[c] === FILLED || line[c] === EMPTY) {
      out[c] = line[c];
      continue;
    }
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the consistent placements of one line, capped at cap + 1 (any
// count above cap is just "many"). -1 when the line is contradictory.
// One DP pass, the same recurrence as the forward table but adding.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  prefixCounts(line, L);
  const emp = scr.emp;
  const fil = scr.fil;
  const cnt = scr.cnt;
  const W1 = L + 1;
  const lim = cap + 1;
  for (let i = 0; i <= L; i++) cnt[i] = fil[i] === 0 ? 1 : 0;
  // Boundary cells the loop below never writes (see lineTables): j blocks
  // cannot fit in an empty prefix.
  for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (cnt[base + i - 1] > 0 && line[i - 1] !== FILLED) n = cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && emp[i] - emp[s] === 0) {
        if (j === 1) {
          if (cnt[s] > 0) n += cnt[s];
        } else if (s >= 1 && line[s - 1] !== FILLED && cnt[prev + s - 1] > 0) {
          n += cnt[prev + s - 1];
        }
      }
      cnt[base + i] = n > lim ? lim : n;
    }
  }
  const total = cnt[k * W1 + L];
  return total === 0 ? -1 : total;
}

// Enumerate every consistent placement of one line (the caller only calls
// this when the count is small). Each placement is a full line state:
// covered cells FILLED, the rest EMPTY. Deterministic order: block starts
// increasing, left to right.
function enumeratePlacements(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  prefixCounts(line, L);
  if (!lineTables(line, clue, L, k)) return;
  const emp = scr.emp;
  const fwd = scr.fwd;
  const bwd = scr.bwd;
  const W1 = L + 1;
  const W2 = L + 2;
  const cur = new Int8Array(L).fill(EMPTY);
  const fil = scr.fil;
  const place = (j, from) => {
    if (j === k) {
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = from; s + len <= L; s++) {
      // No filled cell may sit in the gap the earlier blocks left behind:
      // no later block can reach back to cover it.
      if (fil[s] - fil[from] !== 0) continue;
      if (emp[s + len] - emp[s] !== 0) continue;
      const left = s === 0 ? j === 0 : line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = e === L ? j === k - 1 : line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let c = s; c < e; c++) cur[c] = FILLED;
      place(j + 1, e + 1);
      for (let c = s; c < e; c++) cur[c] = EMPTY;
    }
  };
  place(0, 0);
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------

// Line buffers for propagation, grown on demand.
const lb = { rowBuf: new Int8Array(0), rowOut: new Int8Array(0), colBuf: new Int8Array(0), colOut: new Int8Array(0), cap: 0 };
function ensureLineBufs(n) {
  if (n <= lb.cap) return;
  const m = Math.max(n, lb.cap * 2, 16);
  lb.rowBuf = new Int8Array(m);
  lb.rowOut = new Int8Array(m);
  lb.colBuf = new Int8Array(m);
  lb.colOut = new Int8Array(m);
  lb.cap = m;
}

// The block lengths of one line of a grid: cells at `start`, stepping `step`.
function lineClue(grid, start, step, len) {
  const out = [];
  let run = 0;
  for (let i = 0, p = start; i < len; i++, p += step) {
    if (grid[p] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

// Whether a grid with no unknown cell satisfies every clue.
function verify(p, grid) {
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) if (!sameClue(lineClue(grid, y * W, 1, W), p.rows[y])) return false;
  for (let x = 0; x < W; x++) if (!sameClue(lineClue(grid, x, W, H), p.cols[x])) return false;
  return true;
}

// Line solving to a fixed point on `grid` (changed in place), from the
// dirty lines given (all of them by default). `ctx` carries the shared
// work count and budget, in line solves.
// 'solved' | 'stuck' | 'contradiction' | 'budget'
function propagate(p, grid, ctx, rowDirty, colDirty) {
  const W = p.width;
  const H = p.height;
  ensureLineBufs(Math.max(W, H));
  const rd = rowDirty ?? new Uint8Array(H).fill(1);
  const cd = colDirty ?? new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (rd[y] === 0) continue;
      rd[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x];
        lb.rowBuf[x] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return 'budget';
      if (!solveLine(lb.rowBuf.subarray(0, W), p.rows[y], lb.rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (lb.rowOut[x] !== lb.rowBuf[x]) {
          grid[y * W + x] = lb.rowOut[x];
          cd[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (cd[x] === 0) continue;
      cd[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        lb.colBuf[y] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return 'budget';
      if (!solveLine(lb.colBuf.subarray(0, H), p.cols[x], lb.colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (lb.colOut[y] !== lb.colBuf[y]) {
          grid[y * W + x] = lb.colOut[y];
          rd[y] = 1;
          more = true;
        }
      }
    }
  }
  // A grid with no unknown cell left is solved only if every line still
  // fits; a full line was skipped above.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Probing and search
// ---------------------------------------------------------------------------

// Line solving with one cell set, on a copy: the copy and its status.
function trial(p, grid, cell, value, ctx) {
  const g = grid.slice();
  g[cell] = value;
  const W = p.width;
  const H = p.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(p, g, ctx, dr, dc);
  return { grid: g, status };
}

// Probing on `grid` (changed in place): line solving, then each unknown
// cell tried filled and empty; a value that contradicts is ruled out (the
// other trial's grid is kept), the cells both trials agree on are set, and
// it goes on until a full pass moves nothing.
function probe(p, grid, ctx) {
  let r = propagate(p, grid, ctx);
  if (r !== 'stuck') return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.work > ctx.budget) return 'budget';
      const a = trial(p, grid, cell, FILLED, ctx);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(p, grid, cell, EMPTY, ctx);
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (ctx.work > ctx.budget) return 'budget';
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
          const rr = propagate(p, grid, ctx);
          if (rr !== 'stuck') return rr;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// The unknown cell to branch on: the first unknown cell of the line with
// the fewest unknown cells. -1 when the grid is full.
function branchCell(p, grid) {
  const W = p.width;
  const H = p.height;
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

// The most constrained line to branch on: among the rows and columns that
// still hold unknown cells, the one with the fewest consistent placements.
// {isRow, index, count, line} — count -1 means the line contradicts.
// Lines with more than MAXP placements count as MAXP + 1 ("many") and are
// never picked while a tighter line exists.
const MAXP = 64;

function branchLine(p, grid, ctx) {
  const W = p.width;
  const H = p.height;
  ensureLineBufs(Math.max(W, H));
  let best = null;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      const v = grid[y * W + x];
      lb.rowBuf[x] = v;
      if (v === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    const count = countPlacements(lb.rowBuf.subarray(0, W), p.rows[y], MAXP);
    ctx.work += 1;
    if (count === -1) return { isRow: true, index: y, count: -1, line: null };
    if (best === null || count < best.count) best = { isRow: true, index: y, count, line: lb.rowBuf.slice(0, W) };
    if (best.count === 2) break;
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      const v = grid[y * W + x];
      lb.colBuf[y] = v;
      if (v === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    const count = countPlacements(lb.colBuf.subarray(0, H), p.cols[x], MAXP);
    ctx.work += 1;
    if (count === -1) return { isRow: false, index: x, count: -1, line: null };
    if (best === null || count < best.count) best = { isRow: false, index: x, count, line: lb.colBuf.slice(0, H) };
    if (best !== null && best.count === 2) break;
  }
  return best;
}

// Write one placement into a grid's line.
function applyPlacement(p, grid, isRow, index, placement) {
  const W = p.width;
  if (isRow) {
    for (let x = 0; x < W; x++) grid[index * W + x] = placement[x];
  } else {
    for (let y = 0; y < p.height; y++) grid[y * W + index] = placement[y];
  }
}

// Depth-first search for one solution, with an explicit stack (no recursion
// depth limit to hit). The root is probed; deeper nodes propagate, then
// branch on the most constrained line's placements, falling back to a
// single cell when every line has too many placements.
// {grid, solved, work}
function solvePuzzle(p, budget) {
  const ctx = { work: 0, budget };
  const grid = new Int8Array(p.width * p.height);
  const root = probe(p, grid, ctx);
  if (root === 'solved') return { grid, solved: true, work: ctx.work };
  if (root !== 'stuck') return { grid, solved: false, work: ctx.work };
  // A frame: the grid at this node and the branch to try next.
  // Line branch: {line: {isRow, index, placements}, next}
  // Cell branch: {cell, next} with next 0 filled, 1 empty, 2 done.
  const stack = [makeFrame(p, grid, ctx)];
  if (stack[0] === null) return { grid, solved: false, work: ctx.work };
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (ctx.work > ctx.budget) return { grid, solved: false, work: ctx.work };
    if (frame.line !== null) {
      if (frame.next >= frame.line.placements.length) {
        stack.pop();
        continue;
      }
      const placement = frame.line.placements[frame.next];
      frame.next++;
      const g = frame.grid.slice();
      applyPlacement(p, g, frame.line.isRow, frame.line.index, placement);
      ctx.work += 1;
      const status = propagate(p, g, ctx);
      if (status === 'solved') return { grid: g, solved: true, work: ctx.work };
      if (status === 'budget') return { grid, solved: false, work: ctx.work };
      if (status === 'contradiction') continue;
      const child = makeFrame(p, g, ctx);
      if (child !== null) stack.push(child);
    } else {
      if (frame.next >= 2) {
        stack.pop();
        continue;
      }
      const value = frame.next === 0 ? FILLED : EMPTY;
      frame.next++;
      const g = frame.grid.slice();
      g[frame.cell] = value;
      const status = propagate(p, g, ctx);
      if (status === 'solved') return { grid: g, solved: true, work: ctx.work };
      if (status === 'budget') return { grid, solved: false, work: ctx.work };
      if (status === 'contradiction') continue;
      const child = makeFrame(p, g, ctx);
      if (child !== null) stack.push(child);
    }
  }
  return { grid, solved: false, work: ctx.work };
}

// Build the next search frame for a stuck grid: the most constrained
// line's placements, or a single cell when every line is too loose.
// null when the grid is contradictory or has no branch (full but unverified
// should not happen: propagate settles that).
function makeFrame(p, grid, ctx) {
  const branch = branchLine(p, grid, ctx);
  if (branch === null) return null;
  if (branch.count === -1) return null;
  if (branch.count <= MAXP) {
    const placements = [];
    enumeratePlacements(branch.line, branch.isRow ? p.rows[branch.index] : p.cols[branch.index], placements);
    ctx.work += placements.length;
    if (placements.length === 0) return null;
    return { grid, line: { isRow: branch.isRow, index: branch.index, placements }, cell: -1, next: 0 };
  }
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  return { grid, line: null, cell, next: 0 };
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

// Work budget (line solves and placement counts) for one puzzle, by its
// larger side. Measured on the practice set and three fresh generator
// draws: the small puzzles solve by probing alone, the 40-50 tier solves
// about half the time at 250k, and the 60-70 tier almost never solves even
// at 500k (one easy draw solved at 84k) while each failure costs ~15 s.
// So the huge tier is capped low: the budget buys safety (the whole set
// must finish inside the 60 s wall) at little expected loss.
function budgetFor(p) {
  const side = Math.max(p.width, p.height);
  if (side <= 30) return 120000;
  if (side <= 50) return 250000;
  return 100000;
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function emptyText(p) {
  return Array.from({ length: p.height }, () => '.'.repeat(p.width)).join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue;
  }
  let text;
  try {
    const { grid } = solvePuzzle(puzzle, budgetFor(puzzle));
    text = gridText(puzzle, grid);
  } catch {
    text = emptyText(puzzle);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), text);
}
