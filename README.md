# nonogram-solver-entry

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/AZEN-jc/nonogram-solver-entry/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/AZEN-jc/nonogram-solver-entry/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for make.fun's
[Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

One Node 22 program, `main.ts`, answers all 10 puzzles of a set in a
single run: exact line solving by dynamic programming, propagation to a
fixed point, full probing, and depth-first search that branches on whole
lines (the line with the fewest consistent placements is enumerated, each
placement tried in turn). The search is budgeted by counted work, never by
the wall clock, so two runs on one set write the same bytes.

Run locally on a set of puzzles:

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=out node main.ts
```

Each instance is read from `<input dir>/<id>/puzzle.txt` and answered in
`out/<id>/solution.txt` (`#` filled, `.` empty, one line a row).
