# Sliding 15-puzzle solver

![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)
![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/humbadahulahula/sliding-15-puzzle/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/humbadahulahula/sliding-15-puzzle/reward.svg)
[Bounty on make.fun](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

`main.py` reads the boards in the only file in `/input` (four lines
of four numbers per board, 0 is the blank, tiles 1..15 in row-major
order, boards back to back) and writes the fewest moves that solve
each board, one number per line, to the matching file in `/output`
(the input name with `.in` replaced by `.out`). If `/input` is
absent or empty it falls back to stdin/stdout with the same board
format, which is handy for manual testing:

```sh
printf '1 2 3 4\n5 6 7 8\n9 10 11 12\n13 14 0 15\n' | python3 main.py
# prints 1
```

Several boards can be given at once; each gets its own answer line,
in input order. A board that is already solved answers 0. Only
solvable boards are expected, as in the bounty brief.

## How it works

The solver is A* search guided by additive (disjoint) pattern
databases. The tiles are split into groups of 4, 4, 4 and 3 in five
different partitions. For each group, a precomputed table gives,
for every placement of that group's tiles plus the blank, the
fewest moves of that group's tiles needed to bring them home, with
moves of other tiles costing nothing. Summing the group values in
one partition lower-bounds the moves still needed, and the
heuristic is the maximum of the five partition sums. Because it
never overestimates, every answer is proven optimal by the search
itself, not merely a good solution.

The twenty group tables live in `tables.txt`, concatenated in
partition order, LZMA-compressed and base85-encoded as a single
long line of text. Keeping them precomputed in the repository is
essential for speed: building pattern databases of this size at
startup would cost far more than the search.

Boards are packed as 16 nibbles in one integer, and the pattern
database codes for all five partitions are updated incrementally
on each move with a few XOR/multiply operations, keeping the inner
loop small. Heap entries prefer larger depth among equal f-values,
which reaches the goal sooner on hard boards.
