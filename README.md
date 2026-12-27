# Sliding 15-puzzle solver

![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)
![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/humbadahulahula/sliding-15-puzzle/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/humbadahulahula/sliding-15-puzzle/reward.svg)
[Bounty on make.fun](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

`main.py` reads the boards in the only file in `/input` (four lines of
four numbers per board, 0 is the blank) and writes the fewest moves
that solve each board, one number per line, to the matching file in
`/output`. If `/input` is absent it falls back to stdin/stdout with
the same board format, for manual testing:

```sh
printf '1 2 3 4\n5 6 7 8\n9 10 11 12\n13 14 0 15\n' | python3 main.py
# prints 1
```

The solver is A* search guided by additive pattern databases: five
partitions of the tiles into groups, with a precomputed table per
group in `tables.txt` (LZMA-compressed, base85-encoded text) giving
the fewest moves of that group's tiles needed to bring them home.
The heuristic is the maximum partition sum; it never overestimates,
so every answer is proven to be the fewest moves by the search itself.
Boards are packed as 16 nibbles in one integer, and the pattern
database codes for all five partitions are updated incrementally on
each move, keeping the inner loop small.
