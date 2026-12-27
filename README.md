# Sliding 15-puzzle solver

![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)
![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/humbadahulahula/sliding-15-puzzle/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/humbadahulahula/sliding-15-puzzle/reward.svg)
[Bounty on make.fun](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

`main.py` reads the boards in the only file in `/input` (four lines of
four numbers per board, 0 is the blank) and writes the fewest moves
that solve each board, one number per line, to the matching file in
`/output`.

The solver is A* search guided by additive pattern databases: five
partitions of the tiles into groups, with a precomputed table per
group in `tables.txt` (LZMA-compressed, base85-encoded text) giving
the fewest moves of that group's tiles needed to bring them home.
The heuristic is the maximum partition sum; it never overestimates,
so every answer is proven to be the fewest moves by the search itself.
