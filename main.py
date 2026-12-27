"""Optimal sliding 15-puzzle solver: fewest moves for each board.

Interface
---------
Benchmark harness: boards are read from the only file in /input --
four lines of four numbers per board, 0 is the blank, tiles 1..15
in row-major order, boards back to back with no separator -- and
the fewest moves solving each board are written, one number per
line, to the matching file in /output (".in" replaced by ".out").

Fallback: if /input is absent or empty, boards are read from stdin
in the same whitespace-separated format (16 numbers per board) and
answers are printed to stdout, one per line.  That makes the solver
easy to try by hand without changing the harness behaviour.

Method
------
A* search guided by additive (disjoint) pattern databases.  The
tiles are split into groups in five different partitions (see
PARTITIONS below).  For each group, a precomputed table gives, for
every placement of that group's tiles plus the blank, the fewest
moves of that group's tiles needed to bring them home; moves of
tiles outside the group cost nothing in that table.  Summing the
group values inside one partition therefore lower-bounds the moves
still needed, and the heuristic is the maximum of the five partition
sums.  It never overestimates, so the first time A* generates the
solved board its move count is the fewest possible: the search has
proven that no shorter solution exists.

The twenty group tables are stored concatenated, in PARTITIONS
order, in tables.txt: LZMA-compressed and base85-encoded, kept as a
single long line of text.  A group of k tiles has 16 ** (k + 1)
entries, one byte each, indexed by the positions of its tiles in
the order listed (four bits each) followed by the blank position
in the next four bits.  Keeping the tables precomputed in the repo
is what makes the solver fast: building them at startup would cost
far more than the search itself on these boards.
"""

import base64
import heapq
import lzma
import os
import sys

# Five ways to partition tiles 1..15 into groups of 4, 4, 4 and 3.
# Different partitions are strong on different boards, so the
# heuristic takes the best (largest) partition sum each time.
PARTITIONS = [
    [(1, 2, 5, 6), (8, 11, 12, 15), (9, 10, 13, 14), (3, 4, 7)],
    [(3, 4, 7, 8), (5, 9, 10, 13), (11, 12, 14, 15), (1, 2, 6)],
    [(1, 2, 3, 4), (5, 6, 7, 8), (10, 11, 12, 15), (9, 13, 14)],
    [(1, 2, 3, 5), (6, 9, 10, 13), (11, 12, 14, 15), (4, 7, 8)],
    [(1, 5, 9, 10), (2, 3, 4, 6), (7, 8, 11, 12), (13, 14, 15)],
]

# MOVES[blank] lists the cells the blank can swap with.  Each entry
# is (target cell, bit shift of the target nibble in a packed board,
# multiplier that swaps the blank and target nibbles by XOR: the
# blank nibble is 0, so XORing board with tile * multiplier writes
# the tile into the blank cell and clears its old cell).
MOVES = []
for _blank in range(16):
    _row, _col = divmod(_blank, 4)
    _moves = []
    for _target in (_blank - 4, _blank + 4, _blank - 1, _blank + 1):
        _trow, _tcol = divmod(_target, 4)
        if 0 <= _target < 16 and abs(_trow - _row) + abs(_tcol - _col) == 1:
            _moves.append((_target, 4 * _target,
                           (1 << (4 * _blank)) + (1 << (4 * _target))))
    MOVES.append(tuple(_moves))


def load_tables():
    """Decode tables.txt into TABLES[partition][group] byte strings."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tables.txt")
    with open(path, "rb") as handle:
        # Whitespace is ignored, so the file may be one long line.
        encoded = b"".join(handle.read().split())
    raw = lzma.decompress(base64.b85decode(encoded))
    tables = []
    offset = 0
    for partition in PARTITIONS:
        group_tables = []
        for group in partition:
            size = 16 ** (len(group) + 1)
            group_tables.append(raw[offset:offset + size])
            offset += size
        tables.append(group_tables)
    return tables


TABLES = load_tables()

# For each partition, the four group codes are packed into one
# integer: group codes of 20, 20, 20 and 16 bits at shifts 0, 20,
# 40 and 60 (every partition has three groups of four tiles and one
# of three).  TILE_K[tile][partition] is the multiplier that updates
# a packed code when that tile swaps with the blank: the blank
# nibble of every group and the tile's own nibble each change from
# one cell to the other, so XORing with (blank ^ target) * K
# rewrites all of them at once.  This keeps the per-move bookkeeping
# to a handful of integer operations.
TILE_K = []
for _tile in range(16):
    _ks = []
    for _partition in PARTITIONS:
        _blank_mult = 0
        _tile_shift = 0
        _base = 0
        for _group in _partition:
            _blank_mult += 1 << (_base + 4 * len(_group))
            if _tile in _group:
                _tile_shift = _base + 4 * _group.index(_tile)
            _base += 4 * (len(_group) + 1)
        _ks.append(_blank_mult + (1 << _tile_shift) if _tile else 0)
    TILE_K.append(tuple(_ks))


def packed_codes(board):
    """Packed group codes of a board, one integer per partition."""
    pos = [0] * 16
    for index, tile in enumerate(board):
        pos[tile] = index
    codes = []
    for partition in PARTITIONS:
        packed = 0
        base = 0
        for group in partition:
            code = pos[0] << (4 * len(group))
            for i, tile in enumerate(group):
                code |= pos[tile] << (4 * i)
            packed |= code << base
            base += 4 * (len(group) + 1)
        codes.append(packed)
    return codes


def heuristic(tables, p0, p1, p2, p3, p4):
    """Maximum partition sum for packed codes p0..p4 (admissible).

    Unrolled over the five partitions because this runs for every
    board the search generates; 1048575 masks a 20-bit group code.
    """
    (t00, t01, t02, t03), (t10, t11, t12, t13), (t20, t21, t22, t23), \
        (t30, t31, t32, t33), (t40, t41, t42, t43) = tables
    best = (t00[p0 & 1048575] + t01[(p0 >> 20) & 1048575]
            + t02[(p0 >> 40) & 1048575] + t03[p0 >> 60])
    value = (t10[p1 & 1048575] + t11[(p1 >> 20) & 1048575]
             + t12[(p1 >> 40) & 1048575] + t13[p1 >> 60])
    if value > best:
        best = value
    value = (t20[p2 & 1048575] + t21[(p2 >> 20) & 1048575]
             + t22[(p2 >> 40) & 1048575] + t23[p2 >> 60])
    if value > best:
        best = value
    value = (t30[p3 & 1048575] + t31[(p3 >> 20) & 1048575]
             + t32[(p3 >> 40) & 1048575] + t33[p3 >> 60])
    if value > best:
        best = value
    value = (t40[p4 & 1048575] + t41[(p4 >> 20) & 1048575]
             + t42[(p4 >> 40) & 1048575] + t43[p4 >> 60])
    if value > best:
        best = value
    return best


def solve(board):
    """Fewest moves that solve one board (a list of 16 ints).

    A* over boards packed as 16 nibbles in one int.  Heap entries
    are (f, -g, board, blank, packed codes...); preferring larger g
    among equal f reaches the goal sooner.  The best_g dict records
    the cheapest known cost of each board so stale heap entries and
    revisits at no better cost are skipped.
    """
    blank = board.index(0)
    p0, p1, p2, p3, p4 = packed_codes(board)
    h = heuristic(TABLES, p0, p1, p2, p3, p4)
    if h == 0:
        return 0  # already solved
    board_int = 0
    for index, tile in enumerate(board):
        board_int |= tile << (4 * index)
    heap = [(h, 0, board_int, blank, p0, p1, p2, p3, p4)]
    best_g = {board_int: 0}
    # Bind hot-loop lookups locally; this loop is the whole runtime
    # on hard boards, so avoid repeated global/attribute lookups.
    push = heapq.heappush
    pop = heapq.heappop
    best_get = best_g.get
    tables = TABLES
    tile_k = TILE_K
    moves = MOVES
    heur = heuristic
    while heap:
        _f, neg_g, board_int, blank, p0, p1, p2, p3, p4 = pop(heap)
        g = -neg_g
        if best_get(board_int, -1) < g:
            continue  # stale heap entry, a shorter path is known
        next_g = g + 1
        for target, shift, mult in moves[blank]:
            tile = (board_int >> shift) & 15
            next_board = board_int ^ (tile * mult)
            if best_get(next_board, 999) <= next_g:
                continue
            best_g[next_board] = next_g
            # Update every packed group code for this swap at once.
            delta = blank ^ target
            k0, k1, k2, k3, k4 = tile_k[tile]
            np0 = p0 ^ (delta * k0)
            np1 = p1 ^ (delta * k1)
            np2 = p2 ^ (delta * k2)
            np3 = p3 ^ (delta * k3)
            np4 = p4 ^ (delta * k4)
            next_h = heur(tables, np0, np1, np2, np3, np4)
            if next_h == 0:
                # Generated from the lowest-f node in the heap with
                # h = 0, so no shorter solution can exist.
                return next_g
            push(heap, (next_g + next_h, -next_g, next_board, target,
                        np0, np1, np2, np3, np4))
    raise ValueError("unsolvable board")


def solve_all(numbers):
    """Answers for a flat list of board numbers, 16 per board."""
    return [str(solve(numbers[start:start + 16]))
            for start in range(0, len(numbers) - 15, 16)]


def main():
    if os.path.isdir("/input") and os.listdir("/input"):
        # Sorted so the choice is deterministic if stray files appear.
        name = sorted(os.listdir("/input"))[0]
        with open("/input/" + name, "rb") as handle:
            numbers = list(map(int, handle.read().split()))
        answers = solve_all(numbers)
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name.replace(".in", ".out"), "w") as handle:
            handle.write("\n".join(answers) + "\n")
    else:
        # Stdin/stdout fallback for manual testing.
        numbers = list(map(int, sys.stdin.buffer.read().split()))
        if numbers:
            sys.stdout.write("\n".join(solve_all(numbers)) + "\n")


if __name__ == "__main__":
    main()
