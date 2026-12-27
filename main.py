"""Sliding 15-puzzle: fewest moves for each board in the input file.

Method: A* search guided by additive pattern databases. The tiles are
split into groups in five different partitions (PARTITIONS below). For
each group a precomputed table in tables.txt gives, for every placement
of that group's tiles plus the blank, the fewest moves of that group's
tiles needed to bring them home (moves of other tiles cost nothing in
that table). Summing the group values inside one partition therefore
lower-bounds the moves still needed, and the heuristic is the maximum
of the five partition sums. It never overestimates, so the first time
A* reaches the solved board (or generates it) the move count is the
fewest possible: the search has proven no shorter solution exists.

tables.txt holds the twenty group tables concatenated in PARTITIONS
order, LZMA-compressed and base85-encoded as text. A group of k tiles
has 16**(k+1) entries, one byte each, indexed by the positions of its
tiles in the order listed (four bits each) followed by the blank's
position in the next four bits.
"""

import base64
import heapq
import lzma
import os

PARTITIONS = [
    [(1, 2, 5, 6), (8, 11, 12, 15), (9, 10, 13, 14), (3, 4, 7)],
    [(3, 4, 7, 8), (5, 9, 10, 13), (11, 12, 14, 15), (1, 2, 6)],
    [(1, 2, 3, 4), (5, 6, 7, 8), (10, 11, 12, 15), (9, 13, 14)],
    [(1, 2, 3, 5), (6, 9, 10, 13), (11, 12, 14, 15), (4, 7, 8)],
    [(1, 5, 9, 10), (2, 3, 4, 6), (7, 8, 11, 12), (13, 14, 15)],
]

# Neighbouring cells of each cell, as (target, bit shift of target,
# multiplier that swaps the blank and target nibbles by XOR).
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
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tables.txt")
    with open(path, "rb") as handle:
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

# For each partition, the four group codes are packed into one integer:
# group codes of 20, 20, 20 and 16 bits at shifts 0, 20, 40 and 60
# (every partition has three groups of four tiles and one of three).
# TILE_K[tile][partition] is the multiplier that updates a packed code
# when that tile swaps with the blank: the blank nibble of every group
# and the tile's own nibble each change from one cell to the other, so
# XORing with (blank ^ target) * TILE_K[tile][partition] rewrites all
# of them at once.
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


def solve(board):
    """Fewest moves that solve one board (a list of 16 ints).

    The five partitions are unrolled (tables t<partition><group>,
    packed codes p<partition>) because this loop runs for every board
    the search generates; the heuristic is the maximum partition sum.
    """
    (t00, t01, t02, t03), (t10, t11, t12, t13), (t20, t21, t22, t23), \
        (t30, t31, t32, t33), (t40, t41, t42, t43) = TABLES
    blank = board.index(0)
    p0, p1, p2, p3, p4 = packed_codes(board)
    h = (t00[p0 & 1048575] + t01[(p0 >> 20) & 1048575]
         + t02[(p0 >> 40) & 1048575] + t03[p0 >> 60])
    value = (t10[p1 & 1048575] + t11[(p1 >> 20) & 1048575]
             + t12[(p1 >> 40) & 1048575] + t13[p1 >> 60])
    if value > h:
        h = value
    value = (t20[p2 & 1048575] + t21[(p2 >> 20) & 1048575]
             + t22[(p2 >> 40) & 1048575] + t23[p2 >> 60])
    if value > h:
        h = value
    value = (t30[p3 & 1048575] + t31[(p3 >> 20) & 1048575]
             + t32[(p3 >> 40) & 1048575] + t33[p3 >> 60])
    if value > h:
        h = value
    value = (t40[p4 & 1048575] + t41[(p4 >> 20) & 1048575]
             + t42[(p4 >> 40) & 1048575] + t43[p4 >> 60])
    if value > h:
        h = value
    if h == 0:
        return 0
    board_int = 0
    for index, tile in enumerate(board):
        board_int |= tile << (4 * index)
    # Heap entries: (f, -g, board as nibble-packed int, blank, codes).
    # Preferring larger g among equal f reaches the goal sooner.
    heap = [(h, 0, board_int, blank, p0, p1, p2, p3, p4)]
    best_g = {board_int: 0}
    push = heapq.heappush
    pop = heapq.heappop
    best_get = best_g.get
    moves = MOVES
    tile_k = TILE_K
    while heap:
        _f, neg_g, board_int, blank, p0, p1, p2, p3, p4 = pop(heap)
        g = -neg_g
        if best_get(board_int, -1) < g:
            continue
        next_g = g + 1
        for target, shift, mult in moves[blank]:
            tile = (board_int >> shift) & 15
            next_board = board_int ^ (tile * mult)
            if best_get(next_board, 999) <= next_g:
                continue
            best_g[next_board] = next_g
            delta = blank ^ target
            k0, k1, k2, k3, k4 = tile_k[tile]
            np0 = p0 ^ (delta * k0)
            np1 = p1 ^ (delta * k1)
            np2 = p2 ^ (delta * k2)
            np3 = p3 ^ (delta * k3)
            np4 = p4 ^ (delta * k4)
            next_h = (t00[np0 & 1048575] + t01[(np0 >> 20) & 1048575]
                      + t02[(np0 >> 40) & 1048575] + t03[np0 >> 60])
            value = (t10[np1 & 1048575] + t11[(np1 >> 20) & 1048575]
                     + t12[(np1 >> 40) & 1048575] + t13[np1 >> 60])
            if value > next_h:
                next_h = value
            value = (t20[np2 & 1048575] + t21[(np2 >> 20) & 1048575]
                     + t22[(np2 >> 40) & 1048575] + t23[np2 >> 60])
            if value > next_h:
                next_h = value
            value = (t30[np3 & 1048575] + t31[(np3 >> 20) & 1048575]
                     + t32[(np3 >> 40) & 1048575] + t33[np3 >> 60])
            if value > next_h:
                next_h = value
            value = (t40[np4 & 1048575] + t41[(np4 >> 20) & 1048575]
                     + t42[(np4 >> 40) & 1048575] + t43[np4 >> 60])
            if value > next_h:
                next_h = value
            if next_h == 0:
                # Generated from the lowest-f node in the heap with
                # h = 0, so no shorter solution can exist.
                return next_g
            push(heap, (next_g + next_h, -next_g, next_board, target,
                        np0, np1, np2, np3, np4))
    raise ValueError("unsolvable board")


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = []
    for start in range(0, len(numbers), 16):
        answers.append(str(solve(numbers[start:start + 16])))
    with open("/output/" + name.replace(".in", ".out"), "w") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
