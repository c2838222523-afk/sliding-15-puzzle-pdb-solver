"""Exact 15-puzzle solver: A* guided by additive pattern databases.

The 15 tiles are split into three groups of five in four different ways
(blocks, rows, columns, snake).  For each group a precomputed table in
tables.txt gives, for every placement of the group's five tiles, the
fewest moves of those tiles needed to bring them home (minimised over
the blank's position), minus the group's Manhattan distance.  Summing
Manhattan distance plus the three table residuals of one division is an
admissible lower bound (each real move moves a tile of exactly one
group), and the search uses the largest of the four divisions' bounds.
A* with a bucket priority queue (deepest node first within a bucket)
then proves the optimum: it stops only when the goal is taken from the
lowest bucket, so no shorter solution can exist.
"""
import base64
import glob
import lzma
import os
import sys

DIVS = [
    [(1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)],
    [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)],
    [(1, 5, 9, 13, 14), (2, 6, 10, 15, 3), (4, 7, 8, 11, 12)],
    [(1, 2, 3, 4, 8), (7, 6, 5, 9, 10), (11, 12, 13, 14, 15)],
]
# tables.txt holds the 11 distinct group tables above, in order
# (the last group of the rows division repeats in the snake division),
# each 16**5 residual bytes, lzma-compressed and base64-encoded.
TABLE_GROUPS = [g for div in DIVS for g in div]
TABLE_GROUPS = TABLE_GROUPS[:6] + TABLE_GROUPS[6:11]


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'tables.txt'), 'rb') as fh:
        raw = lzma.decompress(base64.b64decode(fh.read()))
    size = 16 ** 5
    tables = {}
    for i, group in enumerate(TABLE_GROUPS):
        tables[group] = raw[i * size:(i + 1) * size]
    return [[tables[g] for g in div] for div in DIVS]


TABS = load_tables()
ADJ = [tuple(j for j in (i - 4, i + 4, i - 1, i + 1)
             if 0 <= j < 16 and abs(j // 4 - i // 4) + abs(j % 4 - i % 4) == 1)
       for i in range(16)]
GOAL = sum((i + 1) << (4 * i) for i in range(15))
SH = tuple(4 * i for i in range(16))
MANF = tuple(abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4) if t else 0
             for t in range(16) for p in range(16))
DIDX = {1: 0, -1: 1, 4: 2, -4: 3}

# TINFO[tile][direction] = flat tuple per division of
# (key offset, pattern-key delta, packed-key delta, table)
TINFO = [None] * 16
for _tile in range(1, 16):
    _infos = []
    for _di, _div in enumerate(DIVS):
        for _gi, _g in enumerate(_div):
            if _tile in _g:
                _i = _g.index(_tile)
                _infos.append((20 * _gi, 4 * _i, 4 * _i + 20 * _gi, TABS[_di][_gi]))
    _per_d = []
    for _d in (1, -1, 4, -4):
        _flat = []
        for _off, _sha, _ta, _tab in _infos:
            _flat += [_off, _d << _sha, _d << _ta, _tab]
        _per_d.append(tuple(_flat))
    TINFO[_tile] = tuple(_per_d)


def solve(board):
    pos = [0] * 16
    code = 0
    man = 0
    for i, t in enumerate(board):
        pos[t] = i
        code |= t << (4 * i)
        if t:
            man += MANF[(t << 4) | i]
    keys = []
    hs = []
    for di, div in enumerate(DIVS):
        packed = 0
        h = man
        for gi, g in enumerate(div):
            k = 0
            for i, t in enumerate(g):
                k |= pos[t] << (4 * i)
            packed |= k << (20 * gi)
            h += TABS[di][gi][k]
        keys.append(packed)
        hs.append(h)
    h = max(hs)
    rows = [None] * 160
    row_count = [0] * 160
    row_max = [-1] * 160
    rows[h] = [[] for _ in range(128)]
    rows[h][0].append((0, code, pos[0], -1, keys[0], keys[1], keys[2], keys[3],
                       hs[0], hs[1], hs[2], hs[3]))
    row_count[h] = 1
    row_max[h] = 0
    f = h
    seen = {code: 0}
    seen_get = seen.get
    adj = ADJ
    sh = SH
    tinfo = TINFO
    manf = MANF
    didx = DIDX
    while True:
        while f < 160 and row_count[f] == 0:
            f += 1
        if f >= 160:
            return -1
        g = row_max[f]
        while not rows[f][g]:
            g -= 1
        row_max[f] = g
        g, code, blank, prev, ka, kb, kc, kd, ha, hb, hc, hd = rows[f][g].pop()
        row_count[f] -= 1
        if seen_get(code, 999) < g:
            continue
        if code == GOAL:
            return g
        ng = g + 1
        bsh = sh[blank]
        for nb in adj[blank]:
            if nb == prev:
                continue
            tile = (code >> sh[nb]) & 15
            ncode = code ^ (tile << bsh) ^ (tile << sh[nb])
            if seen_get(ncode, 999) <= ng:
                continue
            dman = manf[(tile << 4) | blank] - manf[(tile << 4) | nb]
            (offa, dsha, dta, taba, offb, dshb, dtb, tabb,
             offc, dshc, dtc, tabc, offd, dshd, dtd, tabd) = tinfo[tile][didx[blank - nb]]
            oka = (ka >> offa) & 1048575
            nha = ha + dman + taba[oka + dsha] - taba[oka]
            okb = (kb >> offb) & 1048575
            nhb = hb + dman + tabb[okb + dshb] - tabb[okb]
            okc = (kc >> offc) & 1048575
            nhc = hc + dman + tabc[okc + dshc] - tabc[okc]
            okd = (kd >> offd) & 1048575
            nhd = hd + dman + tabd[okd + dshd] - tabd[okd]
            hh = nha
            if nhb > hh:
                hh = nhb
            if nhc > hh:
                hh = nhc
            if nhd > hh:
                hh = nhd
            seen[ncode] = ng
            nf = ng + hh
            row = rows[nf]
            if row is None:
                row = [[] for _ in range(128)]
                rows[nf] = row
            row[ng].append((ng, ncode, nb, blank, ka + dta, kb + dtb,
                            kc + dtc, kd + dtd, nha, nhb, nhc, nhd))
            row_count[nf] += 1
            if ng > row_max[nf]:
                row_max[nf] = ng
            if nf < f:
                f = nf


def main():
    inputs = sorted(glob.glob('/input/*.in'))
    if inputs:
        with open(inputs[0], 'rb') as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums) - 15, 16)]
    text = '\n'.join(out) + ('\n' if out else '')
    if inputs:
        os.makedirs('/output', exist_ok=True)
        name = os.path.basename(inputs[0])[:-3] + '.out'
        with open(os.path.join('/output', name), 'w') as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
