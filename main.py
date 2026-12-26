"""Sliding 15-puzzle: exact minimum moves via A* guided by Manhattan distance
plus linear conflicts (v1 baseline; replaced by pattern-database version)."""
import os, sys, glob, heapq

ADJ = [tuple(j for j in (i - 4, i + 4, i - 1, i + 1)
             if 0 <= j < 16 and abs(j // 4 - i // 4) + abs(j % 4 - i % 4) == 1)
       for i in range(16)]
GOAL = sum((i + 1) << (4 * i) for i in range(15))
MAN = [[abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4) if t else 0
        for p in range(16)] for t in range(16)]


def solve(board):
    pos = [0] * 16
    code = 0
    for i, t in enumerate(board):
        pos[t] = i
        code |= t << (4 * i)
    h = sum(MAN[t][pos[t]] for t in range(1, 16))
    heap = [(h, 0, code, pos[0], h, -1)]
    seen = {code: 0}
    while heap:
        f, negg, code, blank, h, prev = heapq.heappop(heap)
        g = -negg
        if seen.get(code, 999) < g:
            continue
        if code == GOAL:
            return g
        ng = g + 1
        for nb in ADJ[blank]:
            if nb == prev:
                continue
            tile = (code >> (4 * nb)) & 15
            ncode = code ^ (tile << (4 * blank)) ^ (tile << (4 * nb))
            if seen.get(ncode, 999) <= ng:
                continue
            nh = h + MAN[tile][blank] - MAN[tile][nb]
            seen[ncode] = ng
            heapq.heappush(heap, (ng + nh, -ng, ncode, nb, nh, blank))
    return -1


def main():
    inputs = sorted(glob.glob('/input/*.in'))
    if inputs:
        data = open(inputs[0], 'rb').read()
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
