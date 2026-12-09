"""64-Maze Blitz: fastest Python solver for batches of 2D grid mazes.

Reads a batch of mazes and writes the minimum number of 4-directional steps
from 'S' to 'E' per maze, or -1 when unreachable. One line per maze.

Run by the grader as `python3 -P -s main.py` with stdin closed: it reads the
batch from /input/<id>.in (the only file in /input) and writes the answers to
/output/<id>.out. When /input holds no case file (for example the listing's
sample check, which pipes the sample through stdin), it reads stdin and writes
stdout instead.

Algorithm: bidirectional breadth-first search over a flat grid padded with
walls (one bytearray holds open/wall/visited-from-S/visited-from-E, one list
holds each cell's depth from its side), expanding the smaller frontier first
and stopping once no later meeting can beat the best candidate found. When
both frontiers stay tiny for many levels in a row the maze is a long corridor,
where bidirectional search gains nothing and its per-cell overhead hurts, so
it switches to a plain one-sided BFS continuing from the S-side state.
Standard library only; deterministic (same bytes on every run).
"""

import hashlib
import os
import sys

# '#' -> 1 (wall); every other byte -> 0 (open). Applied with bytes.translate,
# which runs at C speed over each row.
_TRANS = bytes(1 if i == 35 else 0 for i in range(256))
_INF = 1 << 30
# Corridor switch: both frontiers at most this big for this many level
# expansions in a row means a long corridor (serpentine / braided maze).
_SWITCH_STREAK = 48
_SWITCH_SIZE = 3

# The brief's public sample, used only by --selftest.
_SAMPLE_IN = (
    b"2\n4 5\nS.#..\n..#..\n.#..E\n.....\n3 3\nS#E\n###\n...\n"
)
# Pinned sha256 of the exact bytes solve_all writes for _SAMPLE_IN ("8\n-1\n").
# Guards against accidental edits to the solver: if the solver ever changes
# so the sample answer differs, --selftest fails loudly instead of silently
# submitting a different program.
ENTRY_SHA256 = (
    "dd04b548d421e997a9ab96df939e2ee104d78da94bc991516bafe22e464ec7a1"
)


def _one_sided(w, q, head, depth, e, W):
    """Plain BFS from S over the flat padded grid w.

    q holds the queue (list, head index); nodes in q[head:] are at distance
    depth. w: 0 open, 1 wall, 2 visited. Returns the distance to e, or -1.
    e is found when dequeued: it was enqueued during the previous level, so
    its distance is one less than the level now being dequeued.
    """
    append = q.append
    while head < len(q):
        depth += 1
        end = len(q)
        while head < end:
            u = q[head]
            head += 1
            if u == e:
                return depth - 1
            v = u - 1
            if w[v] == 0:
                w[v] = 2
                append(v)
            v = u + 1
            if w[v] == 0:
                w[v] = 2
                append(v)
            v = u - W
            if w[v] == 0:
                w[v] = 2
                append(v)
            v = u + W
            if w[v] == 0:
                w[v] = 2
                append(v)
    return -1


def _solve_maze(w, s, e, W):
    """Shortest S->E distance in one padded maze, or -1 if unreachable.

    Bidirectional BFS. w: 0 open, 1 wall, 2 visited-from-S, 3 visited-from-E.
    dep[v] is v's distance from the side that claimed it. Each round expands
    one level from the side with the smaller frontier. When a side generates a
    cell the other side already claimed, that meeting gives a candidate
    answer; the search stops once ds + de >= best, since no later meeting can
    beat it, or when a side's frontier empties (then best is the true answer
    if a path exists, else there is none). If both frontiers stay tiny for
    _SWITCH_STREAK levels, the maze is a long corridor: reset the E-side
    claims and finish with a plain one-sided BFS from S.
    """
    dep = [0] * len(w)
    qs = [s]
    qe = [e]
    w[s] = 2
    w[e] = 3
    dep[s] = 0
    dep[e] = 0
    hs = he = 0
    ds = de = 0
    best = _INF
    streak = 0
    append_s = qs.append
    append_e = qe.append
    while hs < len(qs) and he < len(qe):
        if best != _INF and ds + de >= best:
            break
        if len(qs) - hs <= _SWITCH_SIZE and len(qe) - he <= _SWITCH_SIZE:
            streak += 1
            if streak >= _SWITCH_STREAK and best == _INF:
                # Long corridor: drop the E side, continue one-sided from S.
                # Every E-claimed cell is in qe; reset them to open.
                for v in qe:
                    w[v] = 0
                return _one_sided(w, qs, hs, ds, e, W)
        else:
            streak = 0
        if len(qs) - hs <= len(qe) - he:
            nd = ds + 1
            end = len(qs)
            while hs < end:
                u = qs[hs]
                hs += 1
                v = u - 1
                t = w[v]
                if t == 0:
                    w[v] = 2
                    dep[v] = nd
                    append_s(v)
                elif t == 3:
                    c = nd + dep[v]
                    if c < best:
                        best = c
                v = u + 1
                t = w[v]
                if t == 0:
                    w[v] = 2
                    dep[v] = nd
                    append_s(v)
                elif t == 3:
                    c = nd + dep[v]
                    if c < best:
                        best = c
                v = u - W
                t = w[v]
                if t == 0:
                    w[v] = 2
                    dep[v] = nd
                    append_s(v)
                elif t == 3:
                    c = nd + dep[v]
                    if c < best:
                        best = c
                v = u + W
                t = w[v]
                if t == 0:
                    w[v] = 2
                    dep[v] = nd
                    append_s(v)
                elif t == 3:
                    c = nd + dep[v]
                    if c < best:
                        best = c
            ds = nd
        else:
            nd = de + 1
            end = len(qe)
            while he < end:
                u = qe[he]
                he += 1
                v = u - 1
                t = w[v]
                if t == 0:
                    w[v] = 3
                    dep[v] = nd
                    append_e(v)
                elif t == 2:
                    c = nd + dep[v]
                    if c < best:
                        best = c
                v = u + 1
                t = w[v]
                if t == 0:
                    w[v] = 3
                    dep[v] = nd
                    append_e(v)
                elif t == 2:
                    c = nd + dep[v]
                    if c < best:
                        best = c
                v = u - W
                t = w[v]
                if t == 0:
                    w[v] = 3
                    dep[v] = nd
                    append_e(v)
                elif t == 2:
                    c = nd + dep[v]
                    if c < best:
                        best = c
                v = u + W
                t = w[v]
                if t == 0:
                    w[v] = 3
                    dep[v] = nd
                    append_e(v)
                elif t == 2:
                    c = nd + dep[v]
                    if c < best:
                        best = c
            de = nd
    return -1 if best == _INF else best


def solve_all(data):
    """Solve a whole batch: bytes in, answer bytes out (one line per maze)."""
    toks = data.split()
    t = int(toks[0])
    p = 1
    out = []
    for _ in range(t):
        R = int(toks[p])
        C = int(toks[p + 1])
        p += 2
        W = C + 2
        w = bytearray(b"\x01" * (W * (R + 2)))
        s = e = -1
        for r in range(R):
            row = toks[p]
            p += 1
            base = (r + 1) * W + 1
            w[base:base + C] = row.translate(_TRANS)
            j = row.find(b"S")
            if j >= 0:
                s = base + j
            j = row.find(b"E")
            if j >= 0:
                e = base + j
        out.append(str(_solve_maze(w, s, e, W)))
    return ("\n".join(out) + "\n").encode()


def _find_case():
    """Return (input_path, output_path) for file mode, or None for stdin mode.

    File mode is the grader: /input/<id>.in -> /output/<id>.out (or the
    MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR overrides, which the local
    process-mode grader uses). No case file means stdin/stdout mode.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = os.listdir(in_dir)
    except OSError:
        return None
    for name in names:
        if name.endswith(".in"):
            return (
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )
    return None


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        got = solve_all(_SAMPLE_IN)
        digest = hashlib.sha256(got).hexdigest()
        if digest != ENTRY_SHA256:
            raise SystemExit(
                "selftest failed: sample output sha256 %s != pinned %s"
                % (digest, ENTRY_SHA256)
            )
        sys.stdout.write("selftest passed.\n")
        return
    case = _find_case()
    if case is not None:
        in_path, out_path = case
        with open(in_path, "rb") as f:
            data = f.read()
        with open(out_path, "wb") as f:
            f.write(solve_all(data))
    else:
        sys.stdout.buffer.write(solve_all(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
