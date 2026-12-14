import os
import sys

sys.setrecursionlimit(10000)


def mis_branch(adj, mask):
    """Maximum independent set size in induced subgraph `mask` (sparse graphs).
    Branch on a max-degree vertex: take it (drop it and its neighbours) or
    drop it. Vertices of degree <= 1 are always taken."""
    # greedy lower bound, vertices in increasing degree order
    verts = []
    mm = mask
    while mm:
        lsb = mm & -mm
        verts.append(lsb.bit_length() - 1)
        mm ^= lsb
    degs = [0] * len(adj)
    for v in verts:
        degs[v] = (adj[v] & mask).bit_count()
    verts.sort(key=degs.__getitem__)
    best = 0
    m = mask
    for v in verts:
        if m >> v & 1:
            best += 1
            m &= ~(adj[v] | (1 << v))
    stack = [(mask, 0)]
    while stack:
        mask, cur = stack.pop()
        while True:
            if not mask:
                if cur > best:
                    best = cur
                break
            if cur + mask.bit_count() <= best:
                break
            leaf = -1
            maxv = -1
            maxd = -1
            mm = mask
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                mm ^= lsb
                d = (adj[v] & mask).bit_count()
                if d <= 1:
                    leaf = v
                    break
                if d > maxd:
                    maxd = d
                    maxv = v
            if leaf >= 0:
                cur += 1
                mask &= ~(adj[leaf] | (1 << leaf))
                continue
            stack.append((mask & ~(1 << maxv), cur))
            cur += 1
            mask &= ~(adj[maxv] | (1 << maxv))
    return best


def mis_bbmc(adj, mask, verts):
    """Maximum independent set = maximum clique of the complement graph.
    Bitmask branch and bound with a greedy colouring bound (BBMC style):
    colour classes are built with bit operations, vertices are tried in
    decreasing colour order, and a branch dies when colour + depth cannot
    beat the incumbent."""
    cadj = [0] * len(adj)
    for v in verts:
        cadj[v] = mask ^ (adj[v] & mask) ^ (1 << v)
    # greedy lower bound (increasing degree in the original graph)
    degs = [0] * len(adj)
    for v in verts:
        degs[v] = (adj[v] & mask).bit_count()
    order = sorted(verts, key=degs.__getitem__)
    best = 0
    m = mask
    for v in order:
        if m >> v & 1:
            best += 1
            m &= ~(adj[v] | (1 << v))
    # second greedy pass, reverse order, often better on dense graphs
    cnt = 0
    m = mask
    for v in reversed(order):
        if m >> v & 1:
            cnt += 1
            m &= ~(adj[v] | (1 << v))
    if cnt > best:
        best = cnt

    def expand(depth, cand):
        nonlocal best
        # greedy colouring of cand in the complement graph
        vs = []
        cols = []
        colour = 0
        p = cand
        while p:
            colour += 1
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                vs.append(v)
                cols.append(colour)
                p &= ~lsb
                avail &= ~lsb
                avail &= ~cadj[v]
        for i in range(len(vs) - 1, -1, -1):
            if depth + cols[i] <= best:
                return
            v = vs[i]
            new = cand & cadj[v]
            if new:
                expand(depth + 1, new)
            elif depth + 1 > best:
                best = depth + 1
            cand &= ~(1 << v)

    expand(0, mask)
    return best


def max_matching(adj, left, right_mask, n):
    """Kuhn's algorithm; left is the smaller colour class."""
    match_to = [-1] * n
    seen = [0] * n
    stamp = 0

    def augment(v):
        mm = adj[v] & right_mask
        while mm:
            lsb = mm & -mm
            u = lsb.bit_length() - 1
            mm ^= lsb
            if seen[u] == stamp:
                continue
            seen[u] = stamp
            if match_to[u] < 0 or augment(match_to[u]):
                match_to[u] = v
                return True
        return False

    total = 0
    for v in left:
        stamp += 1
        if augment(v):
            total += 1
    return total


def solve_graph(adj, n):
    """Size of a minimum vertex cover: per connected component, Koenig's
    theorem for bipartite components, exact branch and bound otherwise."""
    unseen = (1 << n) - 1
    answer = 0
    while unseen:
        # bitmask BFS: component mask + bipartition, layer by layer
        start = unseen & -unseen
        comp = start
        colour_a = start
        colour_b = 0
        frontier = start
        seen = start
        bipartite = True
        turn_a = True
        while frontier:
            neigh = 0
            mm = frontier
            while mm:
                lsb = mm & -mm
                neigh |= adj[lsb.bit_length() - 1]
                mm ^= lsb
            if neigh & frontier:
                bipartite = False
            nxt = neigh & ~seen
            if nxt:
                seen |= nxt
                comp |= nxt
                if turn_a:
                    colour_b |= nxt
                else:
                    colour_a |= nxt
            frontier = nxt
            turn_a = not turn_a
        unseen &= ~comp
        size = comp.bit_count()
        if size == 1:
            continue
        if bipartite:
            # Koenig: min vertex cover = max matching
            if colour_a.bit_count() <= colour_b.bit_count():
                left_mask, right_mask = colour_a, colour_b
            else:
                left_mask, right_mask = colour_b, colour_a
            left = []
            mm = left_mask
            while mm:
                lsb = mm & -mm
                left.append(lsb.bit_length() - 1)
                mm ^= lsb
            answer += max_matching(adj, left, right_mask, n)
            continue
        # general component: degree statistics first; strip leaves only
        # when there are any (a leaf is always in some maximum independent
        # set together with dropping its neighbour)
        mask = comp
        taken = 0
        verts = []
        deg_sum = 0
        deg_min = 99
        deg_max = 0
        mm = mask
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            verts.append(v)
            d = (adj[v] & mask).bit_count()
            deg_sum += d
            if d < deg_min:
                deg_min = d
            if d > deg_max:
                deg_max = d
            mm ^= lsb
        if deg_min <= 1:
            while True:
                leaf = -1
                mm = mask
                while mm:
                    lsb = mm & -mm
                    v = lsb.bit_length() - 1
                    mm ^= lsb
                    d = (adj[v] & mask).bit_count()
                    if d == 0:
                        mask &= ~lsb
                        taken += 1
                    elif d == 1:
                        leaf = v
                        break
                if leaf < 0:
                    break
                taken += 1
                mask &= ~(adj[leaf] | (1 << leaf))
            if not mask:
                answer += size - taken
                continue
            verts = []
            deg_sum = 0
            deg_min = 99
            deg_max = 0
            mm = mask
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                verts.append(v)
                d = (adj[v] & mask).bit_count()
                deg_sum += d
                if d < deg_min:
                    deg_min = d
                if d > deg_max:
                    deg_max = d
                mm ^= lsb
        k = len(verts)
        if deg_sum <= 3.6 * k:
            mis = taken + mis_branch(adj, mask)
        elif 6 * k <= deg_sum <= 10 * k and deg_max - deg_min >= 8:
            # Random-like graph with a wide degree spread: renumbering the
            # vertices by increasing degree makes the colouring bound in
            # mis_bbmc much tighter (measured ~1.7x on p=0.2 graphs; it
            # does not pay on regular or dense graphs, hence the gate).
            order = sorted(verts, key=lambda v: (adj[v] & mask).bit_count())
            pos = [0] * n
            for i, v in enumerate(order):
                pos[v] = i
            adj2 = [0] * k
            for i, v in enumerate(order):
                mapped = 0
                mm = adj[v] & mask
                while mm:
                    lsb = mm & -mm
                    mapped |= 1 << pos[lsb.bit_length() - 1]
                    mm ^= lsb
                adj2[i] = mapped
            mis = taken + mis_bbmc(adj2, (1 << k) - 1, list(range(k)))
        else:
            mis = taken + mis_bbmc(adj, mask, verts)
        answer += size - mis
    return answer


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    try:
        for entry in os.listdir(in_dir):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        name = None
    if name is None:
        data = sys.stdin.buffer.read()
        out = None
    else:
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        out = os.path.join(out_dir, name[:-3] + ".out")
    nums = list(map(int, data.split()))
    if not nums:
        text = ""
    else:
        t = nums[0]
        pos = 1
        answers = []
        for _ in range(t):
            n = nums[pos]
            m = nums[pos + 1]
            pos += 2
            adj = [0] * n
            for _ in range(m):
                u = nums[pos]
                v = nums[pos + 1]
                pos += 2
                adj[u] |= 1 << v
                adj[v] |= 1 << u
            answers.append(str(solve_graph(adj, n)))
        text = "\n".join(answers) + "\n"
    if out is None:
        sys.stdout.write(text)
    else:
        os.makedirs(out_dir, exist_ok=True)
        with open(out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
