"""News spreading person to person over a social network.

Graphs are (n, src, dst) with every friendship stored in both directions.
"""
import numpy as np


def scale_free(n, m, rng):
    """Barabasi-Albert graph: a few hubs have very many connections."""
    src, dst = [], []
    ends = list(range(m + 1))            # nodes repeated once per connection
    for a in range(m + 1):
        for b in range(a):
            src.append(a), dst.append(b)
            ends += [a, b]
    for new in range(m + 1, n):
        picks = set()
        while len(picks) < m:
            picks.add(ends[rng.integers(len(ends))])
        for p in picks:
            src.append(new), dst.append(p)
            ends += [new, p]
    a, b = np.array(src), np.array(dst)
    return n, np.concatenate([a, b]), np.concatenate([b, a])


def degrees(graph):
    return np.bincount(graph[1], minlength=graph[0])


def spread_sir(graph, seeds, p, gamma, steps, rng):
    """Stochastic SIR on the graph. Returns new hearers per step."""
    n, src, dst = graph
    heard = np.zeros(n, bool)
    heard[seeds] = True
    active = heard.copy()
    new_counts = np.zeros(steps, int)
    new_counts[0] = heard.sum()
    for t in range(1, steps):
        k = np.bincount(dst[active[src]], minlength=n)
        new = ~heard & (rng.random(n) < 1.0 - (1.0 - p) ** k)
        active &= rng.random(n) >= gamma
        active |= new
        heard |= new
        new_counts[t] = new.sum()
    return new_counts


def independent_cascade(graph, seeds, p, rng):
    """Each person who hears gets ONE chance to tell each neighbour."""
    n, src, dst = graph
    heard = np.zeros(n, bool)
    heard[seeds] = True
    frontier = heard.copy()
    while frontier.any():
        live = frontier[src] & ~heard[dst] & (rng.random(src.size) < p)
        frontier = np.zeros(n, bool)
        frontier[dst[live]] = True
        heard |= frontier
    return heard


def linear_threshold(graph, seeds, rng):
    """A person believes the news once enough of their neighbours do."""
    n, src, dst = graph
    deg = np.maximum(degrees(graph), 1)
    threshold = 1.0 - rng.random(n)      # in (0, 1]
    heard = np.zeros(n, bool)
    heard[seeds] = True
    while True:
        share = np.bincount(dst[heard[src]], minlength=n) / deg
        new = ~heard & (share >= threshold)
        if not new.any():
            return heard
        heard |= new


def _reachable(adj, start, mask):
    """Nodes reachable from `start` that are not already in `mask`."""
    seen, stack = {start}, [start]
    while stack:
        for v in adj[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return [v for v in seen if not mask[v]]


def maximise_influence(graph, k, p, rng, samples=100):
    """Greedy (CELF) choice of the k best starting people under IC."""
    n, src, dst = graph
    worlds = []
    for _ in range(samples):             # pre-draw which links pass news on
        live = rng.random(src.size) < p
        adj = [[] for _ in range(n)]
        for a, b in zip(src[live].tolist(), dst[live].tolist()):
            adj[a].append(b)
        worlds.append(adj)
    covered = np.zeros((samples, n), bool)

    def gain(v):
        return sum(len(_reachable(w, v, covered[j])) if not covered[j, v] else 0
                   for j, w in enumerate(worlds)) / samples

    queue = sorted(((gain(v), v, 0) for v in range(n)), reverse=True)
    chosen = []
    while len(chosen) < k:
        g, v, when = queue.pop(0)
        if when == len(chosen):          # gain is up to date, so it is the best
            chosen.append(v)
            for j, w in enumerate(worlds):
                covered[j, _reachable(w, v, covered[j])] = True
        else:
            queue.append((gain(v), v, len(chosen)))
            queue.sort(reverse=True)
    return chosen
