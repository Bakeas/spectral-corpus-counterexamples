"""Graph utilities: graph6 encode/decode (vectorised), a pure-numpy generator of all connected
graphs up to isomorphism (used because native geng is blocked on this machine), and
re-implementations of the authors' graph families (for validating stored counterexamples).

Generator: every connected graph G on n vertices has a non-cut vertex v, and G - v is connected.
So all connected n-graphs arise by adding a vertex with a non-empty neighbourhood to a connected
(n-1)-graph. Duplicates are removed with a strong isomorphism-invariant 128-bit key (walk counts,
closed walks, distance profiles, two Weisfeiler-Leman rounds). The key can only merge graphs, never
split isomorphic ones, so if the number of classes equals the exact OEIS count the key was perfect
(no false merges): this is checked for every n.
"""
import os
import numpy as np

# OEIS A001349: number of connected graphs on n vertices
OEIS_CONNECTED = {1: 1, 2: 1, 3: 2, 4: 6, 5: 21, 6: 112, 7: 853, 8: 11117, 9: 261080,
                  10: 11716571, 11: 1006700565}

GRAPH_DIR = os.path.join('data', 'graphs')


# ---------------------------------------------------------------------------------------------
# graph6 (n <= 62)

def _upper_pairs(n):
    """graph6 bit order: (i, j) with i < j, column by column."""
    I = np.array([i for j in range(n) for i in range(j)], dtype=np.intp)
    J = np.array([j for j in range(n) for i in range(j)], dtype=np.intp)
    return I, J


def decode_g6(lines, n=None):
    """Vectorised decoding of graph6 lines (bytes or str, all with the same n) -> (N, n, n) uint8."""
    lines = [l.encode() if isinstance(l, str) else l for l in lines]
    lines = [l.strip() for l in lines if l.strip()]
    if not lines:
        return np.zeros((0, n or 0, n or 0), dtype=np.uint8)
    if n is None:
        n = lines[0][0] - 63
    nbits = n * (n - 1) // 2
    nchars = (nbits + 5) // 6
    raw = np.frombuffer(b''.join(l[1:1 + nchars] for l in lines), dtype=np.uint8)
    raw = raw.reshape(len(lines), nchars) - 63
    bits = np.unpackbits(raw[:, :, None], axis=2)[:, :, 2:].reshape(len(lines), -1)[:, :nbits]
    A = np.zeros((len(lines), n, n), dtype=np.uint8)
    I, J = _upper_pairs(n)
    A[:, I, J] = bits
    A[:, J, I] = bits
    return A


def encode_g6(A):
    """(N, n, n) or (n, n) 0/1 array -> list of graph6 strings."""
    A = np.asarray(A)
    single = A.ndim == 2
    if single:
        A = A[None]
    N, n, _ = A.shape
    I, J = _upper_pairs(n)
    bits = (A[:, I, J] > 0).astype(np.uint8)
    nchars = (len(I) + 5) // 6
    pad = np.zeros((N, nchars * 6), dtype=np.uint8)
    pad[:, :len(I)] = bits
    vals = (pad.reshape(N, nchars, 6) * (1 << np.arange(5, -1, -1))).sum(axis=2) + 63
    head = bytes([63 + n])
    out = [(head + bytes(v.astype(np.uint8))).decode('ascii') for v in vals]
    return out[0] if single else out


def read_g6_file(path):
    with open(path, 'rb') as fh:
        return decode_g6(fh.read().split())


def write_g6_file(path, A):
    with open(path, 'w', newline='\n') as fh:
        fh.write('\n'.join(encode_g6(A)) + '\n')


# ---------------------------------------------------------------------------------------------
# isomorphism-invariant key

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _mix(x):
    """splitmix64 finaliser on uint64 arrays (wrap-around arithmetic)."""
    x = x ^ (x >> np.uint64(30))
    x = x * _M1
    x = x ^ (x >> np.uint64(27))
    x = x * _M2
    return x ^ (x >> np.uint64(31))


def iso_key(A, wl_rounds=2):
    """(N, 2) uint64 isomorphism-invariant key for a stack of graphs (N, n, n)."""
    N, n, _ = A.shape
    Af = A.astype(np.float64)
    feats = []
    M = Af.copy()
    for _ in range(n):                         # walks and closed walks of length 1..n (exact ints)
        feats.append(M.sum(axis=2))
        feats.append(np.einsum('nii->ni', M))
        M = M @ Af
    reach = np.broadcast_to(np.eye(n, dtype=bool), (N, n, n)).copy()
    for _ in range(1, n):                      # distance profile: #vertices at distance <= k
        reach |= (reach.astype(np.float32) @ A.astype(np.float32)) > 0
        feats.append(reach.sum(axis=2).astype(np.float64))
    F = np.stack(feats, axis=2).astype(np.uint64)               # (N, n, f)
    rng = np.random.default_rng(12345)
    P = rng.integers(1, 2 ** 63, size=F.shape[2], dtype=np.uint64) | np.uint64(1)
    h = _mix((F * P).sum(axis=2))                                # (N, n) vertex colours
    Au = A.astype(np.uint64)
    for r in range(wl_rounds):
        nb = (Au * _mix(h + np.uint64(r + 1))[:, None, :]).sum(axis=2)
        h = _mix(h * np.uint64(0x9E3779B97F4A7C15) + nb)
    h = np.sort(h, axis=1)
    w1 = rng.integers(1, 2 ** 63, size=n, dtype=np.uint64) | np.uint64(1)
    w2 = rng.integers(1, 2 ** 63, size=n, dtype=np.uint64) | np.uint64(1)
    k1 = _mix((_mix(h) * w1).sum(axis=1))
    k2 = _mix((_mix(h ^ np.uint64(0x5555555555555555)) * w2).sum(axis=1))
    return np.stack([k1, k2], axis=1)


def _unique_rows(keys):
    """Indices of the first occurrence of each distinct row of an (N, 2) uint64 array."""
    v = np.ascontiguousarray(keys).view([('a', np.uint64), ('b', np.uint64)]).ravel()
    _, idx = np.unique(v, return_index=True)
    return np.sort(idx)


# ---------------------------------------------------------------------------------------------
# generator

def extend_connected(P, chunk_parents=None):
    """All connected (k+1)-graphs (up to iso) from all connected k-graphs P: (N, k, k)."""
    N, k, _ = P.shape
    n = k + 1
    masks = np.arange(1, 2 ** k)
    bits = ((masks[:, None] >> np.arange(k)) & 1).astype(np.uint8)          # (S, k)
    S = len(masks)
    chunk_parents = chunk_parents or max(1, 100_000 // S)
    keys_all, graphs_all = [], []
    for c0 in range(0, N, chunk_parents):
        Pc = P[c0:c0 + chunk_parents]
        c = len(Pc)
        cand = np.zeros((c, S, n, n), dtype=np.uint8)
        cand[:, :, :k, :k] = Pc[:, None]
        cand[:, :, k, :k] = bits[None]
        cand[:, :, :k, k] = bits[None]
        cand = cand.reshape(c * S, n, n)
        keys = iso_key(cand)
        idx = _unique_rows(keys)
        keys_all.append(keys[idx])
        graphs_all.append(cand[idx])
    keys = np.concatenate(keys_all)
    graphs = np.concatenate(graphs_all)
    idx = _unique_rows(keys)
    return graphs[idx]


def _accept_mask(P, bits):
    """Pruning rule for extend: accept (H, S) only if the new vertex v is a non-cut vertex of
    G = H + v of minimum degree among the non-cut vertices of G. Every connected G has such a
    vertex v* and G - v* is connected, so the rule loses no isomorphism class.

    u in H is non-cut in G  <=>  S meets every component of H - u  (covers u non-cut in H too:
    then the only component is V(H) - u and the condition is S != {u}).
    P: (c, k, k) parents, bits: (S, k). Returns (c, S) bool.
    """
    c, k, _ = P.shape
    full = (1 << k) - 1
    # reachability inside H - u for every removed vertex u: (c, u, w, x)
    Au = np.broadcast_to(P.astype(np.float32)[:, None], (c, k, k, k)).copy()
    idx = np.arange(k)
    Au[:, idx, idx, :] = 0
    Au[:, idx, :, idx] = 0
    R = (Au + np.eye(k, dtype=np.float32)) > 0
    for _ in range(int(np.ceil(np.log2(max(k, 2))))):
        Rf = R.astype(np.float32)
        R = (Rf @ Rf) > 0
    comp = (R.astype(np.int64) << idx).sum(axis=3)              # (c, u, w) component bitmask
    comp &= ~(1 << idx)[None, :, None]                          # exclude u itself
    comp[:, idx, idx] = full                                    # w = u: no constraint
    smask = (bits.astype(np.int64) << idx).sum(axis=1)          # (S,)
    # noncut[c, s, u] = all_w (S & comp[c,u,w]) != 0
    noncut = ((smask[None, :, None, None] & comp[:, None, :, :]) != 0).all(axis=3)
    degG = P.sum(axis=2)[:, None, :].astype(np.int64) + bits[None].astype(np.int64)   # (c, S, k)
    size = bits.sum(axis=1).astype(np.int64)[None, :, None]
    return (~noncut | (size <= degG)).all(axis=2)


def _extend_chunk(P, prune=True, max_edges=None, max_deg=None):
    """Candidates of one parent chunk -> (keys, parent offsets, masks) after in-chunk dedup.

    max_edges / max_deg restrict the output to a hereditary class (closed under vertex
    deletion), so feeding all class members on k vertices as parents stays complete."""
    c, k, _ = P.shape
    n = k + 1
    masks = np.arange(1, 2 ** k)
    bits = ((masks[:, None] >> np.arange(k)) & 1).astype(np.uint8)
    acc = _accept_mask(P, bits) if prune else np.ones((c, len(masks)), dtype=bool)
    size = bits.sum(axis=1).astype(np.int64)
    if max_edges is not None:
        mH = P.reshape(c, -1).sum(axis=1).astype(np.int64) // 2
        acc &= (mH[:, None] + size[None, :]) <= max_edges
    if max_deg is not None:
        degH = P.sum(axis=2).astype(np.int64)
        acc &= ((degH[:, None, :] + bits[None].astype(np.int64)) <= max_deg).all(axis=2)
        acc &= (size <= max_deg)[None, :]
    pi, si = np.nonzero(acc)
    cand = np.zeros((len(pi), n, n), dtype=np.uint8)
    cand[:, :k, :k] = P[pi]
    cand[:, k, :k] = bits[si]
    cand[:, :k, k] = bits[si]
    keys = iso_key(cand)
    idx = _unique_rows(keys)
    return keys[idx], pi[idx].astype(np.uint32), masks[si[idx]].astype(np.uint32)


def _build(P, pidx, masks):
    k = P.shape[1]
    bits = ((masks[:, None] >> np.arange(k)) & 1).astype(np.uint8)
    G = np.zeros((len(pidx), k + 1, k + 1), dtype=np.uint8)
    G[:, :k, :k] = P[pidx]
    G[:, k, :k] = bits
    G[:, :k, k] = bits
    return G


_PARENTS = None


def _pool_init(path):
    global _PARENTS
    _PARENTS = read_g6_file(path)


def _pool_task(rng):
    a, b = rng
    keys, pi, ms = _extend_chunk(_PARENTS[a:b])
    return keys, pi + np.uint32(a), ms


def generate_parallel(n, workers=None, chunk=150, verbose=True):
    """Generate conn<n>.g6 from conn<n-1>.g6 with a process pool; checks the OEIS count."""
    import time
    import multiprocessing as mp
    prev = os.path.join(GRAPH_DIR, f'conn{n - 1}.g6')
    if not os.path.exists(prev):
        connected_graphs(n - 1)
    P = read_g6_file(prev)
    ranges = [(a, min(a + chunk, len(P))) for a in range(0, len(P), chunk)]
    t = time.time()
    K, PI, MS = [], [], []
    with mp.get_context('spawn').Pool(workers or os.cpu_count(), initializer=_pool_init, initargs=(prev,)) as pool:
        for i, (keys, pi, ms) in enumerate(pool.imap_unordered(_pool_task, ranges, chunksize=1)):
            K.append(keys)
            PI.append(pi)
            MS.append(ms)
            if verbose and (i + 1) % 100 == 0:
                done = (i + 1) / len(ranges)
                el = time.time() - t
                print(f'  {i + 1}/{len(ranges)} chunks, {sum(map(len, K))} records, '
                      f'{el:.0f}s elapsed, ETA {el / done - el:.0f}s', flush=True)
    keys = np.concatenate(K)
    PI = np.concatenate(PI)
    MS = np.concatenate(MS)
    del K
    idx = _unique_rows(keys)
    if verbose:
        print(f'n={n}: {len(keys)} candidate records -> {len(idx)} classes '
              f'(OEIS {OEIS_CONNECTED.get(n)}) in {time.time() - t:.0f}s', flush=True)
    if len(idx) != OEIS_CONNECTED[n]:
        raise RuntimeError(f'n={n}: {len(idx)} classes != OEIS {OEIS_CONNECTED[n]}')
    path = os.path.join(GRAPH_DIR, f'conn{n}.g6')
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='\n') as fh:
        for a in range(0, len(idx), 200_000):
            sel = idx[a:a + 200_000]
            fh.write('\n'.join(encode_g6(_build(P, PI[sel], MS[sel]))) + '\n')
    os.replace(tmp, path)
    if verbose:
        print(f'wrote {path} ({time.time() - t:.0f}s total)', flush=True)
    return path


def in_class(A, max_edges=None, max_deg=None):
    """Boolean mask: graphs of the stack A in the class {m <= max_edges, maxdeg <= max_deg}."""
    ok = np.ones(len(A), dtype=bool)
    if max_edges is not None:
        ok &= A.reshape(len(A), -1).sum(axis=1) // 2 <= max_edges
    if max_deg is not None:
        ok &= A.sum(axis=2).max(axis=1) <= max_deg
    return ok


def class_graphs(n, parents, max_edges=None, max_deg=None, chunk=150):
    """All connected n-graphs of a hereditary class from ALL connected (n-1)-graphs of the class."""
    K, PI, MS = [], [], []
    for a in range(0, len(parents), chunk):
        keys, pi, ms = _extend_chunk(parents[a:a + chunk], max_edges=max_edges, max_deg=max_deg)
        K.append(keys)
        PI.append(pi + np.uint32(a))
        MS.append(ms)
    if not K:
        return np.zeros((0, n, n), dtype=np.uint8)
    keys = np.concatenate(K)
    idx = _unique_rows(keys)
    return _build(parents, np.concatenate(PI)[idx], np.concatenate(MS)[idx])


def connected_graphs(n, cache=True, verbose=False):
    """All connected graphs on n vertices (up to isomorphism) as (N, n, n) uint8, with
    the count checked against OEIS A001349. Cached as data/graphs/conn<n>.g6."""
    path = os.path.join(GRAPH_DIR, f'conn{n}.g6')
    if cache and os.path.exists(path):
        G = read_g6_file(path)
        assert len(G) == OEIS_CONNECTED[n], (n, len(G))
        return G
    if n == 1:
        G = np.zeros((1, 1, 1), dtype=np.uint8)
    else:
        G = extend_connected(connected_graphs(n - 1, cache, verbose))
    if len(G) != OEIS_CONNECTED[n]:
        raise RuntimeError(f'n={n}: generated {len(G)} classes, OEIS says {OEIS_CONNECTED[n]}')
    if verbose:
        print(f'n={n}: {len(G)} connected graphs (matches OEIS A001349)', flush=True)
    if cache and n >= 2:
        os.makedirs(GRAPH_DIR, exist_ok=True)
        write_g6_file(path, G)
    return G


# ---------------------------------------------------------------------------------------------
# authors' families (re-implemented from prouveur/graphs.py and prouveur/graphs_extra.py)

def _nx():
    import networkx as nx
    return nx


def families_fam(seed=0, nmax=60):
    """graphs.families(np.random.default_rng(seed)) — buckets 'fam<n>'."""
    nx = _nx()
    rng = np.random.default_rng(seed)
    gs = []
    for n in range(2, nmax + 1):
        gs += [nx.path_graph(n), nx.star_graph(n - 1), nx.complete_graph(n)]
        if n >= 3:
            gs += [nx.cycle_graph(n)]
        if n >= 4:
            gs += [nx.wheel_graph(n), nx.lollipop_graph(n // 2, n - n // 2),
                   nx.barbell_graph(max(3, n // 3), n - 2 * max(3, n // 3))
                   if n - 2 * max(3, n // 3) >= 0 else nx.path_graph(n)]
            for a in range(1, n // 2 + 1):
                gs.append(nx.complete_bipartite_graph(a, n - a))
            for k in range(1, n - 1, max(1, n // 8)):
                G = nx.complete_graph(k)
                G.add_nodes_from(range(k, n))
                G.add_edges_from((i, j) for i in range(k) for j in range(k, n))
                gs.append(G)
            for k in range(2, n - 1, max(1, n // 6)):
                G = nx.path_graph(n - k + 1)
                G.add_edges_from((0, n - k + 1 + i) for i in range(k - 1))
                gs.append(G)
                G = nx.complete_graph(k)
                nx.add_path(G, [k - 1] + list(range(k, n)))
                gs.append(G)
            for a in range(1, n - 2, max(1, n // 6)):
                G = nx.Graph([(0, 1)])
                G.add_edges_from((0, 2 + i) for i in range(a))
                G.add_edges_from((1, 2 + a + i) for i in range(n - 2 - a))
                gs.append(G)
    for d in range(1, 7):
        gs.append(nx.hypercube_graph(d))
    gs += [nx.petersen_graph(), nx.dodecahedral_graph(), nx.heawood_graph(),
           nx.icosahedral_graph(), nx.LCF_graph(16, [5, -5], 8), nx.tutte_graph()]
    for k in range(2, 25):
        gs.append(nx.windmill_graph(k, 3))
    for _ in range(3000):
        n = int(rng.integers(10, nmax + 1))
        gs.append(nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30))))
    for _ in range(3000):
        n = int(rng.integers(10, nmax + 1))
        p = float(rng.choice([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]))
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G):
            gs.append(G)
    for _ in range(500):
        n = int(rng.integers(10, nmax + 1))
        d = int(rng.integers(3, min(n - 1, 12)))
        if n * d % 2:
            continue
        G = nx.random_regular_graph(d, n, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G):
            gs.append(G)
    return gs


def families_extra():
    """graphs_extra.families() — buckets 'extra<n>' (fully deterministic)."""
    import itertools
    nx = _nx()

    def blow(G, t, clique=False):
        H = nx.Graph()
        for a, b in G.edges():
            for i in range(t):
                for j in range(t):
                    H.add_edge((a, i), (b, j))
        if clique:
            for a in G.nodes():
                for i, j in itertools.combinations(range(t), 2):
                    H.add_edge((a, i), (a, j))
        return H

    gs = []
    small = [nx.convert_node_labels_to_integers(g) for g in nx.graph_atlas_g()[1:53]
             if g.number_of_nodes() >= 2 and nx.is_connected(g)]
    for G in small:
        for t in [2, 3, 5, 8, 12]:
            if G.number_of_nodes() * t <= 120:
                gs.append(blow(G, t))
                gs.append(blow(G, t, clique=True))
    for a in range(3, 31):
        G = nx.disjoint_union(nx.complete_graph(a), nx.complete_graph(a))
        G.add_edge(0, a)
        gs.append(G)
        G3 = nx.disjoint_union(G, nx.complete_graph(a))
        G3.add_edge(a + 1, 2 * a)
        gs.append(G3)
        for b in [2, 3, a]:
            H = nx.disjoint_union(nx.complete_graph(a), nx.complete_graph(b))
            H.add_edge(0, a)
            gs.append(H)
    for h in [1, 2, 3, 5, 8]:
        for k in [5, 10, 20, 40, 60]:
            G = nx.Graph()
            for i in range(k):
                G.add_edge(('v', i), ('l', i))
                for j in range(h):
                    G.add_edge(('h', j), ('v', i))
            gs.append(G)
    for parts in [(1, 1, 5), (2, 2, 2), (1, 3, 10), (3, 3, 3), (2, 5, 20), (1, 1, 1, 10),
                  (4, 4, 4, 4), (1, 2, 3, 4, 5)]:
        gs.append(nx.complete_multipartite_graph(*parts))
    for G in [nx.complete_graph(k) for k in range(3, 25, 3)] + [nx.path_graph(k) for k in (4, 9, 20)] + \
            [nx.cycle_graph(k) for k in (5, 12)] + [nx.star_graph(k) for k in (3, 10)]:
        gs.append(nx.corona_product(G, nx.complete_graph(1)) if hasattr(nx, 'corona_product') else G)
    for a, b in [(nx.path_graph(5), nx.cycle_graph(6)), (nx.complete_graph(4), nx.path_graph(10)),
                 (nx.star_graph(5), nx.star_graph(5)), (nx.cycle_graph(5), nx.complete_graph(1))]:
        gs.append(nx.full_join(a, b, rename=('a', 'b')))
    for p, q in [(2, 10), (3, 3), (4, 6), (5, 5), (3, 20)]:
        gs.append(nx.grid_2d_graph(p, q))
        gs.append(nx.grid_2d_graph(p, q, periodic=True) if p >= 3 else nx.grid_2d_graph(p, q))
    return [g for g in gs if nx.is_connected(g)]


def bucketize(graphs, prefix):
    """Group networkx graphs by vertex count, preserving order (authors' pad_stack).
    Returns {'<prefix><n>': (N, n, n) uint8}."""
    nx = _nx()
    by_n = {}
    for G in graphs:
        G = nx.convert_node_labels_to_integers(G)
        by_n.setdefault(G.number_of_nodes(), []).append(nx.to_numpy_array(G, dtype=np.uint8))
    return {f'{prefix}{n}': np.array(v) for n, v in sorted(by_n.items())}


if __name__ == '__main__':
    # python -I graphgen.py 9          -> conn1..conn9 (serial, cached)
    # python -I graphgen.py 10 --par   -> conn10.g6 with all cores (needs ~10 min, ~3 GB RAM)
    import sys
    import time
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    if '--par' in sys.argv:
        generate_parallel(nmax)
    else:
        t = time.time()
        for n in range(1, nmax + 1):
            connected_graphs(n, verbose=True)
            print(f'  elapsed {time.time() - t:.1f}s', flush=True)
