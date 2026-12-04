"""Exact-size refinement of the core-plus-tail hits (the sweep used a size grid for the core parts).

For every confirmed hit in the core-plus-tail sweeps (runs/coretail*, see SRCS), take its labelled
base graph (H, c) and its core set S (parts of size >= 2) and scan n upward from the smallest
possible value: at each n, list EVERY size vector with total n, core sizes >= 2 on S or on an image
of S under the automorphisms of H fixing c, size 1 elsewhere (blowup.reduce_sizes then keeps one
vector per orbit with parts = twin classes; the candidate set is closed under those automorphisms,
so no graph of the family is lost), and evaluate the conjecture on all of them
(blowup.Labelled.batch). The first n with a violation confirmed at 60 digits (structured.classify,
exact ranks; among violators at that n the largest excess first) is the result.

The scan stops at the grid witness's n. With --src (rows added to the existing file) it also stops
below the smallest n already known for that id (results/new_hits.csv and earlier refinements),
since a larger refined witness adds nothing.
The n-range is cut into chunks of about CHUNK vectors, evaluated by a process pool in order.

Output: runs/refine/hits.csv (same columns as the sweeps; collect_new.py reads it).
Usage:
  python -I refine_hits.py                      (all sources; rewrites runs/refine/hits.csv)
  python -I refine_hits.py --src coretail_600   (only that sweep; adds its rows to the file)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import ast
import csv
import math
import multiprocessing as mp
import re
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import blowup as B
import conjectures as C
import structured as S

SWEEPS = ('coretail', 'coretail_big', 'coretail_600')
OUT = os.path.join('runs', 'refine')
COLS = ['id', 'statement', 'n', 'graph', 'float_margin', 'hp_status', 'hp_margin', 'count']
TOL = 1e-9
CHUNK = 200000
KEEP = 200            # violators per chunk sent back to the main process (smallest n, largest excess)


def parse(desc):
    m = re.fullmatch(r'(G\d+[LK]{0,2})(\[.*\])c([01]+)a([\d,]+)', desc)
    edges = tuple(tuple(e) for e in ast.literal_eval(m[2]))
    c = tuple(int(x) for x in m[3])
    a = np.array([int(x) for x in m[4].split(',')], dtype=np.int64)
    return m[1], edges, c, a


def core_orbit(k, edges, c, core):
    """The core set and its images under the automorphisms of H that fix the labelling c."""
    out = set()
    for p in B.automorphisms(k, tuple(edges)):
        if all(c[p[i]] == c[i] for i in range(k)):
            # the size vector a[:, p] puts part p[i]'s size at position i
            out.add(tuple(sorted(i for i in range(k) if p[i] in core)))
    return sorted(out)


def n_count(k, f, n):
    """Number of vectors with total n, f core parts of size >= 2, one core set."""
    N = n - (k - f)
    return math.comb(N - f - 1, f - 1) if N >= 2 * f else 0


def vectors(k, cores, n_lo, n_hi):
    blocks = []
    for S_ in cores:
        f = len(S_)
        for n in range(n_lo, n_hi + 1):
            N = n - (k - f)
            if N < 2 * f:
                continue
            if f == 1:
                mesh = np.array([[N]], dtype=np.int64)
            else:
                g = np.arange(2, N - 2 * (f - 1) + 1, dtype=np.int64)
                mesh = np.stack(np.meshgrid(*([g] * (f - 1)), indexing='ij'), axis=-1).reshape(-1, f - 1)
                last = N - mesh.sum(axis=1)
                ok = last >= 2
                mesh = np.concatenate([mesh[ok], last[ok, None]], axis=1)
            a = np.ones((len(mesh), k), np.int64)
            a[:, list(S_)] = mesh
            blocks.append(a)
    return np.concatenate(blocks) if blocks else np.zeros((0, k), np.int64)


_W = {}


def _init():
    _W['byid'] = {c.id: c for c in C.load_conjectures()}


def _chunk(job):
    cid, name, k, edges, c, cores, n_lo, n_hi = job
    conj = _W['byid'][cid]
    a = B.reduce_sizes(k, edges, c, vectors(k, cores, n_lo, n_hi))
    if not len(a):
        return n_lo, n_hi, 0, []
    G = B.Labelled(k, edges, c, name).batch(a)
    with np.errstate(all='ignore'):
        L, R = conj.sides(G)
        ok = np.isfinite(L) & np.isfinite(R)
        ex = np.where(ok, (L - R) / np.maximum(1, np.maximum(np.abs(L), np.abs(R))), -np.inf)
    v = np.nonzero(ex > TOL)[0]
    n = a.sum(axis=1)
    v = v[np.lexsort((-ex[v], n[v]))][:KEEP]
    return n_lo, n_hi, len(a), [(int(n[j]), float(ex[j]), a[j].tolist()) for j in v]


def chunks(k, cores, n_min, n_max):
    out, lo, tot = [], n_min, 0
    for n in range(n_min, n_max + 1):
        tot += sum(n_count(k, len(S_), n) for S_ in cores)
        if tot >= CHUNK or n == n_max:
            out.append((lo, n))
            lo, tot = n + 1, 0
    return out


def best_known():
    """Smallest n already known per NEW id (results/new_hits.csv and the current refinement file)."""
    best = {}
    for p in (os.path.join('results', 'new_hits.csv'), os.path.join(OUT, 'hits.csv')):
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding='utf-8')):
                if r.get('hp_status', 'violated') == 'violated':
                    i, n = int(r['id']), int(r['n'])
                    best[i] = min(best.get(i, n), n)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', nargs='*', default=list(SWEEPS), help='sweeps under runs/ to refine')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    os.makedirs(OUT, exist_ok=True)
    append = sorted(args.src) != sorted(SWEEPS)
    byid = {c.id: c for c in C.load_conjectures()}
    # a full rerun rewrites the file, so it scans every family up to its grid n (a cap from earlier
    # results could drop the row that holds the smallest witness); --src adds rows and caps the scan
    best = best_known() if append else {}
    rows =[r for s in args.src for p in [os.path.join('runs', s, 'hits.csv')] if os.path.exists(p)
            for r in csv.DictReader(open(p, encoding='utf-8')) if r['hp_status'] == 'violated']
    out = []
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for r in rows:
            cid = int(r['id'])
            conj = byid[cid]
            name, edges, c, a0 = parse(r['graph'])
            k, n0 = len(a0), int(a0.sum())
            core = tuple(i for i in range(k) if a0[i] >= 2)
            cores = core_orbit(k, edges, c, core)
            f = len(core)
            n_max = min(n0, best.get(cid, n0 + 1) - 1)
            if n_max < k + f:
                print(f'#{cid}: grid witness n = {n0}; nothing to scan (already known at n = {best[cid]})',
                      flush=True)
                continue
            lab = B.Labelled(k, edges, c, name)
            jobs = [(cid, name, k, edges, c, cores, lo, hi) for lo, hi in chunks(k, cores, k + f, n_max)]
            t = time.time()
            found, seen = None, 0
            for lo, hi, cnt, viol in pool.imap(_chunk, jobs):
                seen += cnt
                for n, ex, a in viol:
                    status, m = S.classify(conj, lab.sgraph(np.array(a)).hp())
                    if status == 'violated':
                        found = (n, np.array(a), m, sum(1 for x in viol if x[0] == n))
                        break
                if found:
                    break
            if found is None:
                print(f'#{cid}: no violation confirmed for n <= {n_max} (grid witness {n0}; {seen:,} vectors, '
                      f'{time.time() - t:.0f} s)', flush=True)
                continue
            nb, ab, m, cnt_n = found
            print(f'#{cid}: smallest n {nb} (grid witness {n0}), {lab.describe(ab)}, {seen:,} vectors scanned, '
                  f'{cnt_n}{"+" if cnt_n == KEEP else ""} violating at that n, {time.time() - t:.0f} s; '
                  f'{conj.infix}', flush=True)
            out.append(dict(id=cid, statement=conj.infix, n=nb, graph=lab.describe(ab), float_margin='',
                            hp_status='violated', hp_margin=str(m), count=cnt_n))
            best[cid] = min(best.get(cid, nb), nb)
    path = os.path.join(OUT, 'hits.csv')
    if append and os.path.exists(path):
        old = list(csv.DictReader(open(path, encoding='utf-8')))
        keys = {(r['id'], r['graph']) for r in old}
        out = old + [r for r in out if (str(r['id']), r['graph']) not in keys]
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(out)
    print(f'refinement: {len(out)} rows in {path}; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
