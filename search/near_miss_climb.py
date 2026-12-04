"""Near-miss climb: hill-climb the part sizes of the structured graphs that came closest to violating
a still-open conjecture (and, with --shrink-new, shrink the witnesses of the NEW ids).

Targets: the open conjectures that are neither in data/known_refuted.csv nor in results/new_hits.csv
whose best normalised excess (LHS - RHS) / max(1, |LHS|, |RHS|) over the structured sweeps
(SOURCES: runs/<sweep>/closest.csv, one closest graph per conjecture and sweep) lies in
(LO, -TIGHT]. Excess above -TIGHT means equality on some graph (tight, e.g. stars), not a near miss.
The starting graphs of a target are its closest graphs from the different sweeps with excess > LO,
best first, at most STARTS of them.

Climb (per starting graph): a graph is a labelled base graph (H, c) with part sizes a (a part is a
clique or an independent set of twins; blowup.Labelled), so the search space is the size vector a,
with parts >= 1 and at most NMAX vertices. Partial-join graphs (descriptions ending in +P i or
+M i j, pjoin_sweep.py) are evaluated with structured.batch instead; their sizes keep the
constraint of the modification (+M i j: a_j = a_i). Each round evaluates, for every vector in the
beam, the moves
  * one part: a_i + d for d in +-1, 2, 3, 5, 10, 20, 50, 100 and a_i * 0.5, 0.8, 1.25, 2;
  * transfers: t = 1, 3, 10 vertices from part i to part j;
  * scaling every part of size >= 2 by 0.7, 0.9, 1.1, 1.3, 1.6,
(blowup.Labelled.batch, the quotient evaluator: the cost does not depend on n) and keeps the BEAM
best vectors by excess (elitist). It stops after PATIENCE rounds without improvement or MAX_ROUNDS.
If some vector violates (excess > 1e-9), the violators are then shrunk (moves that do not raise n,
beam over the violators with the smallest n), and the smallest violator is confirmed at 60 digits
(structured.classify, exact ranks; the next one is tried if needed).

--shrink-new: for every id in results/new_hits.csv, the starting graphs are its witness and its
closest graphs from every structured sweep (runs/pjoin included) with excess > LO; output in
runs/climb_new/hits.csv (collect_new.py reads it and re-verifies on the explicit matrix).

Output: runs/climb/results.jsonl (one line per target, resumable), runs/climb/hits.csv (columns of
refine_hits.py, read by collect_new.py), runs/climb/summary.json.
Usage:
  python -I near_miss_climb.py --select                     (count targets)
  python -I near_miss_climb.py --test 68455 629812 --exclude pendant mixed_pendant
  python -I near_miss_climb.py --bench 80                   (80 random targets, estimate the run)
  python -I near_miss_climb.py --workers 8                  (full run, resumable)
  python -I near_miss_climb.py --shrink-new --workers 8     (smaller witnesses for the NEW ids)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import ast
import csv
import json
import multiprocessing as mp
import re
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import blowup as B
import conjectures as C
import structured as S
from refine_hits import parse, COLS, TOL

SOURCES = ('blowup', 'coretail', 'coretail_big', 'coretail_600', 'pendant', 'mixed_pendant')
SHRINK_SOURCES = SOURCES + ('pjoin',)
OUT = os.path.join('runs', 'climb')
OUT_NEW = os.path.join('runs', 'climb_new')
LO, TIGHT = -1e-2, 1e-12
STARTS = 3
NMAX = 1000
BEAM = 8
PATIENCE = 8
MAX_ROUNDS = 300
SHRINK_BEAM = 12
CONFIRM = 40
ADD = (1, 2, 3, 5, 10, 20, 50, 100)
MUL = (0.5, 0.8, 1.25, 2.0)
MOVE = (1, 3, 10)
SCALE = (0.7, 0.9, 1.1, 1.3, 1.6)


# ------------------------------------------------------------------------------ graphs
class PJLab:
    """A partial-join family (pjoin_sweep): base (H, c), sizes a on the k parts, one modification
    P i (a matched pendant copy of part i) or M i j (a perfect matching between parts i and j,
    a_i = a_j). Same interface as blowup.Labelled plus project() and nverts()."""

    def __init__(self, name, edges, c, mod):
        self.name, self.edges, self.c, self.mod = name, tuple(edges), tuple(c), mod
        self.k = len(c)

    def sgraph(self, a):
        sizes = [int(x) for x in a]
        cl = list(self.c)
        rel = {tuple(e): 'J' for e in self.edges}
        if self.mod[0] == 'P':
            sizes.append(sizes[self.mod[1]])
            cl.append(0)
            rel[(self.mod[1], self.k)] = 'M'
        else:
            rel[(self.mod[1], self.mod[2])] = 'M'
        return S.SGraph(sizes, cl, rel)

    def batch(self, A):
        return S.batch([self.sgraph(a) for a in A])

    def project(self, A):
        if self.mod[0] == 'M':
            A = A.copy()
            A[:, self.mod[2]] = A[:, self.mod[1]]
            A = A[A[:, self.mod[1]] >= 2]
        else:
            A = A[A[:, self.mod[1]] >= 2]
        return A

    def nverts(self, A):
        n = A.sum(axis=1)
        return n + A[:, self.mod[1]] if self.mod[0] == 'P' else n

    def describe(self, a):
        m = f"P{self.mod[1]}" if self.mod[0] == 'P' else f"M{self.mod[1]}{self.mod[2]}"
        return f"{self.name}{list(self.edges)}c{''.join(map(str, self.c))}a{','.join(str(int(x)) for x in a)}+{m}"


def make_lab(desc):
    """(evaluator, a0) for a structured description (blow-up, core-plus-tail, pendant, or partial join)."""
    m = re.fullmatch(r'(G\d+[LK]{0,2})(\[.*\])c([01]+)a([\d,]+)(?:\+([PM])(\d)(\d)?)?', desc)
    edges = tuple(tuple(e) for e in ast.literal_eval(m[2]))
    c = tuple(int(x) for x in m[3])
    a0 = np.array([int(x) for x in m[4].split(',')], dtype=np.int64)
    if m[5]:
        mod = ('P', int(m[6])) if m[5] == 'P' else ('M', int(m[6]), int(m[7]))
        return PJLab(m[1], edges, c, mod), a0
    return B.Labelled(len(a0), edges, c, m[1]), a0


def nverts(lab, A):
    return lab.nverts(A) if hasattr(lab, 'nverts') else A.sum(axis=1)


# ------------------------------------------------------------------------------ targets
def _known_new():
    known = {r['id'] for r in csv.DictReader(open(os.path.join('data', 'known_refuted.csv'), encoding='utf-8'))}
    new = set()
    p = os.path.join('results', 'new_hits.csv')
    if os.path.exists(p):
        new = {r['id'] for r in csv.DictReader(open(p, encoding='utf-8'))}
    return known, new


def closest_starts(sources, ids=None, exclude=(), pjoin=False):
    """{id: [(excess, source, description), ...]} best first, from runs/<source>/closest.csv."""
    starts = {}
    for s in sources:
        p = os.path.join('runs', s, 'closest.csv')
        if s in exclude or not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, encoding='utf-8')):
            i = r['conjecture_id']
            if (ids is not None and i not in ids) or not r.get('normalised_excess') or not r.get('graph'):
                continue
            if '+' in r['graph'] and not pjoin:
                continue
            starts.setdefault(i, []).append((float(r['normalised_excess']), s, r['graph']))
    return {i: sorted(v, reverse=True) for i, v in starts.items()}


def select(exclude=()):
    known, new = _known_new()
    open_ids = {str(c.id) for c in C.load_conjectures()}
    out = {}
    for i, st in closest_starts(SOURCES, exclude=exclude).items():
        if i in known or i in new or i not in open_ids:
            continue
        if LO < st[0][0] <= -TIGHT:
            out[int(i)] = [x for x in st if x[0] > LO][:STARTS]
    return out


# ------------------------------------------------------------------------------ search
def excess(conj, lab, a):
    G = lab.batch(a)
    with np.errstate(all='ignore'):
        L, R = conj.sides(G)
        ok = np.isfinite(L) & np.isfinite(R)
        if 'connected' in G:
            ok &= G['connected'].astype(bool)
        return np.where(ok, (L - R) / np.maximum(1, np.maximum(np.abs(L), np.abs(R))), -np.inf)


def moves(a, grow=True):
    """Candidate vectors around a (2-D array); grow=False keeps only moves that do not raise n."""
    k = len(a)
    out = []
    for i in range(k):
        for d in ADD:
            for sg in ((1, -1) if grow else (-1,)):
                b = a.copy()
                b[i] += sg * d
                out.append(b)
        for m in MUL:
            if grow or m < 1:
                b = a.copy()
                b[i] = int(round(a[i] * m))
                out.append(b)
    for i in range(k):
        for j in range(k):
            if i != j:
                for t in MOVE:
                    b = a.copy()
                    b[i] -= t
                    b[j] += t
                    out.append(b)
    big = a >= 2
    if big.any():
        for m in SCALE:
            if grow or m < 1:
                b = a.copy()
                b[big] = np.maximum(2, np.round(a[big] * m)).astype(np.int64)
                out.append(b)
    out = np.array(out, np.int64)
    return out[(out >= 1).all(axis=1)]


def candidates(lab, vectors, seen, grow=True, nmax=None):
    cand = np.concatenate([moves(np.array(v, np.int64), grow) for v in vectors])
    if hasattr(lab, 'project'):
        cand = lab.project(cand)
    if len(cand):
        cand = cand[nverts(lab, cand) <= (nmax or NMAX)]
    if len(cand):
        cand = np.unique(cand, axis=0)
        cand = cand[np.array([tuple(x) not in seen for x in cand], bool)]
    for x in cand:
        seen.add(tuple(x))
    return cand


def climb(conj, lab, a0):
    """Returns (best excess, best vector, rounds, violators [(n, excess, vector)], seen)."""
    e0 = float(excess(conj, lab, a0[None, :])[0])
    beam = [(e0, tuple(a0))]
    seen = {tuple(a0)}
    best, stall, rounds, viol = e0, 0, 0, []
    if e0 > TOL:
        viol.append((int(nverts(lab, a0[None, :])[0]), e0, tuple(a0)))
    while stall < PATIENCE and rounds < MAX_ROUNDS and not viol:
        rounds += 1
        cand = candidates(lab, [v for _, v in beam], seen)
        if not len(cand):
            break
        ex = excess(conj, lab, cand)
        top = np.argsort(-ex)[:BEAM]
        beam = sorted(beam + [(float(ex[j]), tuple(cand[j])) for j in top], reverse=True)[:BEAM]
        v = np.nonzero(ex > TOL)[0]
        n = nverts(lab, cand)
        viol += [(int(n[j]), float(ex[j]), tuple(cand[j])) for j in v]
        if beam[0][0] > best + 1e-12 * max(1.0, abs(best)):
            best, stall = beam[0][0], 0
        else:
            stall += 1
    return best, beam[0][1], rounds, viol, seen


def shrink(conj, lab, viol, seen):
    viol = sorted(viol, key=lambda p: (p[0], -p[1]))
    beam = viol[:SHRINK_BEAM]
    best_n, stall = beam[0][0], 0
    allv = list(viol)
    while stall < 4:
        cand = candidates(lab, [v for _, _, v in beam], seen, grow=False, nmax=10 ** 9)
        if not len(cand):
            break
        ex = excess(conj, lab, cand)
        v = np.nonzero(ex > TOL)[0]
        if not len(v):
            break
        n = nverts(lab, cand)
        order = v[np.lexsort((-ex[v], n[v]))][:SHRINK_BEAM]
        beam = [(int(n[j]), float(ex[j]), tuple(cand[j])) for j in order]
        allv += beam
        if beam[0][0] < best_n:
            best_n, stall = beam[0][0], 0
        else:
            stall += 1
    return sorted(allv, key=lambda p: (p[0], -p[1]))


_W = {}


def _init():
    _W['byid'] = {c.id: c for c in C.load_conjectures()}


def _target(job):
    cid, starts = job[0], job[1]
    all_starts = len(job) > 2 and job[2]           # --shrink-new: try every start, keep the smallest hit
    t0 = time.time()
    conj = _W['byid'][cid]
    res = dict(id=cid, statement=conj.infix, start_excess=starts[0][0], runs=[])
    for e_start, src, desc in starts:
        lab, a0 = make_lab(desc)
        best, bvec, rounds, viol, seen = climb(conj, lab, a0)
        run = dict(source=src, start=desc, start_excess=e_start, best_excess=best,
                   best=lab.describe(np.array(bvec)), rounds=rounds, evaluated=len(seen))
        if viol:
            for n, ex, a in shrink(conj, lab, viol, seen)[:CONFIRM]:
                status, m = S.classify(conj, lab.sgraph(np.array(a)).hp())
                if status == 'violated':
                    run['hit'] = dict(n=n, graph=lab.describe(np.array(a)), hp_margin=str(m), float_excess=ex)
                    break
            else:
                run['unconfirmed'] = len(viol)
        res['runs'].append(run)
        if 'hit' in run and not all_starts:
            break
    res['best_excess'] = max(r['best_excess'] for r in res['runs'])
    res['secs'] = time.time() - t0
    return res


def write_hits(path_jsonl, out_dir):
    best = {}
    for line in open(path_jsonl, encoding='utf-8'):
        r = json.loads(line)
        for run in r['runs']:
            h = run.get('hit')
            if h and (r['id'] not in best or (h['n'], float(h['hp_margin']), h['graph'])
                      < (best[r['id']]['n'], float(best[r['id']]['hp_margin']), best[r['id']]['graph'])):
                best[r['id']] = dict(id=r['id'], statement=r['statement'], n=h['n'], graph=h['graph'],
                                     float_margin=h['float_excess'], hp_status='violated', hp_margin=h['hp_margin'],
                                     count='')
    with open(os.path.join(out_dir, 'hits.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(sorted(best.values(), key=lambda x: x['id']))
    return best


def shrink_new(workers):
    """Smaller witnesses for the NEW ids: start from each witness and from every closest graph."""
    t0 = time.time()
    rows = list(csv.DictReader(open(os.path.join('results', 'new_hits.csv'), encoding='utf-8')))
    ids = {r['id'] for r in rows}
    cl = closest_starts(SHRINK_SOURCES, ids=ids, pjoin=True)
    jobs = []
    for r in rows:
        st = [(1.0, 'witness', r['witness'])] + [x for x in cl.get(r['id'], []) if x[0] > LO and x[2] != r['witness']]
        jobs.append((int(r['id']), st, True))
    os.makedirs(OUT_NEW, exist_ok=True)
    path = os.path.join(OUT_NEW, 'results.jsonl')
    old = {int(r['id']): int(r['n']) for r in rows}
    with mp.Pool(workers, initializer=_init) as pool, open(path, 'w', encoding='utf-8') as fh:
        for r in pool.imap_unordered(_target, jobs, chunksize=1):
            fh.write(json.dumps(r) + '\n')
            hs = [run['hit'] for run in r['runs'] if 'hit' in run]
            b = min(hs, key=lambda h: (h['n'], float(h['hp_margin']))) if hs else None
            tag = f'n {old[r["id"]]} -> {b["n"]}' if b else 'no confirmed violator'
            print(f'#{r["id"]}: {tag} ({len(r["runs"])} starts, {r["secs"]:.0f} s) {r["statement"]}', flush=True)
    best = write_hits(path, OUT_NEW)
    better = sum(1 for i, h in best.items() if h['n'] < old[i])
    print(f'shrink-new: {len(rows)} ids, {len(best)} with a confirmed witness, {better} smaller than in results; '
          f'{time.time() - t0:.0f} s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', action='store_true')
    ap.add_argument('--test', type=int, nargs='*')
    ap.add_argument('--exclude', nargs='*', default=[], help='sweeps not used as starting points (tests)')
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--shrink-new', action='store_true')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    t0 = time.time()
    if args.shrink_new:
        shrink_new(args.workers)
        return
    if args.test:
        _init()
        byid = _W['byid']
        cl = closest_starts(SOURCES, ids={str(i) for i in args.test}, exclude=args.exclude)
        for cid in args.test:
            res = _target((cid, cl[str(cid)][:STARTS]))
            print(f'#{cid} {byid[cid].infix} ({res["secs"]:.1f} s)')
            for run in res['runs']:
                print(f'  from {run["source"]} excess {run["start_excess"]:.3g} -> {run["best_excess"]:.3g} '
                      f'({run["rounds"]} rounds, {run["evaluated"]:,} vectors) best {run["best"]}')
                if 'hit' in run:
                    print(f'    HIT n = {run["hit"]["n"]}, 60-digit margin {float(run["hit"]["hp_margin"]):.4g}, {run["hit"]["graph"]}')
        return
    targets = select(args.exclude)
    os.makedirs(OUT, exist_ok=True)
    bins = [(-1e-6, -TIGHT), (-1e-3, -1e-6), (LO, -1e-3)]
    print(f'targets: {len(targets)} ('
          + ', '.join(f'{sum(1 for v in targets.values() if lo < v[0][0] <= hi)} in ({lo:g}, {hi:g}]' for lo, hi in bins)
          + f'); starting graphs {sum(len(v) for v in targets.values())} ({time.time() - t0:.0f} s)', flush=True)
    if args.select:
        return
    jobs = sorted(targets.items())
    if args.bench:
        rng = np.random.default_rng(0)
        pick = [jobs[i] for i in rng.choice(len(jobs), size=min(args.bench, len(jobs)), replace=False)]
        tb = time.time()
        with mp.Pool(args.workers, initializer=_init) as pool:
            res = pool.map(_target, pick, chunksize=1)
        wall = time.time() - tb
        cpu = sum(r['secs'] for r in res)
        hits = sum(1 for r in res for run in r['runs'] if 'hit' in run)
        up = sum(1 for r in res if r['best_excess'] > r['start_excess'] + 1e-12)
        print(f'bench: {len(pick)} targets, wall {wall:.0f} s with {args.workers} workers, cpu {cpu:.0f} s '
              f'(mean {cpu / len(pick):.1f} s, max {max(r["secs"] for r in res):.0f} s); excess raised for {up}, '
              f'confirmed hits {hits}')
        print(f'estimated full run: {len(jobs) * wall / len(pick) / 3600:.2f} h', flush=True)
        for r in sorted(res, key=lambda r: -r['best_excess'])[:8]:
            print(f'  #{r["id"]} {r["start_excess"]:.3g} -> {r["best_excess"]:.3g} {r["statement"]}')
        return
    path = os.path.join(OUT, 'results.jsonl')
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)['id'] for line in open(path, encoding='utf-8')}
    todo = [j for j in jobs if j[0] not in done]
    print(f'{len(todo)} targets to do ({len(done)} done); {args.workers} workers', flush=True)
    t1, nh = time.time(), 0
    with mp.Pool(args.workers, initializer=_init) as pool, open(path, 'a', encoding='utf-8') as fh:
        for q, r in enumerate(pool.imap_unordered(_target, todo, chunksize=1), 1):
            fh.write(json.dumps(r) + '\n')
            fh.flush()
            for run in r['runs']:
                if 'hit' in run:
                    nh += 1
                    print(f'  HIT #{r["id"]} n = {run["hit"]["n"]} margin {float(run["hit"]["hp_margin"]):.4g} '
                          f'{r["statement"]}', flush=True)
            if q % 100 == 0:
                print(f'  {q}/{len(todo)} targets, {nh} hits, {(time.time() - t1) / 60:.1f} min', flush=True)
    best = write_hits(path, OUT)
    rows = [json.loads(line) for line in open(path, encoding='utf-8')]
    json.dump(dict(targets=len(rows), hits=sorted(best), raised=sum(1 for r in rows if r['best_excess'] > r['start_excess'] + 1e-12),
                   minutes=(time.time() - t0) / 60), open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    print(f'climb done: {len(rows)} targets, {len(best)} ids with a confirmed violation; {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
