"""Blow-up sweep: every remaining open conjecture on every twin-class blow-up H[c; a] of a connected
base graph H with k <= 5 vertices (see blowup.py), with n up to a limit per k.

Remaining = open in index_conjectures.csv and not in data/known_refuted.csv.

Work is split into units (one labelled base graph (H, c) and a range of n, or a slice of one n),
processed in parallel, smallest n first. The main process keeps, per conjecture, the closest
approach (max of (LHS - RHS) / max(1, |LHS|, |RHS|)) and the violations (smallest n, and largest
excess); it checkpoints to --out every few minutes, so rerunning the same command resumes.

Outputs in --out (default runs/blowup):
  plan.json        the units (k, base, c, n range or slice) and their graph counts
  state.npz/.json  checkpoint
  closest.csv      per conjecture: normalised excess, LHS - RHS, the closest graph (description, n)
  hits.csv         per violated conjecture: smallest-n violating graph and the largest-excess one,
                   with the 60-digit status (structured.py, exact ranks)
  summary.json

Usage:
  python -I blowup_sweep.py --nmax 200 200 200 100 40 --plan          (count graphs only)
  python -I blowup_sweep.py --nmax 200 200 200 100 40 --bench 40      (time 40 sampled units)
  python -I blowup_sweep.py --nmax 200 200 200 100 40 --workers 12    (full run)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import csv
import json
import math
import time
import multiprocessing as mp

import numpy as np

UNIT_TARGET = 60000
TOL = 1e-9


ALL_OPEN = False


def remaining_ids():
    import conjectures as C
    known = set()
    p = os.path.join('data', 'known_refuted.csv')
    if os.path.exists(p) and not ALL_OPEN:
        known = {int(r['id']) for r in csv.DictReader(open(p, encoding='utf-8'))}
    return [c.id for c in C.load_conjectures() if c.id not in known]


# ------------------------------------------------------------------------------ plan
def make_plan(nmax_by_k):
    import blowup as B
    units = []
    for bi, (name, k, edges) in enumerate(B.base_graphs()):
        nmax = nmax_by_k[k - 1]
        for c in B.labellings(k, edges):
            if k == 1 and c != (1,):
                continue
            n, acc, lo = max(2, k), 0, None
            while n <= nmax:
                comp = math.comb(n - 1, k - 1)
                if comp > UNIT_TARGET:
                    if lo is not None:
                        units.append(dict(k=k, base=bi, c=c, n0=lo, n1=n - 1, s=0, ns=1))
                        lo, acc = None, 0
                    ns = math.ceil(comp / UNIT_TARGET)
                    for s in range(ns):
                        units.append(dict(k=k, base=bi, c=c, n0=n, n1=n, s=s, ns=ns))
                else:
                    if lo is None:
                        lo = n
                    acc += comp
                    if acc >= UNIT_TARGET:
                        units.append(dict(k=k, base=bi, c=c, n0=lo, n1=n, s=0, ns=1))
                        lo, acc = None, 0
                n += 1
            if lo is not None:
                units.append(dict(k=k, base=bi, c=c, n0=lo, n1=nmax, s=0, ns=1))
    units.sort(key=lambda u: (u['n0'], u['k'], u['base'], u['c'], u['s']))
    for i, u in enumerate(units):
        u['id'] = i
        u['c'] = list(u['c'])
    return units


def unit_sizes(u):
    import blowup as B
    name, k, edges = B.base_graphs()[u['base']]
    a = B.enumerate_sizes(k, edges, tuple(u['c']), u['n1'], u['n0'])
    if u['ns'] > 1:
        step = math.ceil(len(a) / u['ns'])
        a = a[u['s'] * step:(u['s'] + 1) * step]
    return B.Labelled(k, edges, tuple(u['c']), name), a


# ------------------------------------------------------------------------------ worker
_W = {}


def _init(ids):
    import conjectures as C
    keep = set(ids)
    _W['conjs'] = [c for c in C.load_conjectures() if c.id in keep]


def run_unit(u):
    t0 = time.time()
    lab, a = unit_sizes(u)
    conjs = _W['conjs']
    nc = len(conjs)
    best = np.full(nc, -np.inf)
    best_raw = np.full(nc, -np.inf)
    best_row = np.full(nc, -1, dtype=np.int64)
    hits = []
    if len(a):
        G = lab.batch(a)
        n = G['n']
        with np.errstate(all='ignore'):
            for j, c in enumerate(conjs):
                L, R = c.sides(G)
                ok = np.isfinite(L) & np.isfinite(R)
                ex = L - R
                norm = np.where(ok, ex / np.maximum(1.0, np.maximum(np.abs(L), np.abs(R))), -np.inf)
                i = int(norm.argmax())
                best[j], best_raw[j], best_row[j] = norm[i], ex[i], i
                if norm[i] > TOL:
                    v = np.nonzero(norm > TOL)[0]
                    small = v[np.lexsort((-norm[v], n[v]))[0]]
                    hits.append((j, int(len(v)), int(small), float(norm[small]), float(-ex[small]),
                                 float(L[small]), float(R[small]), i, float(norm[i]), float(-ex[i])))
    return dict(id=u['id'], graphs=int(len(a)), best=best, best_raw=best_raw, best_row=best_row,
                hits=hits, secs=time.time() - t0)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmax', type=int, nargs=5, default=[200, 200, 200, 100, 40],
                    help='largest n for k = 1, 2, 3, 4, 5')
    ap.add_argument('--out', default=os.path.join('runs', 'blowup'))
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--all-open', action='store_true', help='test mode: include the known conjectures')
    args = ap.parse_args()
    global ALL_OPEN
    ALL_OPEN = args.all_open
    sys.stdout.reconfigure(encoding='utf-8')
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    units = make_plan(args.nmax)
    if args.plan or args.bench:
        import blowup as B
        with mp.Pool(args.workers) as pool:
            counts = pool.map(_count, units, chunksize=8)
        for u, cnt in zip(units, counts):
            u['graphs'] = cnt
        tot = {}
        for u in units:
            tot[u['k']] = tot.get(u['k'], 0) + u['graphs']
        print(f'units {len(units)}; graphs per k: {tot}; total {sum(tot.values()):,} ({time.time() - t0:.0f} s)')
        json.dump(dict(nmax=args.nmax, units=units), open(os.path.join(args.out, 'plan.json'), 'w'))
        if args.bench:
            ids = remaining_ids()
            rng = np.random.default_rng(0)
            big = [u for u in units if u['graphs'] > 0]
            pick = [big[i] for i in rng.choice(len(big), size=min(args.bench, len(big)), replace=False)]
            tb = time.time()
            with mp.Pool(args.workers, initializer=_init, initargs=(ids,)) as pool:
                pool.map(_noop, range(args.workers))
                tb = time.time()
                res = pool.map(run_unit, pick, chunksize=1)
            wall = time.time() - tb
            g = sum(r['graphs'] for r in res)
            cpu = sum(r['secs'] for r in res)
            print(f'bench: {len(pick)} units, {g:,} graphs, wall {wall:.1f} s with {args.workers} workers '
                  f'-> {g / wall:,.0f} graphs/s; per worker {g / cpu:,.0f} graphs/s')
            total = sum(u['graphs'] for u in units)
            print(f'estimated full run: {total / (g / wall) / 3600:.2f} h')
        return

    sweep(units, args)


def _noop(_):
    return 0


def _count(u):
    return int(len(unit_sizes(u)[1]))


def sweep(units, args):
    import conjectures as C
    import blowup as B
    import structured as S
    ids = remaining_ids()
    nc = len(ids)
    st_json = os.path.join(args.out, 'state.json')
    st_npz = os.path.join(args.out, 'state.npz')
    if os.path.exists(st_json):
        st = json.load(open(st_json))
        assert st['ids'] == ids and st['nmax'] == args.nmax, 'state from another configuration'
        z = np.load(st_npz)
        best, best_raw, best_unit, best_row = z['best'], z['best_raw'], z['best_unit'], z['best_row']
        done = set(st['done'])
        hits = {int(k): v for k, v in st['hits'].items()}
        graphs = st['graphs']
        print(f'resuming: {len(done)} units done, {graphs:,} graphs')
    else:
        best = np.full(nc, -np.inf)
        best_raw = np.full(nc, -np.inf)
        best_unit = np.full(nc, -1, dtype=np.int64)
        best_row = np.full(nc, -1, dtype=np.int64)
        done, hits, graphs = set(), {}, 0

    def save():
        np.savez(st_npz, best=best, best_raw=best_raw, best_unit=best_unit, best_row=best_row)
        json.dump(dict(ids=ids, nmax=args.nmax, done=sorted(done), hits={str(k): v for k, v in hits.items()},
                       graphs=graphs), open(st_json + '.tmp', 'w'))
        os.replace(st_json + '.tmp', st_json)

    todo = [u for u in units if u['id'] not in done]
    print(f'{len(units)} units, {len(todo)} to do; {nc} conjectures; {args.workers} workers', flush=True)
    t0 = time.time()
    last = time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(ids,)) as pool:
        for r in pool.imap_unordered(run_unit, todo, chunksize=1):
            uid = r['id']
            better = r['best'] > best
            best[better] = r['best'][better]
            best_raw[better] = r['best_raw'][better]
            best_unit[better] = uid
            best_row[better] = r['best_row'][better]
            for (j, cnt, row, nrm, mg, L, R, wrow, wnrm, wmg) in r['hits']:
                cid = ids[j]
                u = units[uid]
                h = hits.get(cid)
                n_small = None
                if h is None:
                    hits[cid] = h = dict(count=0, small=None, worst=None)
                h['count'] += cnt
                cand = [uid, row, nrm, mg, L, R]
                if h['small'] is None or (u['n0'], -nrm) < (units[h['small'][0]]['n0'], -h['small'][2]):
                    h['small'] = cand      # resolved exactly (true n) at the end
                    h.setdefault('cands', []).append(cand)
                else:
                    h.setdefault('cands', []).append(cand)
                h['cands'] = sorted(h['cands'], key=lambda x: units[x[0]]['n0'])[:6]
                if h['worst'] is None or wnrm > h['worst'][2]:
                    h['worst'] = [uid, wrow, wnrm, wmg]
            done.add(uid)
            graphs += r['graphs']
            if time.time() - last > 120:
                save()
                last = time.time()
                el = time.time() - t0
                frac = len(done) / len(units)
                print(f'  {len(done)}/{len(units)} units, {graphs:,} graphs, {len(hits)} conjectures violated, '
                      f'{el / 60:.1f} min', flush=True)
    save()
    print(f'sweep done: {graphs:,} graphs, {len(hits)} conjectures violated, {(time.time() - t0) / 60:.1f} min',
          flush=True)
    finish(units, ids, best, best_raw, best_unit, best_row, hits, graphs, args)


def finish(units, ids, best, best_raw, best_unit, best_row, hits, graphs, args):
    """Resolve graph descriptions, re-check violations at 60 digits, write the CSV outputs."""
    import conjectures as C
    import structured as S
    byid = {c.id: c for c in C.load_conjectures()}
    cache = {}

    def graph(uid, row):
        if uid not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[uid] = unit_sizes(units[uid])
        lab, a = cache[uid]
        return lab, a[row]

    # closest approach per conjecture
    order = np.argsort(best_unit)
    rows = []
    for j in order:
        if best_unit[j] < 0:
            rows.append((ids[j], '', '', '', ''))
            continue
        lab, a = graph(int(best_unit[j]), int(best_row[j]))
        rows.append((ids[j], best[j], best_raw[j], lab.describe(a), int(a.sum())))
    rows.sort(key=lambda r: r[0])
    with open(os.path.join(args.out, 'closest.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['conjecture_id', 'statement', 'normalised_excess', 'lhs_minus_rhs', 'graph', 'n'])
        for cid, nrm, raw, desc, n in rows:
            w.writerow([cid, byid[cid].infix, nrm, raw, desc, n])
    # near-equality: best graph within 1e-12 of violation -> 60-digit status
    near = []
    for j in np.nonzero((best > -1e-12) & (best <= TOL))[0]:
        lab, a = graph(int(best_unit[j]), int(best_row[j]))
        status, m = S.classify(byid[ids[j]], lab.sgraph(a).hp())
        if status == 'violated':
            near.append(ids[j])
            hits.setdefault(ids[j], dict(count=0, small=[int(best_unit[j]), int(best_row[j]), float(best[j]),
                                                         float(-best_raw[j]), None, None], worst=None, cands=[]))
    print(f'near-equality best graphs violated at 60 digits: {len(near)} {near[:20]}')
    # hits: smallest n confirmed at 60 digits
    out = []
    for cid, h in sorted(hits.items()):
        c = byid[cid]
        cands = h.get('cands') or [h['small']]
        tried = []
        for cand in sorted(cands, key=lambda x: (int(graph(x[0], x[1])[1].sum()), -x[2])):
            lab, a = graph(cand[0], cand[1])
            g = lab.sgraph(a)
            status, m = S.classify(c, g.hp())
            tried.append((g.n, status))
            if status == 'violated':
                out.append(dict(id=cid, statement=c.infix, n=g.n, graph=lab.describe(a), float_margin=cand[3],
                                hp_status=status, hp_margin=str(m), count=h['count'],
                                worst_graph=lab.describe(graph(h['worst'][0], h['worst'][1])[1]) if h['worst'] else '',
                                worst_norm=h['worst'][2] if h['worst'] else ''))
                break
        else:
            out.append(dict(id=cid, statement=c.infix, n='', graph='', float_margin='', hp_status='not confirmed',
                            hp_margin=str(tried), count=h['count'], worst_graph='', worst_norm=''))
    with open(os.path.join(args.out, 'hits.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['id', 'statement', 'n', 'graph', 'float_margin', 'hp_status', 'hp_margin',
                                           'count', 'worst_graph', 'worst_norm'])
        w.writeheader()
        w.writerows(out)
    conf = [o for o in out if o['hp_status'] == 'violated']
    json.dump(dict(graphs=graphs, units=len(units), conjectures=len(ids), violated_float=len(hits),
                   confirmed=len(conf), confirmed_ids=[o['id'] for o in conf]),
              open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)
    print(f'hits: {len(hits)} conjectures violated in float, {len(conf)} confirmed at 60 digits')


if __name__ == '__main__':
    main()
