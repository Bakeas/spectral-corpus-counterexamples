"""Parse prefix conjectures '<= LHS RHS' and compile them to vectorised margin functions.

margin = RHS - LHS   (negative = violated)

Semantics follow the authors' numeric evaluator (prouveur/evalnum.py):
  * '^' is numpy power with real exponents (negative base ** non-integer -> NaN);
  * log/sqrt/division produce NaN/inf where undefined;
  * max-v / max-v-u: a NaN at any vertex/edge makes the max undefined; +-inf values are allowed
    inside the max (the final value is then checked for finiteness);
  * a graph is SKIPPED (undefined) when LHS or RHS is not finite.

Violation test: (LHS - RHS) > TOL * max(1, |LHS|, |RHS|) with TOL = 1e-9.
For |LHS|, |RHS| <= 1 this is exactly the absolute tolerance 1e-9; for large values it is
relative, because float64 cannot resolve absolute 1e-9 differences between numbers like 1e8.
Every hit must be re-checked in high precision (verify_hp.py) before being believed.
"""
import csv
import numpy as np

TOL = 1e-9

BINARY = {'+', '-', '*', '/', '^'}
UNARY = {'log', 'sqrt'}
ATOM_OF = {
    ('rank', 'Adj'): 'rA', ('rank', 'laplac'): 'rL',
    ('large', 'Adj'): 'l1', ('large-2', 'Adj'): 'l2',
    ('large', 'laplac'): 'mu1', ('large-2', 'laplac'): 'mu2',
    ('sum', 'Adj'): 'sA', ('sum', 'laplac'): 'sL',
}
GLOBAL_ATOMS = {'rA', 'rL', 'l1', 'l2', 'mu1', 'mu2', 'sA', 'sL', 'R', 'rad', 'dia'}


class ParseError(Exception):
    pass


def parse(s):
    """'<= A B' -> ('<=', A, B). Nodes: ('const', x) | ('atom', name) | (op, a, b) | (op, a)
    | ('maxv', body) | ('maxe', body). Local atom names: deg_v, deg_u, temp_v, temp_u, w_ab."""
    toks = s.split()
    pos = 0

    def take():
        nonlocal pos
        if pos >= len(toks):
            raise ParseError(f'unexpected end in {s!r}')
        pos += 1
        return toks[pos - 1]

    def expect(t):
        if take() != t:
            raise ParseError(f'expected {t!r} at token {pos - 1} in {s!r}')

    def matrix():
        t = take()
        if t == 'Adj':
            return 'Adj'
        if t == 'laplac':
            expect('Adj')
            return 'laplac'
        raise ParseError(f'bad matrix {t!r} in {s!r}')

    def vertex():
        t = take()
        if t not in ('u', 'v'):
            raise ParseError(f'expected vertex, got {t!r} in {s!r}')
        return t

    def expr():
        t = take()
        if t in BINARY:
            a = expr()
            return (t, a, expr())
        if t in UNARY:
            return (t, expr())
        if t in ('1', '2'):
            return ('const', float(t))
        if t == 'rank':
            return ('atom', ATOM_OF[('rank', matrix())])
        if t in ('large', 'large-2', 'sum'):
            expect('eigen')
            return ('atom', ATOM_OF[(t, matrix())])
        if t in ('IndRand', 'rad', 'dia'):
            expect('Adj')
            return ('atom', {'IndRand': 'R', 'rad': 'rad', 'dia': 'dia'}[t])
        if t == 'max-v':
            expect('Adj')
            return ('maxv', expr())
        if t == 'max-v-u':
            expect('Adj')
            return ('maxe', expr())
        if t == 'degree':
            return ('atom', 'deg_' + vertex())
        if t == 'temp':
            return ('atom', 'temp_' + vertex())
        if t == 'weight':
            a = vertex()
            return ('atom', 'w_' + a + vertex())
        raise ParseError(f'unknown token {t!r} in {s!r}')

    expect('<=')
    a = expr()
    b = expr()
    if pos != len(toks):
        raise ParseError(f'trailing tokens in {s!r}')
    return ('<=', a, b)


def atoms(e, acc=None):
    acc = set() if acc is None else acc
    if e[0] == 'atom':
        acc.add(e[1])
    elif e[0] != 'const':
        for c in e[1:]:
            atoms(c, acc)
    return acc


# ----------------------------------------------------------------------------------------------
# Code generation. ctx: None = graph level (N,), 'v' = per vertex (N, n), 'e' = per edge (N, E).

_LOCAL = {
    ('v', 'deg_v'): "G['deg']", ('v', 'temp_v'): "G['temp']",
    ('e', 'deg_v'): "G['dv']", ('e', 'deg_u'): "G['du']",
    ('e', 'temp_v'): "G['tdv']", ('e', 'temp_u'): "G['tdu']",
}


def _code(e, ctx):
    t = e[0]
    if t == 'const':
        return repr(e[1])
    if t == 'atom':
        a = e[1]
        if a in GLOBAL_ATOMS:
            return f"G['{a}']" if ctx is None else f"G['{a}'][:, None]"
        if (ctx, a) in _LOCAL:
            return _LOCAL[(ctx, a)]
        if ctx == 'e' and a.startswith('w_'):
            x, y = ("G['du']" if c == 'u' else "G['dv']" for c in a[2:])
            return f"(1.0 / np.sqrt({x} * {y}))"
        raise ParseError(f'local atom {a!r} used outside a suitable binder (ctx={ctx})')
    if t == 'maxv':
        if ctx is not None:
            raise ParseError('nested binders are not supported')
        return f"_maxv({_code(e[1], 'v')}, G)"
    if t == 'maxe':
        if ctx is not None:
            raise ParseError('nested binders are not supported')
        return f"_maxe({_code(e[1], 'e')}, G)"
    if t == 'log':
        return f"np.log({_code(e[1], ctx)})"
    if t == 'sqrt':
        return f"np.sqrt({_code(e[1], ctx)})"
    a, b = _code(e[1], ctx), _code(e[2], ctx)
    if t == '^':
        return f"np.power({a}, {b})"
    return f"({a} {t} {b})"


def _maxv(x, G):
    x = np.broadcast_to(x, G['deg'].shape)
    r = x.max(axis=1)                       # NaN propagates -> undefined, as in the authors' code
    return r


def _maxe(x, G):
    mask = G['emask']
    x = np.broadcast_to(x, mask.shape)
    bad = (np.isnan(x) & mask).any(axis=1)
    r = np.where(mask, x, -np.inf).max(axis=1)
    r[bad] = np.nan
    return r


def prepare(b):
    """Add derived arrays needed by compiled conjectures to a batch-invariant dict (in place)."""
    with np.errstate(all='ignore'):
        n = b['n'][:, None]
        b['temp'] = b['deg'] / (n - b['deg'])
        if 'du' in b:
            b['emask'] = ~np.isnan(b['du'])
            b['tdu'] = b['du'] / (n - b['du'])
            b['tdv'] = b['dv'] / (n - b['dv'])
    return b


class Conjecture:
    __slots__ = ('id', 'prefix', 'infix', 'status', 'ast', 'atoms', 'binder', 'fn', 'src', 'row')

    def __init__(self, cid, prefix, infix='', status='', row=None):
        self.id = int(cid)
        self.prefix = prefix
        self.infix = infix
        self.status = status
        self.row = row
        self.ast = parse(prefix)
        self.atoms = atoms(self.ast)
        self.binder = 'max-v' in prefix
        lhs, rhs = _code(self.ast[1], None), _code(self.ast[2], None)
        self.src = f"lambda G: ({lhs}, {rhs})"
        self.fn = eval(self.src, {'np': np, '_maxv': _maxv, '_maxe': _maxe})

    def sides(self, G):
        """(LHS, RHS) as float arrays of shape (N,)."""
        N = len(G['n'])
        with np.errstate(all='ignore'):
            L, R = self.fn(G)
        return (np.broadcast_to(np.asarray(L, dtype=float), (N,)),
                np.broadcast_to(np.asarray(R, dtype=float), (N,)))

    def evaluate(self, G, tol=TOL):
        """Return (margin, ok, violated): margin = RHS - LHS, ok = both sides finite."""
        L, R = self.sides(G)
        with np.errstate(all='ignore'):
            ok = np.isfinite(L) & np.isfinite(R)
            margin = R - L
            scale = np.maximum(1.0, np.maximum(np.abs(L), np.abs(R)))
            violated = ok & (-margin > tol * scale)
        return margin, ok, violated

    def __repr__(self):
        return f'Conjecture({self.id}: {self.infix or self.prefix})'


def scan(conjs, G, tol=TOL, max_hits=50):
    """Evaluate many conjectures on one prepared batch G.

    Returns {id: dict(ok=#defined graphs, viol=#violations, worst=max normalised (LHS-RHS),
    worst_idx=graph index of worst, worst_raw=LHS-RHS there, hits=[(graph index, margin), ...])}.
    Normalised excess = (LHS - RHS) / max(1, |LHS|, |RHS|); a violation means worst > tol.
    """
    out = {}
    with np.errstate(all='ignore'):
        for c in conjs:
            L, R = c.sides(G)
            ok = np.isfinite(L) & np.isfinite(R)
            ex = L - R
            norm = np.where(ok, ex / np.maximum(1.0, np.maximum(np.abs(L), np.abs(R))), -np.inf)
            viol = norm > tol
            i = int(norm.argmax()) if len(norm) else -1
            exr = np.where(ok, ex, -np.inf)
            j = int(exr.argmax()) if len(exr) else -1
            nv = int(viol.sum())
            hits = []
            if nv:
                idx = np.nonzero(viol)[0]
                idx = idx[np.argsort(-norm[idx])][:max_hits]
                hits = [(int(k), float(-ex[k])) for k in idx]
            out[c.id] = dict(ok=int(ok.sum()), viol=nv, worst=float(norm[i]) if i >= 0 else -np.inf,
                             worst_idx=i, worst_raw=float(ex[i]) if i >= 0 else -np.inf,
                             max_raw=float(exr[j]) if j >= 0 else -np.inf, max_raw_idx=j, hits=hits)
    return out


INDEX_CSV = 'data/preuves/preuves_spectrales/index_conjectures.csv'

STATUS_EN = {
    'démontrée': 'proved', 'conditionnelle': 'conditional', 'ouverte': 'open',
    'non définie': 'undefined', 'réfutée (base de graphes)': 'refuted-db',
    'réfutée (grands graphes)': 'refuted-large', 'réfutée (asymptotiquement)': 'refuted-asymptotic',
}


def load_index(path=INDEX_CSV):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def load_conjectures(path=INDEX_CSV, status='open'):
    """Compile all conjectures with the given English status (or a set of statuses)."""
    want = {status} if isinstance(status, str) else set(status)
    out = []
    for r in load_index(path):
        st = STATUS_EN.get(r['statut'], r['statut'])
        if st in want:
            out.append(Conjecture(r['id'], r['formule_prefixe'], r['enonce'], st, r))
    return out
