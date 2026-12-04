"""Run the three independent checks on every row of data/counterexamples.csv and print PASS/FAIL
per id.

  (a) check_60digits.py      60-digit mpmath evaluation on the explicit graph, exact rank
  (b) independent_eval.py    separate float evaluator (networkx/numpy), compared with (a)'s digits
  (c) check_certificates.py  exact certificate (certificates/<id>.json)

An id passes when its graph6 string is the same in data/counterexamples.csv,
data/graphs/<id>.g6 and certificates/<id>.json, and all three checks pass.
The exit code is 0 only if every id passes.

Needs: Python >= 3.10, numpy, mpmath, sympy, networkx.
Usage (from the repository root):  python verify/verify_all.py [id ...]
"""
import csv
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import check_60digits      # noqa: E402
import check_certificates  # noqa: E402
import independent_eval    # noqa: E402

CHECKS = [('(a) 60-digit, exact rank', check_60digits.check),
          ('(b) independent float', independent_eval.check),
          ('(c) exact certificate', check_certificates.check)]


def versions():
    import mpmath
    import networkx
    import numpy
    import sympy
    return (f'Python {platform.python_version()}, numpy {numpy.__version__}, mpmath {mpmath.__version__}, '
            f'sympy {sympy.__version__}, networkx {networkx.__version__}')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    t0 = time.time()
    print(versions())
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'counterexamples.csv'), encoding='utf-8')))
    rows = [r for r in rows if len(sys.argv) == 1 or r['id'] in sys.argv[1:]]
    summary = []
    for r in rows:
        print(f"\n#{r['id']}  {r['statement']}  (n = {r['n']}, m = {r['m']})", flush=True)
        with open(os.path.join(ROOT, 'data', 'graphs', f"{r['id']}.g6"), encoding='ascii') as f:
            same = f.read().strip() == r['graph6']
        print(f"  {'PASS' if same else 'FAIL'}  graph6 in data/graphs/{r['id']}.g6 equals the CSV", flush=True)
        ok = same
        for name, fn in CHECKS:
            try:
                passed, msg = fn(r, ROOT)
            except Exception as ex:          # a crash counts as a failure
                passed, msg = False, f'{type(ex).__name__}: {ex}'
            ok = ok and passed
            print(f"  {'PASS' if passed else 'FAIL'}  {name}: {msg}", flush=True)
        summary.append((r['id'], ok))
    print('\nSummary')
    for cid, ok in summary:
        print(f"  #{cid}: {'PASS' if ok else 'FAIL'}")
    n_ok = sum(ok for _, ok in summary)
    print(f'{n_ok} of {len(summary)} ids pass; {time.time() - t0:.0f} s')
    return 0 if n_ok == len(summary) else 1


if __name__ == '__main__':
    sys.exit(main())
