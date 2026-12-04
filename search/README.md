# Search code: as used; not needed for verification

This folder holds the code that found the four witness graphs. It is copied unchanged from the
working project, so docstrings and comments may mention files, folders and ids that are not part
of this repository (`runs/`, `results/`, `data/known_refuted.csv`, earlier witnesses). None of it
is needed to check the results: `verify/verify_all.py` uses only `data/` and `certificates/`.

"NEW" in these comments means an id that was not yet in the working project's list of known
refutations when the code was written. Ids mentioned there as examples, such as #2583591,
#2595020 and #1901672, are not claimed here: the authors' updated index of 2026-12-04 marks
them refuted or contains a graph that violates them.
This repository claims only the four ids listed in the main README.

| file | role |
|---|---|
| `conjectures.py` | parser for the prefix formulas; compiles each one into a vectorised float evaluator (numpy) |
| `invariants.py` | batched float invariants of explicit adjacency matrices |
| `blowup.py` | twin-class blow-ups H[c; a] of small base graphs: enumeration, and the quotient evaluator `Labelled.batch`, which gets the spectra from a k × k quotient matrix, so its cost does not depend on n |
| `test_blowup.py` | tests the quotient evaluator against explicit matrices |
| `structured.py`, `verify_hp.py` | 60-digit re-checks (mpmath, exact rank) used to confirm every float hit |
| `graphgen.py` | graph6 helpers (imported by `verify_hp.py`) |
| `blowup_sweep.py` | blow-up sweep over connected base graphs with k ≤ 5 vertices |
| `coretail_sweep.py` | core-plus-tail sweep: base graphs with 5–7 vertices, a few large parts, all other parts single vertices |
| `refine_hits.py` | exact-size refinement of the core-plus-tail hits |
| `near_miss_climb.py` | near-miss climb: hill-climbs the part sizes of structured graphs, and with `--shrink-new` shrinks known witnesses |

## How each witness was found

| id | found by | witness as first found | final witness |
|---|---|---|---|
| 670087 | `blowup_sweep.py` (n ≤ 200 for k ≤ 3, n ≤ 100 for k = 4, n ≤ 36 for k = 5; 111,417,834 graphs) | K(54,54,55), n = 163 | the same |
| 710471 | `coretail_sweep.py --nmax 1000 --gmax 900 --fmax 2 2 2 --skip-covered 200 150`, then `refine_hits.py` | n = 485 | `coretail_sweep.py --nmax 600 --gmax 500 --fmax 3 3 0 --skip-covered 200 150` and `refine_hits.py`: blow-up of P5 with parts 72, 6, 1, 213, 1, n = 293 |
| 2641169 | the same 3-core-part `coretail_sweep.py` run, then `refine_hits.py` | n = 332 | `near_miss_climb.py --shrink-new`: 6-part blow-up of base graph G196 of the networkx atlas, n = 152 |
| 2641433 | as for 2641169 | n = 500 | `near_miss_climb.py --shrink-new`: n = 194 |

Every float hit was then re-checked at 60 digits on the explicit matrix, with exact rank.

## Running it

The scripts expect to be run from inside this folder. They read the authors' index from
`data/preuves/preuves_spectrales/index_conjectures.csv`, relative to the current directory. That
file is in `preuves_spectrales.zip` (see the main README), which is not redistributed here.
Outputs go to `runs/`. Both folders are listed in `.gitignore`. The sweeps above took between
18 minutes and 2 hours each on 8 cores. Run any script with `--help` for its options.
