# Counterexamples to four open conjectures in the Duhamel-Cazenave corpus of spectral graph inequalities

Author: Vasileios Bakeas (University of Thessaly, Volos, Greece), ORCID 0009-0002-9714-9372, bakeasb@gmail.com

Data and code: four explicit graphs, their exact certificates, and three independent verification
scripts.

## Summary

Each of the following inequalities is marked open in the authors' index of 2026-12-04, and each
fails on the connected graph shown. Here λ1 ≥ λ2 are the two largest adjacency eigenvalues,
Randić is the Randić index, rad and diam are the radius and diameter, and rank(A) is the rank of
the adjacency matrix. The margin is RHS − LHS at 60 digits; negative means violated.

| id | inequality | witness graph | n | margin RHS − LHS |
|---|---|---|---|---|
| 670087 | λ1 ≤ Randić + rank(A)^rank(A) | complete tripartite graph K(54,54,55) | 163 | −0.164526857591774… |
| 710471 | λ2 ≤ rank(A)^(λ1^(1/4)) | blow-up of the path P5 with independent parts of sizes 72, 6, 1, 213, 1 | 293 | −0.008641689478144… |
| 2641169 | λ2 ≤ (rank(A) · rad)^diam | a dominating vertex joined to a blow-up of the house graph (parts 51, 13, 37, 38, 12) | 152 | −0.164858806908686… |
| 2641433 | λ2 ≤ (rad · diam)^rank(A) | a dominating vertex joined to a blow-up of the house graph (parts 65, 20, 44, 52, 12) | 194 | −0.165241931143207… |

The four inequalities are distinct. Each margin is more than 8,000 times the authors' tolerance
of 1e-6.

Files:

- `data/counterexamples.csv` has one row per id. It gives the prefix formula exactly as in
  `index_conjectures.csv`, a readable statement, n, m, the graph6 string, a description of the
  structure, and LHS, RHS and the margin to 60 significant digits.
- `data/graphs/<id>.g6` holds each witness in its own file.
- `certificates/` holds the exact certificates.
- `verify/` holds the verification scripts.
- `search/` holds the search code, as used; it is not needed for verification.

## Source corpus

The conjectures come from the corpus of automatically generated spectral graph inequalities of
E. Duhamel and T. Cazenave ([Spectral Graph Theory Conjecture Generation](https://www.lamsade.dauphine.fr/~cazenave/papers/SpectralGraphTheoryConjectureGeneration.pdf)),
described in T. Cazenave, *Lemmas and Conjectures in Spectral Graph Theory*,
[arXiv:2611.03879](https://arxiv.org/abs/2611.03879).

The ids, prefix formulas and statuses come from `preuves_spectrales/index_conjectures.csv` inside
[`preuves_spectrales.zip`](https://www.lamsade.dauphine.fr/~cazenave/papers/preuves_spectrales.zip):

- downloaded on 2026-12-04 (Last-Modified: Fri, 04 Dec 2026 09:50:58 GMT);
- 25,669,164 bytes;
- SHA-256 `297a4fe155be2d784a1ea937e7adb3318eeca587f6b679b8679f78225db3b354`.

In that version all four ids have status `ouverte` (open). The archive belongs to its authors and
is not redistributed here; download it from the link above. The verification scripts do not need
it, because `data/counterexamples.csv` contains the four prefix formulas.

## Evaluation rules

These follow the authors' numeric evaluator (`prouveur/evalnum.py` and `graphs.py` in the archive):

- Graphs are simple and connected.
- An inequality `LHS <= RHS` is violated on a graph when both sides are finite and
  LHS − RHS > 1e-6.
- rank(A) and rank(L) are numpy's `matrix_rank` with `tol = 1e-8`. On all four graphs this equals
  the exact integer rank, which the checks compute as well.
- λ1, λ2 are the two largest eigenvalues of A, and μ1, μ2 those of L = D − A, counted with
  multiplicity.
- Randić = Σ over edges uv of 1/√(d_u d_v). rad and diam come from BFS distances.
- In the prefix formulas `^` is real exponentiation.

## Verification

`verify/verify_all.py` runs three checks on every id. The three checks share no code.

- **(a) `check_60digits.py`.** Evaluates the formula at 60 digits (mpmath) on the explicit graph:
  - eigenvalues of the explicit matrix (`mpmath.eigsy`);
  - exact rank by fraction-free Gaussian elimination;
  - radius and diameter by BFS.

  It requires the authors' violation rule, and that LHS, RHS and the margin agree with the CSV to
  within 1e-45. It also checks that numpy's rank with tol 1e-8 equals the exact rank.
- **(b) `independent_eval.py`.** A separate float evaluator: networkx decodes the graph, numpy
  computes eigenvalues and rank, and a second parser reads the formula. It requires the
  violation rule, and agreement with the 60-digit margin to within 1e-6 (relative).
- **(c) `check_certificates.py`.** Checks the exact certificate `certificates/<id>.json` against
  the graph, then evaluates the formula in 300-bit interval arithmetic. It requires
  lower(LHS) − upper(RHS) > 1e-6, and that all 60 digits of the CSV values lie in the
  enclosures. The certificate covers:
  - the equitable partition into twin classes;
  - the exact characteristic polynomials;
  - isolating intervals with exact Sturm counts;
  - the exact ranks;
  - BFS radius and diameter;
  - the Randić degree pairs.

  The format, the lemma and its proof are in `certificates/README.md`.

An id passes when its graph6 string is the same in the CSV, in `data/graphs/<id>.g6` and in the
certificate, and all three checks pass.

Run it from the repository root. The scripts need Python ≥ 3.10 and numpy, mpmath, sympy and
networkx; they use no language feature newer than Python 3.10. They were tested only with
Python 3.14.6 and the versions pinned in `requirements.txt`, which need Python ≥ 3.12. On
Python 3.10 or 3.11, install the newest versions of the four packages available there
(untested).

    python -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt          # Windows: .venv\Scripts\python
    .venv/bin/python verify/verify_all.py

Expected output (fresh environment: Python 3.14.6, numpy 2.5.5, mpmath 1.3.0, sympy 1.14.0,
networkx 3.7). It takes about 1.5 to 2 minutes, mostly for the 60-digit eigenvalues of the
n = 293 graph. Times vary by machine:

    Python 3.14.6, numpy 2.5.5, mpmath 1.3.0, sympy 1.14.0, networkx 3.7

    #670087  λ1 ≤ (Randić + (rank(A) ^ rank(A)))  (n = 163, m = 8856)
      PASS  graph6 in data/graphs/670087.g6 equals the CSV
      PASS  (a) 60-digit, exact rank: LHS = 108.66394553289719665, RHS = 108.49941867530542262, RHS - LHS = -0.16452685759177403493; rank(A) exact 3 = numpy(tol 1e-8) 3; 10.3 s
      PASS  (b) independent float: LHS = 108.663945532897, RHS = 108.499418675305, RHS - LHS = -0.164526857592 (60-digit: -0.164526857592); 0.0 s
      PASS  (c) exact certificate: rank(A) = 3, rad = 2, diam = 2, RHS - LHS in [-0.164526857591774, -0.164526857591774]; 0.1 s

    #710471  λ2 ≤ (rank(A) ^ sqrt(sqrt(λ1)))  (n = 293, m = 864)
      PASS  graph6 in data/graphs/710471.g6 equals the CSV
      PASS  (a) 60-digit, exact rank: LHS = 19.893487931461799939, RHS = 19.884846241983655419, RHS - LHS = -0.0086416894781445200108; rank(A) exact 4 = numpy(tol 1e-8) 4; 60.5 s
      PASS  (b) independent float: LHS = 19.8934879314618, RHS = 19.8848462419837, RHS - LHS = -0.00864168947815 (60-digit: -0.00864168947814); 0.1 s
      PASS  (c) exact certificate: rank(A) = 4, rad = 2, diam = 4, RHS - LHS in [-0.00864168947814452, -0.00864168947814452]; 0.1 s

    #2641169  λ2 ≤ ((rank(A) * rad) ^ diam)  (n = 152, m = 3925)
      PASS  graph6 in data/graphs/2641169.g6 equals the CSV
      PASS  (a) 60-digit, exact rank: LHS = 25.164858806908686923, RHS = 25.0, RHS - LHS = -0.16485880690868692269; rank(A) exact 5 = numpy(tol 1e-8) 5; 8.5 s
      PASS  (b) independent float: LHS = 25.1648588069087, RHS = 25, RHS - LHS = -0.164858806909 (60-digit: -0.164858806909); 0.1 s
      PASS  (c) exact certificate: rank(A) = 5, rad = 1, diam = 2, RHS - LHS in [-0.164858806908687, -0.164858806908687]; 0.1 s

    #2641433  λ2 ≤ ((rad * diam) ^ rank(A))  (n = 194, m = 6305)
      PASS  graph6 in data/graphs/2641433.g6 equals the CSV
      PASS  (a) 60-digit, exact rank: LHS = 32.165241931143207872, RHS = 32.0, RHS - LHS = -0.16524193114320787223; rank(A) exact 5 = numpy(tol 1e-8) 5; 17.3 s
      PASS  (b) independent float: LHS = 32.1652419311432, RHS = 32, RHS - LHS = -0.165241931143 (60-digit: -0.165241931143); 0.1 s
      PASS  (c) exact certificate: rank(A) = 5, rad = 1, diam = 2, RHS - LHS in [-0.165241931143208, -0.165241931143208]; 0.1 s

    Summary
      #670087: PASS
      #710471: PASS
      #2641169: PASS
      #2641433: PASS
    4 of 4 ids pass; 97 s

Each script can also be run on its own, optionally with ids as arguments, for example
`python verify/check_certificates.py 710471`. The certificates can be regenerated with
`python certificates/make_certificates.py`.

## How the witnesses were found

All open conjectures of the index were evaluated in floating point on large families of
structured graphs. These were twin-class blow-ups H[c; a] of small connected base graphs H: every
vertex of H becomes a clique or an independent set of a_i vertices, and parts that are adjacent
in H are completely joined. A quotient evaluator computes the spectra of all graphs of one family
from k × k matrices, so its cost does not depend on n. That made it possible to sweep up to
about 10^8 graphs per run, with n up to 1,000. Each float hit was then re-checked at 60 digits on
the explicit matrix.

- **#670087** came from the blow-up sweep over base graphs with at most 5 vertices. The graph
  K(54,54,55) has rank(A) = 3, so RHS = Randić + 27 ≈ n/2 + 27, while λ1 ≈ 2n/3.
- **#710471** came from a core-plus-tail sweep (base graphs with 5–7 vertices, a few large parts,
  single vertices elsewhere), followed by an exact-size refinement. Here rank(A) = 4, so
  RHS = 4^(λ1^(1/4)) ≥ 4^(λ2^(1/4)). This can fall below λ2 only if 16 < λ2 < 256 and λ1 is
  close to λ2; for the witness, λ1 = 21.64 and λ2 = 19.893 > 19.885 = RHS.
- **#2641169 and #2641433** came from a later run of the same sweep (up to 3 large parts) and
  were then shrunk by a hill climb on the part sizes (332 → 152 and 500 → 194 vertices). A dominating vertex gives rad = 1 and
  diam = 2, and rank(A) = 5, so the right-hand sides are the constants 25 and 32, while
  λ2 = 25.165 and 32.165.

The witnesses are the smallest found in these families, not proven minimal. All connected graphs
with n ≤ 10 were tested earlier and none violates these inequalities. The code is in `search/`,
with the exact commands in `search/README.md`.

## Novelty check

On 2026-12-04 we looked for any earlier claim of these four ids, and for any published graph
that violates them. For every source we checked whether it mentions or claims any of the four
ids. Every graph we could extract from a source (graph6 strings, or constructions given in the
text) was evaluated on the four inequalities, with a 60-digit check for any float hit.

Sources checked:

- **The authors' archive** of 2026-12-04. All four ids are open in `index_conjectures.csv`, so
  none of the authors' own test graphs refutes them. Every counterexample given there in graph6
  form, together with every graph in `contre_exemples_campagne.txt` (91 distinct graphs,
  n = 10 to 1801), was evaluated on the four inequalities: none violates them.
- **Public work on this corpus** (latest versions on 2026-12-04):
  - GitHub repositories Sulayman22S/gap-is-one, AmirMakir/broken-conjectures,
    idirectships/solved-conjectures, idirectships/spectral-graph-and-simplicial-theorems,
    andyst-dev/conjecture-hunting, gurarmaan123/cazenave-counterexamples,
    farfuad/cazenave-spectral-refutations, deepujain/randic-matching-conjecture and
    senamakel/conjectures-lean;
  - Zenodo records 10.5281/zenodo.24667540, 10.5281/zenodo.24731811 and 10.5281/zenodo.24822466;
  - issues #25720, #29416, #39071 and #39735 of the-omega-institute/trureturing.
- **Sources found by searching:**
  - GitHub repositories zju7fdu/Duhamel-Cazenave-2637105, henryvn27/cazenave-20829,
    grandiser/disproof-spectral-conjecture-20829, zsophiaaa/conjecturehub,
    BeaconLight-Research/beaconlight-math-mcp, codebydaksh/tripartite-spectral-distance,
    n1stal/conjecture-lab, NOELOO6/lean-conjecture-proofs,
    V0idream/0019-spectral-envelope-reproducibility, Hawhaz/conjecture-hunters and
    RoucairolMilo/refutationGBR;
  - issue FlareZ123/sniper#1429;
  - the Hexagon preprints (hexagonmath.org) 2611.00232, 2611.01102, 2611.01139 and 2611.01220,
    including the counterexample families of 2611.01139;
  - teorth/optimizationproblems ("Optimization Constants in Mathematics"),
    teorth/erdosproblems and google-deepmind/formal-conjectures.
- **Searches:**
  - GitHub repository and issue search;
  - the Zenodo and arXiv search APIs;
  - OpenAlex citations of arXiv:2611.03879 (one citing work, the Zenodo record of
    farfuad/cazenave-spectral-refutations);
  - hexagonmath.org search and the papex.org research listing;
  - general web search.

  Search terms: "Cazenave conjecture", "spectral graph conjecture counterexample",
  "index_conjectures", "preuves_spectrales", "Duhamel Cazenave", and each id number as text.

As far as we could find, no source claims any of the four ids, and no graph published in these
sources violates any of the four inequalities.

What could not be checked:

- GitHub code search needs a login, so files inside repositories that the repository and issue
  searches did not surface may have been missed. Only default branches were read.
- Two large repositories (NOELOO6/lean-conjecture-proofs, n1stal/conjecture-lab) were checked
  only through their file names and selected files.
- papex.org has no search we could use, so only its research listing was read.
- The Zenodo and arXiv searches cover metadata, not full texts or attached files.
- Graphs given only in other forms (edge lists in prose, matrices inside Lean code, figures) were
  not tested.
- HAL, ResearchGate and other servers, and private communications, were not checked.

## Status

These are computational results. They have not been refereed and have not been checked by a
professional mathematician. Each claim concerns one explicit finite graph, so anyone can check it
independently: the graph6 strings are given, and the certificates reduce each claim to exact
polynomial identities, root counts and interval bounds.

## Use of AI

The code, searches, checks and text were produced with substantial help from Claude Opus 5.5
(Anthropic) under the author's direction; the author (V. Bakeas) ran all computations and checked the
results.

## How to cite

Please cite this repository using the metadata in `CITATION.cff`.
Zenodo: https://doi.org/10.5281/zenodo.24841743 (all versions; version 1.0.0 is
https://doi.org/10.5281/zenodo.24841744).

## License

MIT, see `LICENSE`. This covers the code and data in this repository. It does not cover the
authors' archive `preuves_spectrales.zip`, which is not included.
