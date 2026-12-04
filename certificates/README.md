# Exact certificates

One JSON file per conjecture id: `670087.json`, `710471.json`, `2641169.json`, `2641433.json`.
Each one proves, using only exact integer and rational arithmetic plus rigorous interval
arithmetic, that the inequality `LHS <= RHS` fails on the witness graph.

- `verify/check_certificates.py` checks every claim in these files against the graph6 string.
- `make_certificates.py` (in this folder) generated them. Neither script uses the other, and
  neither uses the floating-point or 60-digit evaluators.

## The lemma

Let the vertex set of a graph G be split into parts P_1, ..., P_k with sizes s_i. Assume:

- every part is either an independent set (c_i = 0) or a clique (c_i = -1);
- for i ≠ j, either every vertex of P_i is adjacent to every vertex of P_j ("joined"), or none is.

Let Q be the k × k matrix with Q_ij = s_j if P_i and P_j are joined, Q_ii = s_i − 1 for a clique
part, and 0 otherwise. A vertex of P_i then has degree d_i = Σ_j Q_ij. Then:

    charpoly(A)(t) = charpoly(Q)(t)          · Π_i (t − c_i)^(s_i − 1)
    charpoly(L)(t) = charpoly(diag(d) − Q)(t) · Π_i (t − (d_i − c_i))^(s_i − 1)

where A is the adjacency matrix and L = diag(degrees) − A is the Laplacian.

*Proof.* R^n is the direct sum of two subspaces, both invariant under A:

- U, the vectors that are constant on every part. Its basis is the indicator vectors 1_{P_j}. At a
  vertex of P_i, the vector A·1_{P_j} equals the number of its neighbours in P_j, which is Q_ij.
  So A·1_{P_j} = Σ_i Q_ij 1_{P_i}, and the matrix of A on U in this basis is Q.
- W, the vectors whose entries sum to 0 on every part. Its dimension is Σ_i (s_i − 1). Take x
  supported on P_i with entries summing to 0. A vertex outside P_i is adjacent to all of P_i or
  to none of it, so (Ax)_v = 0 there. A vertex v inside P_i gets (Ax)_v = 0 if P_i is
  independent, and (Ax)_v = Σ_{w ≠ v} x_w = −x_v if P_i is a clique. So Ax = c_i x.

Since R^n = U ⊕ W, the characteristic polynomial of A is the product of the two parts. The
Laplacian is handled the same way: diag(degrees) is constant on each part, so L acts on U by the
matrix diag(d) − Q, and on the vectors of W supported on P_i as multiplication by d_i − c_i. ∎

Consequences:

- every eigenvalue is a root of one of these factors, with the multiplicity stated in the file;
- rank(A) = n − (multiplicity of the root 0), and the same holds for L;
- λ1 and λ2 (μ1 and μ2) are the largest and second-largest roots, counted with multiplicity.

## File format

All indices are 0-based. Vertex numbers follow the graph6 string. Each part is a run of
consecutive vertices.

| key | meaning |
|---|---|
| `id`, `prefix_formula`, `statement` | the conjecture, with `prefix_formula` exactly as in the authors' `index_conjectures.csv` |
| `graph6`, `n`, `m` | the witness graph (the same string as in `data/graphs/<id>.g6`), its order and number of edges |
| `parts` | list of `{first_vertex, size, type}`, where `type` is `independent` or `clique` |
| `joined_parts` | the pairs `[i, j]` of parts that are completely joined; every other pair has no edges between them |
| `part_degree` | d_i, the degree of every vertex of part i |
| `quotient_adjacency`, `quotient_laplacian` | Q and diag(d) − Q |
| `adjacency_spectrum.factors` | the factorisation of charpoly(A) into primitive irreducible integer polynomials. `coefficients` run from the highest degree down. Each factor has a `multiplicity` and, under `roots`, one isolating interval `[lo, hi]` per real root, in decreasing order. Endpoints are exact rationals written as strings `"p/q"`; `lo = hi` means an exact rational root |
| `adjacency_spectrum.rank`, `lambda1`, `lambda2` | rank(A), and rational intervals that contain λ1 and λ2 |
| `laplacian_spectrum` | the same for L (`rank`, `mu1`, `mu2`) |
| `radius`, `diameter` | computed by BFS |
| `randic.degree_pair_counts` | triples `[d_u, d_v, count]`: the number of edges uv with these end degrees (d_u ≤ d_v). The Randić index is Σ count / sqrt(d_u d_v) |
| `randic.enclosure`, `evaluation.LHS`, `RHS`, `RHS_minus_LHS` | interval enclosures computed at `interval_precision_bits` = 400. They are **printed rounded to 70 significant digits**, so for information only; the checker recomputes them |
| `evaluation.*_60_digits` | the values rounded to 60 significant digits. Both ends of the 400-bit enclosure round to the same string |
| `evaluation.violated_LHS_minus_RHS_above_1e_6` | `true` when lower(LHS) − upper(RHS) > 1e-6 |

## What `verify/check_certificates.py` checks

1. **Structure.** It decodes the graph6 string. It checks that each part is a clique or an
   independent set and that each block between two parts is complete for the pairs in
   `joined_parts` and empty for all others. This also checks `n` and `m`.
2. **Quotient matrices.** It rebuilds Q and diag(d) − Q from the sizes, types and joins, and
   compares them with the file. It also checks every vertex degree against `part_degree`.
3. **Characteristic polynomials.** It computes charpoly(Q) and charpoly(diag(d) − Q) exactly
   (sympy), multiplies in the part factors of the lemma, and checks that the result equals the
   product of the listed factors raised to their multiplicities. The degree must be n.
4. **Roots.** For each factor it checks:
   - the factor is squarefree;
   - the number of listed intervals equals its degree, so every root is real;
   - every interval contains exactly one root (exact Sturm count, or an exact zero when lo = hi);
   - no two listed intervals of different roots overlap.

   These checks fix the order of the eigenvalues. They also give the multiplicity of 0, since
   only the factor `t` may vanish at 0. From this it gets rank(A), rank(L), λ1, λ2, μ1, μ2 and
   compares them with the file.
5. **Combinatorial invariants.** It computes radius, diameter and connectivity by BFS, and
   recounts the degree pairs of the Randić index from the edges.
6. **Evaluation.** It evaluates the prefix formula in interval arithmetic (mpmath `iv`, 300 bits)
   from these exact data. It requires lower(LHS) − upper(RHS) > 1e-6, which means the inequality
   is violated under the authors' rule. It also checks that the 60-digit values lie in the
   enclosures, allowing for rounding in the last digit.
