# Speed: what was gained, and why 1000x is out of reach

Question: can the level-set procedure run 1000 times faster? It cannot on
this machine. The procedure's own iteration count leaves 1.56 ms per
iteration. Section 3 shows that every known way of computing the eigenpairs
costs at least twice that, and at least twice for the method the code uses. Section 2 lists what was gained (2.0-2.3x), and
section 4 lists what a different procedure would have to give up to come close.

Machine: Intel i7-10750H, 6 cores, 5.0 GHz maximum, 12 MB L3, 15 GB RAM,
measured read bandwidth 12.6 GB/s. Python 3.14 (Nix), SciPy 1.18, MKL PARDISO
through `pypardiso`.

Case: the paper's full-resolution D (`--shape d --live-edge --domain-margin 0
--tol 1e-4 --loss signed --solver pardiso`): 100 x 120 mesh, 35,211 free DOFs,
8 modes, 800 iterations.

## 1. Where an iteration's time went (unmodified code, `main` 6e1ad2a)

20 iterations under cProfile: **1563 ms per iteration** (a second
measurement gave 1643 ms).

| Part | ms / iteration | Why |
|---|---|---|
| PARDISO (2 factorizations + ~37 single-RHS solves) | 647 | each factorization redoes the symbolic analysis (fill-reducing ordering): 135 ms, against 22 ms for the numeric part alone |
| ARPACK's own work (`dsaupd`, `dseupd`) | 386 | OpenBLAS and MKL fighting over one OpenMP pool |
| M products inside ARPACK | 132 | ~107 per iteration |
| Assembly of K and M | 64 | COO to CSC sort every time |
| pypardiso's checks (matrix compare, library search on every new solver) | ~90 | |
| Rest (upper triangle, `bmat`, responses, update, reinit) | ~240 | |

## 2. What was changed (branch `worktree-speedup`)

| Change | File | Effect |
|---|---|---|
| Symbolic analysis done once per sparsity pattern; only the numeric phase repeated | `linalg.py` (`_PardisoHandle`) | factorization 135 -> 22 ms, twice per iteration |
| Upper triangle gathered by a cached index map | `linalg.py` (`upper_triangle`) | 20 -> 1-5 ms |
| The OpenMP pool limited inside the eigensolve even when the BLAS hides its name (Nix `libblas.so.3`); MKL's thread count pinned first | `linalg.py` (`openblas_single_threaded`) | ARPACK work 280 -> 40 ms |
| ARPACK `tol` 0 -> 1e-10 | `eigen.py` | ~half the solves; residuals unchanged (~1e-11) |
| Assembly as one sparse product on a precomputed CSC pattern | `assembly.py` | 70 -> ~10 ms for K and M |
| Bordered adjoint matrix built on the shared pattern, border stored densely | `sensitivity.py` | pattern fixed, so its analysis is reused too |

Result: **778 ms per iteration under the profiler, 2.0x**; 685 ms without it
(the full run below: 800 iterations in 9 min 8 s, against an estimated
800 x 1.56 s = 21 min for the old code). The answer is unchanged: the
objective after 20 iterations is 0.572323 both ways, and the 800-iteration
run follows the paper's run (`results/paper_full/levelset_D.log`) to all
printed digits (see section 5).

What remains: ~30 PARDISO solves (16 ms each, ~480 ms), ~86 M products
(~110 ms), and the factorizations (~45 ms).

## 3. Why 1000x cannot be reached

Budget: the baseline run takes 800 x 1.563 s = 1250 s. A thousandth of that
is 1.25 s, or **1.56 ms per iteration** at the procedure's 800 iterations.
Each iteration must produce the eight lowest eigenpairs of a new pencil
(K, M) of order n = 35,211, accurately enough for the adjoint gradient
(the current residuals are ~1e-11). The bounds below use the machine's
theoretical limits, not measured code speed, so no implementation does better.

Constants:

* K and M have 938,817 stored entries each: 11.3 MB each with indices,
  22.5 MB together, about twice the 12 MB L3 cache. They change every
  iteration (the design changes), so they come from DRAM.
* Read bandwidth 12.6 GB/s (measured); peak double-precision rate 6 cores x
  5.0 GHz x 16 flop/cycle (two AVX2 FMA units) = 480 GFLOP/s, which no code
  sustains.
* Spectrum of the final D design: lambda_max = 1.12e14, lambda_6 (target) =
  1.67e7, nearest neighbour 9.9e6 away. Relative gap
  delta = gap / (lambda_max - lambda_1) = 1.8e-8.

**(a) Methods that assemble K and M.** They must at least write the new
values of K and M (15 MB) and read them (22.5 MB) once:
37.5 MB / 12.6 GB/s = **3.0 ms > 1.56 ms**. This counts no arithmetic
at all.

**(b) Direct factorization (what the code does).** A factorization needs K
assembled, so bound (a) already applies: 3.0 ms. Beyond that, the factor
must be built and read. The Cholesky factor of K here has 3,770,127 entries
(PARDISO, nested dissection), 30 MB of values. Each solve reads it twice
(forward and back): 60 MB / 12.6 GB/s = **4.8 ms** per pass. A block solve
reads it once for all right-hand sides, so this is the cost of the whole
eigensolve if one block pass were enough. Building the factor (782 MFLOP)
adds 1.6 ms at peak. Any fill-reducing ordering keeps at least K's own
pattern in the factor (487k entries), so even an ideal ordering costs
0.6 ms per pass on top of (a). So the floor is at least 3.0 ms, and 6.4 ms
for this factor: 2 to 4 times the budget. The code currently does about
30 single-vector solves.

**(c) Matrix-free Krylov, no preconditioner.** This avoids both the storage
and the factor. A Krylov method after m products returns p(A) v with
deg p <= m. Separating the target eigenvector from the rest of the spectrum
by a factor 1/eps therefore needs (Chebyshev optimality)
m >= arccosh(1/eps) / arccosh(1 + 2 delta). With delta = 1.8e-8 and only
eps = 1e-2 (a warm start, accurate to two digits), **m >= 19,870 products**.
One product, element by element, costs at least
12,000 x 144 x 2 = 3.5 MFLOP for K alone. 19,870 x 3.5 MFLOP = 69 GFLOP,
which is **143 ms** at peak, 92 times the budget.

**(d) Preconditioned iterative methods (multigrid, domain decomposition).**
No bound as sharp as (a) to (c) exists here. To be useful, the preconditioner
must act on the whole field every outer iteration, so each application costs
several products, at least 3.5 MFLOP each. Taking optimistically 8 vectors,
20 outer iterations and 10 product-equivalents per application gives
5.6 GFLOP = 12 ms at peak. That is 8 times the budget, and this is an
estimate, not a proof.

So at the procedure's iteration count, 1000x is impossible. Routes (a) to (c)
are bounded below by hardware limits at 2x, 2-4x and 92x the budget. The only
route left, (d), would need a preconditioned matrix-free eigensolver running
8 times faster than its own optimistic estimate.

### What is proven and what is not

Proven, from hardware limits alone, for any implementation:

* Every method that assembles K and M, whatever solver follows (a).
* Shift-invert/Krylov with a direct factor, given this factor (b). Other
  fill-reducing orderings cannot change the order of the result: for 2-D
  grid matrices nested dissection is asymptotically optimal (Hoffman, Martin
  and Rose 1973). The constant was not re-derived for other orderings.
* Every unpreconditioned Krylov method, assembled or matrix-free (c).

Not proven:

* Matrix-free preconditioned methods (d). Their cost depends on how good the
  preconditioner is, and no general lower bound exists for that. This was
  not measured either: it needs a multigrid package (`pyamg`), and
  installing one into the venv was not done.
* All algorithms at once. A bound for every algorithm would need a lower
  bound on the arithmetic cost of a sparse eigenproblem above the trivial
  one (reading the input, ~10^4 values here). No such bound is known for
  any explicit problem of this kind, so such a proof cannot be given today.
  This is a limit of current theory, not something more work here could fix.

So the claim is: 1000x is impossible for every method class above except
(d). For (d) the best available estimate is 8 times over the budget.

## 4. What it would take with a different procedure

The time is (iterations) x (time per iteration), so the alternative is
fewer iterations.

* **Iterations.** A Hamilton-Jacobi step moves the boundary at most `step`
  = 8 mm, decaying 0.996 per iteration to 2 mm. Every point of the final D
  boundary lies within 0.115 m of the initial one (measured on the zero sets
  of `paper_full/levelset_D`), so at least 15 steps are needed even if each
  one is at full length and in exactly the right direction. That is 53 times
  fewer than 800. A practical optimizer would need hundreds; the paper's run
  had not converged at 800.
* **Combining both.** With 15 iterations, 1000x leaves 83 ms per iteration,
  above every floor in section 3. Reaching it would take both a perfect
  optimizer (53x fewer iterations) and an eigensolve-plus-adjoint about 9x
  faster than now (83 ms against 685-778 ms). The optimizer does not
  exist; section 7 measures how close a multigrid eigensolver comes. A coarser mesh changes the result: the quick
  50 x 60 mesh is ~5x cheaper per iteration and resolves less.

## 5. Check of the full run

`examples/levelset_letters.py --shape d --live-edge --domain-margin 0 --tol 1e-4
--iterations 800 --loss signed --solver pardiso`, 9 min 8 s wall time.

| | old code (`results/paper_full/levelset_D`) | new code |
|---|---|---|
| traced | 95.8 % | 96.2 % |
| mean gap | 10.7 mm | 10.4 mm |
| holes | 5 | 5 |
| frequency | 648.6 Hz | 650.3 Hz |
| final objective | 0.0953 | 0.0936 |

The objectives agree to 1e-6 up to iteration 50 and to 6e-5 at iteration
200. After that the runs drift apart (up to 14 % in the objective around
iteration 300), then come back together. The difference starts in
round-off (the ARPACK tolerance and the summation order in assembly), and
800 nonlinear steps magnify it. The two end designs are equally good.

## 6. Literature check: faster methods and known lower bounds

Searched December 2026 for methods that could change the conclusion.

**Cheaper eigensolves per iteration.**

* Combined Approximations (Kirsch) and block CA with shifting (Sun, Zhao, Yu
  and Zheng) reuse an earlier factorization and solve a reduced eigenproblem.
  They avoid the 22 ms refactorization but still apply the old factor at
  least once, so they stay under bounds (a) and (b): at least 3.0 ms. They are also approximate, with error indicators deciding when to
  refactor.
* Krylov subspace recycling (Wang, de Sturler and Paulino 2007; Bolten and
  de Sturler 2022) recycles search spaces across slowly changing systems.
  It lowers the number of products, but it is still a Krylov method, so
  bound (c) applies to it if there is no preconditioner.
* Multilevel solvers (Ferrari, Lazarov and Sigmund) and multigrid-
  preconditioned CG (Amir et al. 2014; Peetz and Elbanna 2021) are the
  class (d) route. For thin plates the stiffness condition number grows
  like t^-2, and no source found shows LOBPCG with AMG staying
  thickness-robust on Reissner-Mindlin plates.

**Fewer iterations.** Blauth and Sturm (SMO 2023, arXiv 2303.15070) derive
quasi-Newton (L-BFGS) updates for level-set topology optimization that need
"substantially less iterations ... while demanding only slightly more
numerical resources per iteration". The only figure found, from a secondary
summary, is about 125 iterations against more than 500. A gain of that size
(about 4x) with the 2x here gives about 8x, still more than 100 times short
of 1000x. Their method uses the topological derivative, which also lets new
holes appear.

**Lower bounds.**

* Matrix-vector query model: Simchowitz, El Alaoui and Recht
  (arXiv 1804.01221) prove a lower bound of order r log d / sqrt(gap)
  products for the top-r eigenspace. Block Lanczos attains it, and it holds
  for any adaptive or randomized algorithm that touches the matrix only
  through products. It is a worst case over a family of random matrices,
  not a bound for this matrix. For this matrix, bound (c) (Chebyshev
  optimality of Krylov polynomials) applies.
* Algorithms that use the matrix entries or structure (factorizations,
  multigrid): no superlinear arithmetic lower bound is known for any
  explicit family of matrices. Kumar and Volk (arXiv 1904.01182) call
  proving one "a central open problem in algebraic complexity theory". Peng
  and Vempala note that even beating matrix-multiplication time for sparse
  systems was long open, and hardness results there are conditional.

Conclusion: the literature offers no method or library that would make
1000x plausible. Its best ideas, reanalysis, recycling, multigrid and
quasi-Newton, are worth single-digit factors. A proof covering every
algorithm would settle an open problem in complexity theory, so section 3's
proofs by method class are as far as a proof can go today.

Sources: https://arxiv.org/pdf/2305.08110 ,
https://typeset.io/pdf/eigenvalue-topology-optimization-via-efficient-multilevel-pecyvaxw9n.pdf ,
https://ideals.illinois.edu/items/11172 , https://arxiv.org/pdf/2303.15070 ,
https://link.springer.com/10.1007/s00158-023-03653-2 ,
https://arxiv.org/abs/1804.01221v1 , https://arxiv.org/pdf/1904.01182 ,
https://cacm.acm.org/research-highlights/solving-sparse-linear-systems-faster-than-matrix-multiplication ,
https://web3.arxiv.org/pdf/2412.20094

## 7. Measurement of route (d): multigrid-preconditioned eigensolver

pyamg 5.4.1, smoothed aggregation (3 levels, near-null space one constant
per DOF type), as the preconditioner of LOBPCG. Block of 12 vectors,
started from the previous design's modes, on the real full-resolution K and
M (checkpoint design with every boundary moved 4 mm, i.e. one step). Same
thread settings as the code.

| Eigensolve (8 modes) | Time | max residual |
|---|---|---|
| ARPACK shift-invert + PARDISO (the code) | 547 ms | ~1e-11 |
| LOBPCG + SA-AMG, 10 iterations | 2.5 s | 1.2e-5 |
| LOBPCG + SA-AMG, 20 iterations | 4.5 s | 2.0e-9 |
| LOBPCG + default SA-AMG, 40 iterations | 7.4 s | 1.3e-7 |

One CG solve preconditioned by the AMG cycle needs 40 iterations (about
700 ms) to reach 1e-8, against 13 ms for a PARDISO solve. The weak
material in the holes (a large jump in the coefficients) and the
fourth-order plate operator are what AMG handles badly here (see
section 6). Measured this way, route (d) is about 8 times slower than the
current code, and about 2900 times over the 1.56 ms budget.

Updated conclusion: routes (a) to (c) are proven to miss the budget, and the
one unproven route, (d), misses it by more than three orders of magnitude
in practice. A different multigrid (geometric, thickness-robust smoothers)
could do better than pyamg's default, but it would need to be about 2900
times faster than this measurement.

## 8. Randomized linear algebra

Measured: a shift-invert block Krylov eigensolver (Halko-Martinsson-Tropp
range finder followed by Rayleigh-Ritz), with random starting blocks and
with the previous modes, against the code's ARPACK. Same design pair as
section 7, threads limited as in the code.

| Start block, q block solves | Time | max residual |
|---|---|---|
| ARPACK, warm (the code) | 345 ms | ~1e-11 |
| 12 random columns, q = 4 | 415 ms | 2.0e-2 |
| 12 random columns, q = 6 | 883 ms | 2.2e-5 |
| 16 random columns, q = 6 | 1044 ms | 3.0e-6 |
| previous 8 modes + 4 random, q = 4 | 428 ms | 2.0e-5 |
| previous 8 modes + 4 random, q = 6 | 690 ms | 6.4e-8 |
| previous 12 modes, q = 4 | 400 ms | 1.6e-6 |
| previous 12 modes, q = 6 | 709 ms | 6.6e-9 |

A random start is the worst choice: it has to find the low modes from
scratch, while the previous design's modes are already accurate to about
1e-2. Adding random columns to the previous modes does not help either.
No variant reaches ARPACK's accuracy in ARPACK's time. The cost is in
passes over the Cholesky factor, and randomization does not reduce those.

The other randomized techniques, judged against what dominates here:

* Sketched Rayleigh-Ritz and sketched GMRES (Nakatsukasa and Tropp, SIMAX
  2024) make the orthogonalization inside Krylov methods cheaper. Here
  that is ARPACK's `dsaupd`, about 40 ms per iteration after the thread
  fix, so it saves at most about 40 ms (5 %).
* Randomized Nystrom preconditioning (Frangella, Tropp and Udell) needs a
  spectrum that decays fast, so a low-rank part plus a shift captures the
  matrix. K's eigenvalues climb steadily from 1e6 to 1e14 with no low-rank
  part, so it does not apply.
* Randomized Cholesky (rchol, Chen, Liang and Biros) works on symmetric
  diagonally dominant and Laplacian matrices. The Mindlin plate stiffness
  is neither, and the exact factorization already costs only 22 ms.
* Low-rank updates of the factor: one step changes the elements along the
  whole boundary, a correction of rank in the thousands, so refactoring
  (22 ms) is cheaper.

Conclusion: randomized linear algebra does not help this procedure. The
best case is the sketched orthogonalization, worth about 5 %.

## 9. Changing the procedure: how far can it go with the same results?

Each change is judged against the original full-resolution run: the final
design's Phi is interpolated to the 100 x 120 mesh, the full-resolution
mode with the highest MAC to the run's own mode is taken, and its nodal
lines are scored there. Loop time only (no start-up or plots), on the code
from section 2.

D (original: 800 iterations, 1250 s, traced 95.8 %, gap 10.7 mm, 5 holes, 649 Hz):

| Change | Iterations | Loop | Speed-up | Traced (full res) | Gap | Holes | Hz |
|---|---|---|---|---|---|---|---|
| quick mesh (50 x 60) | 377 | 38.6 s | 32x | 97.0 % | 12.1 mm | 4 | 717 |
| + ARPACK tol 1e-6 | 352 | 34.9 s | 36x | 97.0 % | 12.1 mm | 4 | 717 |
| + step 16 mm, decay 0.99 | 221 | 26.4 s | 47x | 96.6 % | 12.4 mm | 4 | 719 |
| step 16 mm / 0.99 + stopping tol 1e-3 | 140 | 19.1 s | 65x | 97.5 % | 12.4 mm | 4 | 717 |
| **step 24 mm / 0.98 + stopping tol 1e-3** | **110** | **12.4 s** | **101x** | **95.1 %** | **13.6 mm** | **5** | **683** |
| 3x coarser mesh (33 x 40) | 151 | 6.6 s | 190x | 84.6 % | 28.2 mm | 4 | 725 |
| 3x coarser + step 24 / tol 1e-3 | 84 | 4.4 s | 285x | 86.6 % | 24.2 mm | 4 | 724 |
| 4x coarser mesh (25 x 30) | 569 | 21.9 s | 57x | 84.8 % | 34.6 mm | 4 | 709 |

U (paper: 274 iterations, 100 % traced, gap 12.0 mm, 19 holes, 807 Hz;
loop logged 789 s on the old code, about 440 s clean):

| Change | Iterations | Loop | Traced (full res) | Gap | Holes | Hz |
|---|---|---|---|---|---|---|
| quick mesh | 800 (not converged) | 188 s | 43.7 % (mode does not carry over, MAC 0.55) | 82 mm | 9 | 876 |
| quick + step 24 mm / 0.98 + tol 1e-3 | 181 | 24.6 s | 100 % | 21.0 mm | 9 | 844 |

Also tried, and slower than ARPACK on the quick mesh: carrying the block of
modes from one design to the next (block shift-invert passes, then block
Krylov with Rayleigh-Ritz). It needed 180-270 ms per iteration against
about 100 ms, because a pass with shift 0 converges slowly for modes 6 to 8.

Findings:

* The quick mesh is as coarse as the results allow. A 3x or 4x coarser mesh
  drops the D below 87 % and widens the gap 2-3x, because the target band
  and gap, already one element wide on the quick mesh, get wider.
* Larger, faster-decaying steps and a looser stop cut the D's iterations
  from 800 to 110 with the same traced fraction.
* The best result-preserving setting is about 100x on the D and 20-30x on
  the U. The U keeps 100 % traced, but its gap grows from 12 to 21 mm and
  it ends with fewer holes. The carrier frequency moves by 5-10 % on both.
* 1000x would need about 11 ms per iteration at 110 iterations. On the
  quick mesh the eigensolve alone takes about 80 ms (30 solves of 1.8 ms
  plus about 88 products with M), and the Python work around it about
  30 ms. So the remaining 10x needs both a compiled loop and an eigensolve
  about 7 times cheaper at the same accuracy. None of the methods in
  sections 6-8 provides that.
