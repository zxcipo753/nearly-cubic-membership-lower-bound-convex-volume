# Nearly Cubic Membership-Query Lower Bounds for Convex-Body Volume Estimation

Qian Peng and Peiwei Wu · December 24, 2026 · Expanded December 25, 2026

[Zenodo Archive (v3.0.0)](https://doi.org/10.5281/zenodo.25622028) · [Earlier v2.0.0 deposit](https://doi.org/10.5281/zenodo.25581853)

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [CC BY 4.0](LICENSE)

How many queries does volume estimation require when the center and covariance are already known? The dimension and accuracy powers in the nearly cubic upper bound remain necessary. The same lower bound holds when a single call returns the entire intersection with an arbitrary affine line, including both endpoints.

Write $L=\log n$. The algorithms are classical and randomized, with unrestricted computation and fully adaptive queries. They know concentric bounding balls and must succeed with probability at least $2/3$ on each input. Costs are worst-case expected query counts. For volume estimation fix $B>0$ and let $n^{-B}\le\varepsilon\le1/2$.

## Volume and angular packing

**Theorem 1.** Relative volume estimation by membership or exact line sections requires

$$
\Omega_B\left(\frac{n^3}{\varepsilon^2 L^{16}}\right).
$$

The inputs can be centrally symmetric polytopes with known center zero, $(L^{3/2}/(4\sqrt n)) B_n\subseteq K\subseteq B_n$ and $\lVert n\operatorname{Cov}(\operatorname{Unif}(K))-I_n\rVert_{\mathrm{op}}\le 10/n$. Here $B_n$ is the Euclidean unit ball.

**Theorem 2.** For $a=L^{3/2}$, intersect $B_n$ with $N=\lceil n/(100a^2\overline\Phi(a))\rceil$ slabs $|Z_i\cdot x|\le a$ with independent standard Gaussian rows. Here $\overline\Phi$ is the standard normal upper tail. Among points accepted at radii at least $1-1/a^2$, an adaptive strategy reaches at most $O_F(qL^{13}/n^2)$ directions separated by $C_F/L$ with probability at least $1-n^{-10}$. This allows $q\le n^F$ first-failure lists and $q$ exact projections of disclosed rows. For a known product law of the rows, $q$ adaptive chords can be simulated with $O(q)$ such operations in expectation and $O(q+L)$ with probability at least $1-n^{-12}$. Conditional independence is maintained using the full record of individual row observations. The final chord alone can couple the rows. The packing estimate applies only to endpoints reaching the specified radius.

The proof uses a frequency cutoff in the signed test and bounds each Hermite order with a different moment. An independent Poisson collection of constraints changes the volume. The proof sums exposure over depths, allowing more accessible directions deeper inside the ball. Observations near a previously reached direction expose little additional information about the intensity. Combining the exposed measure with the packing estimate bounds the relative entropy of the observations.

## Isotropy, moments and facets

**Theorem 3.** The volume bound holds with constants depending on $B,m$ for centrally symmetric polytopes with covariance exactly $I_n$ after a common public dilation. For any fixed positive integer $m$, all normalized moments of total degree at most $2m$ can be supplied exactly and held identical across the hard inputs. The radius ratio remains $4\sqrt n/L^{3/2}$.

**Theorem 4.** For $1/L\le\theta\le1/100$ there are such isotropic polytopes with at most $n^{C_{B,m}/\theta^3}$ facets and radius ratio $O_{B,m}(\theta\sqrt{n/L})$ requiring

$$
\Omega_{B,m}\left(\frac{n^{3-\theta}\theta^{10}}{\varepsilon^2 L^6(1+L\theta^2)}\right)
$$

queries in either model. For each fixed $\delta>0$ some polynomial facet budget rules out cost $O(n^{3-\delta})$ at constant error. The polynomial can depend on $\delta$. Setting $\theta=1/L$ gives the full volume bound with $\exp(O_{B,m}(L^4))$ facets. The algorithm has oracle access to the polytope and does not receive its inequalities.

## Feasible points and free samples

**Theorem 5.** On a family with $n^{O_m(1)}$ facets, exact isotropy and the common moments, producing feasible points $x_i$ and nonnegative weights $p_i$ summing to one with

$$
\det\left(\sum_i p_i x_i x_i^\top\right)
\ \ge\ e^{-c_m n/L}\det\operatorname{Cov}(\operatorname{Unif}(K))
$$

requires $\Omega_m(n^3/L^6)$ membership or exact line queries. This includes exact balancing and also holds for covariance about the weighted mean.

**Theorem 6.** Under the promises of Theorem 3, even with $b_s\le n^D$ free independent uniform samples for fixed $D>0$, the volume cost in either model is at least a constant depending only on $B,D,m$ times

$$
\max\left\{\frac{n^2}{\varepsilon^2 L^{15/2}},
\min\left\{\frac{n^3}{\varepsilon^2 L^{16}},
\frac{n^4}{b_s\varepsilon^4 L^{15}}\right\}\right\}.
$$

The last fraction is infinite at $b_s=0$. The full bound persists through $nL/\varepsilon^2$ samples.

## Partial observations of supporting normals

**Theorem 7.** At each endpoint of an exact line section, give the length of the lexicographically selected supporting normal with offset one and up to $k$ adaptively chosen scalar projections. For $0\le k\le n$ and $n^{-B}\le u\le1/2$, volume estimation to relative error $u$ requires $\Omega_{B,m}(n^3/(u^2 L^{16}(k+1)))$ calls even with the promises of Theorem 3. On general polytopes with polynomial radius ratio, rounding with centering and relative spectral approximation of the uncentered second moment each require $\Omega_B(n^3/(u^2 L(k+L)))$ calls. The paper also gives lower bounds when the number of projections varies between calls.

**Theorem 8.** With both free samples and partial normal information, the bound of Theorem 6 holds for the worst-case expectation of the sum of calls and requested scalar products. A limit of $k$ products per endpoint therefore incurs a factor of at most $1+2k$ in the call lower bound.

## Reproducing the checks

Run `tectonic main.tex` and `python3 verify.py` in this directory. The script uses the Python standard library (3.8 or newer). Appendix A describes the rational and numerical examples. The asymptotic bounds, including the conditional laws and the joint guarantee of Theorem 8, are analytic.

The [companion paper](https://doi.org/10.5281/zenodo.25572763) gives a separate $n^{5/2}$ dimension bound on polynomial-facet polytopes using two shifted Gaussian blocks.
