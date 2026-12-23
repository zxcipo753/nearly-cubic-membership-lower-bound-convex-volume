# Nearly Cubic Membership-Query Lower Bounds for Convex-Body Volume Estimation

Qian Peng and Peiwei Wu · December 24, 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Finite diagnostic checks](verify.py)

Knowing the center and an accurate covariance approximation lets a volume algorithm skip rounding. We show that the remaining problem still requires nearly cubic query complexity at constant accuracy. One collection of Gaussian slabs limits the number of separated directions an adaptive algorithm can reach. A second, independent Poisson collection changes the volume while limiting the information exposed by all queries in each angular neighborhood.

## Theorem 1. Relative volume

Let $L=\log n$ with natural logarithms, and let $B_n$ be the closed Euclidean unit ball. Fix $B>0$. For all sufficiently large $n$ and each $n^{-B}\le\varepsilon\le 1/2$, consider centrally symmetric convex bodies $K=-K$ in $\mathbb R^n$ with known center $0$ and supplied bounds

$$
\frac{L^8}{4\sqrt n}B_n\subseteq K\subseteq B_n,\qquad
\left\|n\,\operatorname{Cov}(\operatorname{Unif}(K))-I_n\right\|_{\mathrm{op}}\le\frac{10}{n}.
$$

Every randomized classical algorithm that returns an estimate in $[(1-\varepsilon)|K|,(1+\varepsilon)|K|]$ with probability at least $2/3$ on each such input requires

$$
\sup_K \mathbb E_K T\ \ge\ c_B\,\frac{n^3}{\varepsilon^2 L^{250}}
$$

for a constant $c_B>0$. Here $T$ counts exact membership queries, which may be fully adaptive, with unrestricted computation and measurable rules. The same bound holds for polytopes with no facet budget. At fixed accuracy it excludes every fixed power saving on $n^3$ and leaves logarithmic savings open.

## Theorem 2. Adaptive angular packing

Let $\overline\Phi$ be the standard normal upper tail. Put

$$
a=L^8,\quad \mu=n/L^{22},\quad
N=\left\lceil\mu/\overline\Phi(a)\right\rceil,\quad
r_0=1-L^{-17},\quad \omega=L^{-2}.
$$

For independent $Z_i\sim\mathcal N(0,I_n)$ define

$$
D=\{x\in B_n: |Z_i\cdot x|\le a\ \text{for all }1\le i\le N\}.
$$

Fix $F>0$. For sufficiently large $n$ and $1\le q\le n^F$, let any adaptive strategy make at most $q$ queries to $D$. Let $M$ be the largest size of a sublist of accepted queries with norm at least $r_0$ and pairwise Euclidean distances at least $\omega$ between their unit directions. For an absolute $c>0$ and a constant $C_F$,

$$
\Pr\left\{M\le C_F\,qL^{224}/n^2\right\}\ge 1-\exp(-cL^2).
$$

The strategy may use any seed and auxiliary data jointly independent of the array. The oracle may reject exterior points immediately and, inside the ball, return the index and sign of the first violated slab inequality in a fixed public order. The barrier normals remain hidden.

The construction uses $\exp(L^{16}/2+O(L))$ slabs. The [companion paper on polynomially many facets](https://doi.org/10.5281/zenodo.25572763) proves a separate bound in that regime.

## Build and check

Run these commands from the directory containing the source with Tectonic and Python 3 installed.

~~~sh
tectonic main.tex
python3 -I -B -W error verify.py
~~~

Tectonic produces [main.pdf](main.pdf). The script uses only the Python standard library. It checks finite Hermite identities, discrete decision trees, numerical radial and Poisson calculations, and angular inclusions. Appendix A describes the exact and numerical checks. Both asymptotic theorems are proved analytically.

## License

[Creative Commons Attribution 4.0 International](LICENSE).
