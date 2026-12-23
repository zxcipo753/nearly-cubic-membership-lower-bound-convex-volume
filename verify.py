#!/usr/bin/env python3
"""Standalone finite diagnostic checks for the nearly cubic membership-query
volume lower bound (Hermite tensor identities, modified first-violation
transcript coupling, and Poisson two-collection radial/KL/exposure estimates).

Uses only the Python standard library. None of these finite diagnostic tests
constitutes a formal proof-assistant verification of the asymptotic theorems.
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import math


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(a, b, tol=1e-9):
    require(abs(a - b) <= tol * (1 + abs(a) + abs(b)), (a, b, tol))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def diff(x, y):
    return tuple(a - b for a, b in zip(x, y))


def norm2(x):
    return dot(x, x)


def check_cap_hermite():
    """Exact rational checks of Hermite orthogonality, Wick translations,
    Gaussian jet second moments, and smoothed covariance mixed derivatives."""
    fac = math.factorial
    choose = math.comb

    def gm(k):
        return 0 if k % 2 else fac(k) // (2 ** (k // 2) * fac(k // 2))

    def herm(k, v=F(1)):
        return {k - 2 * a: choose(k, 2 * a) * gm(2 * a) * (-v) ** a for a in range(k // 2 + 1)}

    for i, j in product(range(11), repeat=2):
        z = sum(x * y * gm(r + t) for r, x in herm(i).items() for t, y in herm(j).items())
        require(z == fac(i) * (i == j), ("Hermite", i, j))

    def val(coeff, x, y):
        return sum(c * x**i * y**j for (i, j), c in coeff.items())

    def series(coeff, x, y, s, noise=False):
        def m(k, t):
            if noise:
                return sum(c * t**d for d, c in herm(k, F(1, s)).items())
            return sum(
                choose(k, d) * t ** (k - d) * gm(d) * F(1, s) ** (d // 2)
                for d in range(0, k + 1, 2)
            )

        a = [m(i, x) for i in range(17)]
        b = [m(i, y) for i in range(17)]
        return sum(c * a[i] * b[j] for (i, j), c in coeff.items())

    def jet(coeff, x, y):
        J = defaultdict(F)
        for (i, j), c in coeff.items():
            for r, t in product(range(i + 1), range(j + 1)):
                J[r, t] += c * choose(i, r) * choose(j, t) * x ** (i - r) * y ** (j - t)
        return J

    count = 0
    for degree in (2, 4, 6, 8):
        p = {
            (i, j): F((3 * i + 5 * j + 2 * i * j) % 7 - 3, 2 + i + j)
            for i in range(degree + 1)
            for j in range(degree + 1 - i)
        }
        for x, y in [(F(1), F(0)), (F(3, 5), F(4, 5)), (F(-12, 13), F(5, 13))]:
            J = jet(p, x, y)
            for s in (3, 29):
                corrected = defaultdict(F)
                for (i, j), c in p.items():
                    for r, a in herm(i, F(1, s)).items():
                        for t, b in herm(j, F(1, s)).items():
                            corrected[r, t] += a * b * c
                z, w = F(-1, 7), F(8, 11)
                require(
                    val(corrected, x + z, y + w) == series(J, z, w, s, True),
                    "translated Wick monomial",
                )
                mean = series(corrected, x, y, s)
                require(mean == val(p, x, y), "mean after artificial noise")
                square = defaultdict(F)
                for (i, j), c in corrected.items():
                    for (r, t), d in corrected.items():
                        square[i + r, j + t] += c * d
                second = sum(fac(i) * fac(j) * c * c / s ** (i + j) for (i, j), c in J.items())
                require(second == series(square, x, y, s), "Gaussian jet second moment")
                count += 1

    # Compare both sides of the smoothed covariance mixed-derivative identity.
    rho, delta = F(3, 5), F(3, 5)
    x, y = F(3, 5), F(-4, 5)
    cov = [[F(i == j) for j in range(6)] for i in range(6)]
    for i, j, c in [
        (0, 2, x * rho),
        (1, 2, y * rho),
        (0, 3, delta),
        (1, 4, delta),
        (2, 5, delta),
    ]:
        cov[i][j] = cov[j][i] = c

    @lru_cache(maxsize=16000)
    def pair(powers):
        if sum(powers) % 2:
            return F(0)
        if not sum(powers):
            return F(1)
        t = list(powers)
        i = next(j for j in range(6) if t[j])
        t[i] -= 1
        z = F(0)
        for j in range(6):
            if t[j] and cov[i][j]:
                t[j] -= 1
                z += (1 + t[j]) * cov[i][j] * pair(tuple(t))
                t[j] += 1
        return z

    prices = 0
    for d, e, f in [
        (1, 1, 2),
        (2, 2, 4),
        (3, 2, 5),
        (2, 4, 6),
        (4, 3, 7),
        (4, 4, 8),
        (2, 3, 3),
        (4, 2, 2),
    ]:
        p = {}
        for i, j in product(range(d + 1), range(e + 1)):
            if i + j <= f:
                p[i, j] = (
                    choose(d, i)
                    * choose(e, j)
                    * choose(f, i + j)
                    * fac(i + j)
                    * gm(d - i)
                    * gm(e - j)
                    * gm(f - i - j)
                    * rho ** (i + j)
                )
        J = jet(p, x, y)
        for i in range(5):
            for j in range(5 - i):
                raw = F(0)
                for t, ca in herm(i).items():
                    for v, cb in herm(j).items():
                        for z, cc in herm(i + j).items():
                            raw += ca * cb * cc * pair((d, e, f, t, v, z))
                require(
                    raw * (rho / delta**2) ** (i + j) == J[i, j] * fac(i) * fac(j),
                    ("smoothed covariance derivative", d, e, f, i, j),
                )
                prices += 1
    pair.cache_clear()
    print(
        "A  Gaussian identities: 121 orthogonality, %d exact Wick translations "
        "and second moments, %d mixed derivatives" % (count, prices)
    )


def check_cap_transcripts():
    """Exact enumeration of finite modified first-violation transcripts,
    one-sided exponential compensators, and Donsker-Varadhan change of measure."""
    n, q = 3, 5
    atoms = range(5)
    weights = (1, 2, 3, 5, 11)
    den = sum(weights)

    def mass(cell):
        return sum(weights[i] for i in cell)

    def score(cell, j):
        return F(sum(weights[i] * ((3 * i + 2 * j + i * j) % 7 - 3) for i in cell), 3 * mass(cell))

    lam = F(1, 32)
    checked = discrepancies = overlaps = 0
    for v in range(8):
        tau = F(1, [17, 10, 8, 5][v % 4])
        groups = {}
        for array in product(atoms, repeat=n):
            key, dev, counters = [], 0, 0
            cells, hit = [tuple(atoms)] * n, [False] * n
            early = F(0)
            idx = [None] * n
            late = {}
            for step in range(q):
                seed = v + 3 * step + sum((i + 1) * a for i, a in enumerate(key))
                for rank in range(n):
                    row = (rank + seed) % n
                    before = cells[row]
                    threshold = 1 + (seed + 3 * row + step * step) % 4
                    rev = (seed + row + rank) % 2
                    yes = tuple(i for i in before if (4 - i if rev else i) >= threshold)
                    no = tuple(i for i in before if i not in yes)
                    small = min(mass(yes), mass(no)) < tau * (mass(before) if hit[row] else den)
                    actual = array[row] in yes
                    answer = (mass(yes) > mass(no)) if small else actual
                    dev += int(answer != actual)
                    if not small:
                        cells[row] = yes if answer else no
                    c = cells[row]
                    if hit[row]:
                        level = int(mass(before) * 3 <= den)
                        k = row, level
                        label = (idx[row] + level) % 3
                        late.setdefault(k, [score(before, label), score(before, label)])
                        late[k][1] = score(c, label)
                        counters += int(c != before)
                    else:
                        require(mass(c) >= tau * den, "first-disclosure cell")
                        early += score(c, 2) - score(before, 2)
                        if answer:
                            hit[row] = True
                            idx[row] = (seed + row + mass(c)) % 3
                    if answer:
                        key.append(1 + row)
                        break
                else:
                    key.append(0)
            prod_bet = F(1)
            for a, b in late.values():
                prod_bet *= 1 + lam * (b - a)
            result = tuple(cells), early, prod_bet, sum(hit), counters
            key = tuple(key)
            item = groups.setdefault(key, [result, set(), 0])
            require(item[0] == result, "transcript determines the stopping rules")
            item[1].add(array)
            item[2] += dev * math.prod(weights[i] for i in array)
        avg, mass_sum, bad, exp_sum = F(0), F(0), F(0), 0.0
        for key, ((cells, early, bet, n_hit, nc), points, errors) in groups.items():
            require(points == set(product(*cells)), "product leaf even when tests are skipped")
            mass_cell = F(math.prod(mass(c) for c in cells), den**n)
            p_leaf = F(sum(math.prod(weights[i] for i in a) for a in points), den**n)
            require(p_leaf == mass_cell, "mass of product leaf")
            avg += bet * p_leaf
            mass_sum += p_leaf
            bad += F(errors, den**n)
            exp_sum += float(p_leaf) * math.exp(float(lam * early - 128 * lam * lam * n_hit))
            checked += 1
            discrepancies += int(errors > 0)
            overlaps += int(nc > 0 and n_hit >= 2)
        require(avg == mass_sum == 1 and exp_sum <= 1 + 1e-12, "interleaved row bets")
        require(bad <= 2 * n * q * tau, "cost of discarding rare answers")
    require(discrepancies > 0 and overlaps > 0, "nontrivial adaptive examples")

    cases = 0
    for p, x, a in product(
        (0.0, 1.0e-10, 0.001, 0.1, 0.5, 0.99, 1.0 - 1.0e-10, 1.0),
        (-6.0, -4.0, -0.1, 0.0, 2.0, 6.0),
        (-0.01, -0.001, 0.0001, 0.008, 0.01),
    ):
        e = p * math.exp(a * (1 - p) * x - 128 * a * a) + (1 - p) * math.exp(-a * p * x)
        require(e <= 1 + 4.0e-16, ("one-sided compensation", p, x, a))
        cases += 1

    prior = (F(1, 4), F(1, 3), F(5, 12))
    scores = (F(-2), F(1, 4), F(3))
    tilted = (F(2, 7), F(4, 7), F(1, 7))
    KL = sum(float(t) * math.log(float(t / p)) for t, p in zip(tilted, prior))
    for a in (-1.0, -0.01, 0.1, 2.0):
        log_avg = math.log(sum(float(p) * math.exp(a * float(s)) for p, s in zip(prior, scores)))
        require(a * float(dot(tilted, scores)) <= KL + log_avg + 1.0e-12, "change of measure")
    print(
        "B  Modified first violations: %d exact leaves, %d with discrepancies, "
        "%d with later refinements and multiple hits, %d compensators"
        % (checked, discrepancies, overlaps, cases)
    )


def check_cap_volume():
    """Numerical and exact checks for the second Poisson collection of cuts."""

    def tail(z):
        return math.erfc(z / math.sqrt(2)) / 2

    def quad(func, limit, steps):
        h = limit / steps
        return (
            h
            * (func(0.0) + func(limit) + math.fsum((2 + 2 * (i % 2)) * func(h * i) for i in range(1, steps)))
            / 3
        )

    radials = 0
    for n, a, b, A in [
        (4096, 1.8, 2.5, 4.0),
        (8192, 2.1, 2.0, 6.0),
        (16384, 2.9, 2.3, 15.0),
        (32768, 3.0, 3.6, 30.0),
    ]:
        N, nu = math.ceil(2 / tail(a)), 4.0
        for eps in (0.5, 0.05, 1.0e-5):
            vals = []
            for j in (0, 1):
                M = (nu + 8 * j * eps) / (2 * tail(b))
                h = (
                    N * 2 * tail(a) * (a * a + 1) / (1 - 2 * tail(a))
                    + M * 2 * tail(b) * (A + b) * (b + 1 / b)
                ) / n
                require(0 < h < 0.2, "finite radial test range")

                def logS(x):
                    t = math.exp(x / n)
                    return N * math.log1p(-2 * tail(a * t)) - 2 * M * tail((A + b) * t - A)

                base = logS(0.0)
                for z in (0.025, 0.1, 1.0, 5.0, 12.0, 50.0):
                    require(-1e-13 <= (logS(z) - base) / z <= h + 1.0e-12, "radial logarithmic slope")

                def integrand(x):
                    return math.exp(logS(x) - base - x)

                norm = quad(integrand, 62.0, 2048)
                rad = quad(lambda x: integrand(x) * math.exp(-2 * x / n), 62.0, 2048) / norm
                require(
                    1.0 <= norm <= 1 / (1 - h) + 1e-7 and 1.0 - 4 / n < rad < 1.0,
                    "integrated radial probability and moment",
                )
                vals.append(base + math.log(norm))
                radials += 1
            ratio = (vals[0] - vals[1]) / eps
            require(7 < ratio <= 8 + 1e-8, "separation persists at small error")

    for b, c in product((0.2, 1.0, 2.0, 3.5), (-0.5, -0.3, 0.0, 0.2, 0.5)):
        s = math.sqrt(1 - c * c)

        def kernel(t):
            x = t + b
            return (
                2
                * math.exp(-x * x / 2)
                / math.sqrt(2 * math.pi)
                * (tail((b - c * x) / s) + tail((b + c * x) / s))
            )

        both = quad(kernel, 11.0, 1024)
        require(0 < both <= 4 * tail(2 * b / math.sqrt(3)) + 1e-12, "absolute pair of cuts")
        if c == 0:
            close(both, (2 * tail(b)) ** 2, 1.0e-9)

    def pois(a, k):
        return math.exp(-a) * a**k / math.factorial(k)

    kl_cases = 0
    for base, larger, first in product((0.4, 1.0, 2.25), (2.5, 4.0), (0.05, 0.25, 0.55)):
        full = fresh = repeated = 0.0
        kappa = base * math.log(base / larger) - base + larger
        for t in range(41):
            p = pois(first * base, t)
            new = (0.0, (1 - first) / 3, 1 - first)[t % 3]
            fresh += p * (first + new)
            repeated += p * (2 * first + new)
            for r in range(41 if new else 1):
                p0 = p * pois(new * base, r)
                p1 = pois(first * larger, t) * pois(new * larger, r)
                if p0:
                    full += p0 * math.log(p0 / p1)
        close(full, kappa * fresh, 1.0e-11)
        require(full < kappa * repeated - 1e-7, "double counting repeated cuts")
        require(kappa <= (larger - base) ** 2 / (2 * base), "cost of a small intensity change")
        kl_cases += 1

    unit = [(F(1), F(0)), (F(0), F(1)), (F(-1), F(0))]
    shifted = [(F(99, 101), F(20, 101)), (F(20, 101), F(99, 101)), (F(-99, 101), F(20, 101))]
    tests = 0
    for u, v in zip(unit, shifted):
        require(norm2(u) == norm2(v) == 1 and norm2(diff(u, v)) <= F(1, 25), "nearby directions")
        for x, y in product(range(-10, 11), repeat=2):
            z = (F(x, 3), F(y, 3))
            if abs(dot(v, z)) > 2:
                require(
                    abs(dot(u, z)) > F(7, 4) or abs(dot(diff(v, u), z)) > F(1, 4),
                    "exposure cover",
                )
            tests += 1
    print(
        "C  Volume: %d radial integrals, 20 Gaussian pairs, %d adaptive Poisson "
        "laws, %d exact exposure tests" % (radials, kl_cases, tests)
    )


def main():
    check_cap_hermite()
    check_cap_transcripts()
    check_cap_volume()
    print("PASS  all standalone nearly-cubic volume lower bound checks complete")


if __name__ == "__main__":
    main()
