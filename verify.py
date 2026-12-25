#!/usr/bin/env python3
"""Finite diagnostics for Nearly Cubic Membership-Query Lower Bounds
for Convex-Body Volume Estimation. Python 3.8+ and the standard library.
See Appendix A for coverage and the distinction between rational identities
and numerical examples. The asymptotic arguments are analytic.
"""
import math
import random
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product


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
    """Hermite identities on polynomials, with all operations in the rationals."""
    from functools import lru_cache
    fac = math.factorial
    choose = math.comb

    def gm(k):
        return 0 if k % 2 else fac(k) // (2 ** (k // 2) * fac(k // 2))

    # Coefficients of the Wick monomial of degree k for noise variance v.
    def herm(k, v=F(1)):
        return {k-2*a: choose(k, 2*a)*gm(2*a)*(-v)**a for a in range(k//2+1)}

    inner_products = 0
    for i, j in product(range(11), repeat=2):
        z = sum(x*y*gm(r+t) for r, x in herm(i).items() for t, y in herm(j).items())
        require(z == fac(i) * (i == j), ("Hermite", i, j))
        inner_products += 1

    def val(coeff, x, y):
        return sum(c*x**i*y**j for (i, j), c in coeff.items())

    def series(coeff, x, y, s, noise=False):
        # Conditional means by direct expansion in independent scalar moments.
        def m(k, t):
            if noise:
                return sum(c*t**d for d, c in herm(k, F(1, s)).items())
            return sum(choose(k, d)*t**(k-d)*gm(d)*F(1, s)**(d//2)
                       for d in range(0, k+1, 2))
        a = [m(i, x) for i in range(17)]
        b = [m(i, y) for i in range(17)]
        return sum(c*a[i]*b[j] for (i, j), c in coeff.items())

    def jet(coeff, x, y):
        # Taylor coefficients at any rational direction.
        J = defaultdict(F)
        for (i, j), c in coeff.items():
            for r, t in product(range(i+1), range(j+1)):
                J[r, t] += c*choose(i, r)*choose(j, t)*x**(i-r)*y**(j-t)
        return J

    count = 0
    for degree in (2, 4, 6, 8):
        p = {(i, j): F((3*i + 5*j + 2*i*j) % 7 - 3, 2+i+j)
             for i in range(degree+1) for j in range(degree+1-i)}
        for x, y in [(F(1), F(0)), (F(3, 5), F(4, 5)), (F(-12, 13), F(5, 13))]:
            J = jet(p, x, y)
            for s in (3, 29):
                corrected = defaultdict(F)
                for (i, j), c in p.items():
                    for r, a in herm(i, F(1, s)).items():
                        for t, b in herm(j, F(1, s)).items():
                            corrected[r, t] += a*b*c
                z, w = F(-1, 7), F(8, 11)
                require(val(corrected, x+z, y+w) == series(J, z, w, s, True),
                        "translated Wick monomial")
                mean = series(corrected, x, y, s)
                require(mean == val(p, x, y), "mean after artificial noise")
                square = defaultdict(F)
                for (i, j), c in corrected.items():
                    for (r, t), d in corrected.items():
                        square[i+r, j+t] += c*d
                second = sum(fac(i)*fac(j)*c*c/s**(i+j) for (i, j), c in J.items())
                require(second == series(square, x, y, s), "Gaussian jet second moment")
                count += 1

    # Directly compare the two sides of the mixed derivative formula.
    # Order of the coordinates in the Wick pairing is Z1,Z2,Y,V1,V2,W0.
    rho, delta = F(3, 5), F(3, 5)  # eta=4/5 and theta=15/16
    x, y = F(3, 5), F(-4, 5)
    cov = [[F(i == j) for j in range(6)] for i in range(6)]
    for i, j, c in [(0, 2, x*rho), (1, 2, y*rho), (0, 3, delta),
                    (1, 4, delta), (2, 5, delta)]:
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
                z += (1+t[j])*cov[i][j]*pair(tuple(t))
                t[j] += 1
        return z

    prices = order_zero = 0
    for d, e, f in [(1, 1, 2), (2, 2, 4), (3, 2, 5), (2, 4, 6),
                    (4, 3, 7), (4, 4, 8), (2, 3, 3), (4, 2, 2)]:
        p = {}
        for i, j in product(range(d+1), range(e+1)):
            if i+j <= f:
                p[i, j] = (choose(d, i)*choose(e, j)*choose(f, i+j)*fac(i+j)
                           *gm(d-i)*gm(e-j)*gm(f-i-j)*rho**(i+j))
        J = jet(p, x, y)
        for i in range(5):
            for j in range(5-i):
                raw = F(0)
                for t, ca in herm(i).items():
                    for v, cb in herm(j).items():
                        for z, cc in herm(i+j).items():
                            raw += ca*cb*cc*pair((d, e, f, t, v, z))
                require(raw*(rho/delta**2)**(i+j) == J[i, j]*fac(i)*fac(j),
                        ("smoothed covariance derivative", d, e, f, i, j))
                prices += 1
                order_zero += int(i+j == 0)
    pair.cache_clear()
    print("Gaussian identities: %d inner products, %d Wick translations with moments, "
          "%d evaluations of orders 0-4 (%d of order 0)"
          % (inner_products, count, prices, order_zero))


def check_frequency_and_depth():
    """Check formal differentiation and selected scale calculations, without asymptotic claims."""
    derivatives = 0
    for x, u, z in product([F(-5, 3), F(0), F(7, 4)], [F(-3, 5), F(1), F(0)],
                           [F(-2, 7), F(0), F(4, 3)]):
        # Differentiate the quadratic exponential using its first-order ODE.
        prev, curr = F(0), F(1)
        he = [F(1), x]
        for j in range(1, 17):
            he.append(x*he[j] - j*he[j-1])
        for j in range(17):
            translated = z**j * sum(math.comb(j, k)*(-z*u)**k*he[j-k]
                                     for k in range(j+1))
            require(curr == translated, ("frequency derivative", j, x, u, z))
            prev, curr = curr, z*(x-z*u)*curr - j*z*z*prev
            derivatives += 1

    # Exact exponents for the closest signed site, charging a full layer of depth.
    for j in range(1001):
        require(2*(j+1)-F(max(400, j*j), 8) <= -8, ("remote", j))
    for L in (100, 237, 1000, 10301):
        for theta in (F(1, L), F(1, 100)):
            for U in (1, 7, 300):
                a2 = U*L/theta**2
                packing = a2**4*L + a2**3*L**3
                require(a2*packing == U**5*L**6/theta**10 + U**4*L**7/theta**8,
                        "facet scaling")
        # At large L the interior at floor(L/100) costs at most n^(-4).
        require(1024*(L//100) >= 4*L, "deep layers")
    # Bound the geometric series of excess exposure using an exact rational majorant.
    require(sum(F(1, 2)**((512-4)*j) for j in range(25)) < F(1001, 1000),
            "layer sum")
    # Each visited higher level has cost at least half its value in accumulated charges.
    for increments in product((0, 1, 2, 5, 12), repeat=5):
        cost, visited = 1, set()
        for inc in increments:
            if cost >= 2:
                visited.add(1 << (cost.bit_length()-1))
            cost += inc
        require(sum(visited) <= 4*sum(increments), "visited levels")
    print("Frequency differentiation: %d exact identities. Depth and scale checks passed."
          % derivatives)


def check_cap_transcripts():
    """Independently enumerate arrays and regroup them by modified transcripts."""
    n, q = 3, 5
    atoms = range(5)
    weights = (1, 2, 3, 5, 11)
    den = sum(weights)

    def mass(cell):
        return sum(weights[i] for i in cell)

    def score(cell, j):
        return F(sum(weights[i]*((3*i+2*j+i*j) % 7-3) for i in cell), 3*mass(cell))

    interval_lam = F(1, 32)
    early_lams = (F(-1, 100), F(1, 100))
    skipped_leaves = exponentials = 0
    checked = discrepancies = overlaps = 0
    for v in range(8):
        tau = F(1, [17, 10, 8, 5][v % 4])
        groups = {}
        for array in product(atoms, repeat=n):
            key, dev, counters = [], 0, 0
            cells, hit = [tuple(atoms)]*n, [False]*n
            early = F(0)
            performed = skipped = 0
            idx = [None]*n
            late = {}
            for step in range(q):
                seed = v+3*step+sum((i+1)*a for i, a in enumerate(key))
                for rank in range(n):
                    row = (rank+seed) % n
                    before = cells[row]
                    threshold = 1+(seed+3*row+step*step) % 4
                    rev = (seed+row+rank) % 2
                    yes = tuple(i for i in before if (4-i if rev else i) >= threshold)
                    no = tuple(i for i in before if i not in yes)
                    small = min(mass(yes), mass(no)) < tau*(mass(before) if hit[row] else den)
                    actual = array[row] in yes
                    answer = (mass(yes) > mass(no)) if small else actual
                    dev += int(answer != actual)
                    if not small:
                        cells[row] = yes if answer else no
                    c = cells[row]
                    if hit[row]:
                        # The level is determined before refinement and never decreases.
                        level = int(mass(before)*3 <= den)
                        k = row, level
                        label = (idx[row]+level) % 3
                        late.setdefault(k, [score(before, label), score(before, label)])
                        late[k][1] = score(c, label)
                        counters += int(c != before)
                    else:
                        require(mass(c) >= tau*den, "first-disclosure cell")
                        early += score(c, 2)-score(before, 2)
                        if answer:
                            # A deterministic report changes disclosure status,
                            # but contributes no factor to the early exponential.
                            if small:
                                skipped += 1
                            else:
                                performed += 1
                            hit[row] = True
                            idx[row] = (seed+row+mass(c)) % 3
                    if answer:
                        key.append(1+row)
                        break
                else:
                    key.append(0)
            prod_bet = F(1)
            for a, b in late.values():
                prod_bet *= 1+interval_lam*(b-a)
            require(performed + skipped == sum(hit), "first-failure accounting")
            result = tuple(cells), early, prod_bet, performed, skipped, counters
            key = tuple(key)
            item = groups.setdefault(key, [result, set(), 0])
            require(item[0] == result, "transcript determines the stopping rules")
            item[1].add(array)
            item[2] += dev*math.prod(weights[i] for i in array)
        avg, mass_sum, bad = F(0), F(0), F(0)
        exp_terms = {a: [] for a in early_lams}
        for key, ((cells, early, bet, performed, skipped, nc), points, errors) in groups.items():
            require(points == set(product(*cells)), "product leaf even when tests are skipped")
            mass_cell = F(math.prod(mass(c) for c in cells), den**n)
            p_leaf = F(sum(math.prod(weights[i] for i in a) for a in points), den**n)
            require(p_leaf == mass_cell, "mass of product leaf")
            avg += bet*p_leaf
            mass_sum += p_leaf
            bad += F(errors, den**n)
            for a in early_lams:
                exponent = a*early - 128*a*a*performed
                exp_terms[a].append(float(p_leaf)*math.exp(float(exponent)))
            skipped_leaves += int(skipped > 0)
            checked += 1
            discrepancies += int(errors > 0)
            overlaps += int(nc > 0 and performed + skipped >= 2)
        require(avg == mass_sum == 1, "interleaved row bets")
        for a in early_lams:
            require(math.fsum(exp_terms[a]) <= 1+1e-12, ("early exponential", v, a))
            exponentials += 1
        require(bad <= 2*n*q*tau, "cost of discarding rare answers")
    require((checked, discrepancies, overlaps, skipped_leaves) == (156, 86, 138, 128),
            "coverage of performed and skipped first failures")

    # Test the one-sided compensator at both signs, including extreme probabilities.
    cases = 0
    for p, x, a in product((0., 1.e-10, .001, .1, .5, .99, 1.-1.e-10, 1.),
                           (-6., -4., -.1, 0., 2., 6.),
                           (-.01, -.001, .0001, .008, .01)):
        e = p*math.exp(a*(1-p)*x-128*a*a)+(1-p)*math.exp(-a*p*x)
        require(e <= 1+4.e-16, ("one-sided compensation", p, x, a))
        cases += 1

    # Relative entropy is on the argument list, not on the query histories.
    prior = (F(1, 4), F(1, 3), F(5, 12))
    scores = (F(-2), F(1, 4), F(3))
    tilted = (F(2, 7), F(4, 7), F(1, 7))
    KL = sum(float(t)*math.log(float(t/p)) for t, p in zip(tilted, prior))
    parameters = (-1., -.01, .1, 2.)
    for a in parameters:
        log_avg = math.log(sum(float(p)*math.exp(a*float(s)) for p, s in zip(prior, scores)))
        require(a*float(dot(tilted, scores)) <= KL+log_avg+1.e-12, "change of measure")
    print("Modified first violations: %d exact leaves, %d with discrepancies, "
          "%d with later refinements and multiple hits, %d with skipped first hits, "
          "%d early exponentials (lambda = +/-0.01), %d compensators, %d entropy tests"
          % (checked, discrepancies, overlaps, skipped_leaves, exponentials, cases, len(parameters)))


def check_cap_volume():
    """Small numerical and exact checks for the second population of cuts."""
    def tail(z):
        return math.erfc(z/math.sqrt(2))/2

    def quad(func, limit, steps):
        h = limit/steps
        return h*(func(0.)+func(limit)+math.fsum((2+2*(i % 2))*func(h*i)
                                                 for i in range(1, steps)))/3

    # Fixed parameters chosen to have a visible shell but avoid tiny floating tails.
    radials = gaps = gaussian_pairs = 0
    for n, a, b, A in [(4096, 1.8, 2.5, 4.), (8192, 2.1, 2., 6.),
                       (16384, 2.9, 2.3, 15.), (32768, 3., 3.6, 30.)]:
        N, nu = math.ceil(2/tail(a)), 4.
        for eps in (.5, .05, 1.e-5):
            vals = []
            for j in (0, 1):
                M = (nu+8*j*eps)/(2*tail(b))
                h = (N*2*tail(a)*(a*a+1)/(1-2*tail(a))+
                     M*2*tail(b)*(A+b)*(b+1/b))/n
                require(0 < h < .2, "finite radial test range")

                def logS(x):
                    t = math.exp(x/n)
                    return N*math.log1p(-2*tail(a*t))-2*M*tail((A+b)*t-A)

                base = logS(0.)
                for z in (.025, .1, 1., 5., 12., 50.):
                    require(-1e-13 <= (logS(z)-base)/z <= h+1.e-12,
                            "radial logarithmic slope")

                def integrand(x):
                    return math.exp(logS(x)-base-x)

                norm = quad(integrand, 62., 2048)
                rad = quad(lambda x: integrand(x)*math.exp(-2*x/n), 62., 2048)/norm
                require(1. <= norm <= 1/(1-h)+1.e-7 and 1.-4/n < rad < 1.,
                        "integrated radial probability and moment")
                vals.append(base+math.log(norm))
                radials += 1
            ratio = (vals[0]-vals[1])/eps
            require(7 < ratio <= 8+1.e-8, "separation persists at small error")
            gaps += 1
    # Compare the signed-pair tail with a direct one-dimensional integral.
    for b, c in product((.2, 1., 2., 3.5), (-.5, -.3, 0., .2, .5)):
        s = math.sqrt(1-c*c)
        def kernel(t):
            x = t+b
            return (2*math.exp(-x*x/2)/math.sqrt(2*math.pi) *
                    (tail((b-c*x)/s)+tail((b+c*x)/s)))
        both = quad(kernel, 11., 1024)
        require(0 < both <= 4*tail(2*b/math.sqrt(3))+1.e-12, "absolute pair of cuts")
        if c == 0:
            close(both, (2*tail(b))**2, 1.e-9)
        gaussian_pairs += 1

    # Two random counts. A repeated answer would reproduce the first count.
    # Only the excessive comparison charge below includes its mass twice.
    def pois(a, k):
        return math.exp(-a)*a**k/math.factorial(k)

    kl_cases = 0
    for base, larger, first in product((.4, 1., 2.25), (2.5, 4.), (.05, .25, .55)):
        full = fresh = repeated = 0.
        kappa = base*math.log(base/larger)-base+larger
        for t in range(41):
            p = pois(first*base, t)
            new = (0., (1-first)/3, 1-first)[t % 3]
            fresh += p*(first+new)
            repeated += p*(2*first+new)
            for r in range(41 if new else 1):
                p0 = p*pois(new*base, r)
                p1 = pois(first*larger, t)*pois(new*larger, r)
                if p0:
                    full += p0*math.log(p0/p1)
        close(full, kappa*fresh, 1.e-11)
        require(full < kappa*repeated-1.e-7, "double counting repeated cuts")
        require(kappa <= (larger-base)**2/(2*base), "cost of a small intensity change")
        kl_cases += 1

    # Finite pathwise check with explicit Gaussian test vectors replaced by points.
    unit = [(F(1), F(0)), (F(0), F(1)), (F(-1), F(0))]
    shifted = [(F(99, 101), F(20, 101)), (F(20, 101), F(99, 101)),
               (F(-99, 101), F(20, 101))]
    tests = 0
    for u, v in zip(unit, shifted):
        require(norm2(u) == norm2(v) == 1 and norm2(diff(u, v)) <= F(1, 25),
                "nearby directions")
        for x, y in product(range(-10, 11), repeat=2):
            z = (F(x, 3), F(y, 3))
            if abs(dot(v, z)) > 2:
                require(abs(dot(u, z)) > F(7, 4) or abs(dot(diff(v, u), z)) > F(1, 4),
                        "exposure cover")
            tests += 1
    print("Volume: %d radial cases, %d log gaps, %d Gaussian pairs, %d adaptive Poisson "
          "laws, %d exact exposure tests" % (radials, gaps, gaussian_pairs, kl_cases, tests))


def check_cap_stronger_oracles():
    """Signed test, exact coordinate conditioning, stopping, and record charges."""
    from itertools import permutations

    def quad(func, lo=-12., hi=12., steps=1536):
        h = (hi-lo)/steps
        return h*(func(lo)+func(hi)+math.fsum(
            (2+2*(i % 2))*func(lo+i*h) for i in range(1, steps)))/3

    def phi(z):
        return math.exp(-z*z/2)/math.sqrt(2*math.pi)

    def tail(z):
        return math.erfc(z/math.sqrt(2))/2

    def state(t):
        return (t-2.)*math.exp(-.5*(t-4.)**2)/3.

    convolutions = initial = 0
    for t in (-11., -4., -1., -.1, -.01, 0., .01, .1, 1., 2., 4., 8., 11.):
        left = quad(lambda z: phi(z)*state(t+z))
        right = t*math.exp(-.25*(t-4.)**2)/(6*math.sqrt(2.))
        close(left, right, 3.e-13)
        require(right*t >= 0, "sign at the barrier threshold")
        convolutions += 1
    for b in (1.2, 2., 3., 6., 20., 100., 500.):
        c = .25+.5/(b*b)
        signed = quad(lambda t: t*math.exp(-4+t-c*t*t), -18., 20.)
        value = math.exp(-4+.25/c)*math.sqrt(math.pi/c)/(2*c)
        close(signed, value, 1.e-12)
        require(value > 0, "positive initial signed mass despite pointwise sign")
        initial += 1

    # Relative density upper bound for any exact measured coordinate in the density bound.
    ns = 0
    for beta, m, u in product((F(3, 5), F(4, 5), F(12, 13)), range(-7, 8), range(-10, 11)):
        delta2 = 1-beta**2
        lhs = F(u*u, 2)-(u-beta*m)**2/(2*delta2)
        require(lhs == F(m*m, 2)-(beta*u-m)**2/(2*delta2), "density peak")
        ns += 1

    # Observe z on a standard Gaussian plane subject to |v+s*z-t| <= h.
    # Compare the slice density with direct Gaussian convolution and verify
    # the cancellation in the exponential charge bound, even for a thin strip.
    n_slice = 0
    for slope, width, loc in product((-3., -.5, .25, 2.), (.15, 1.5), (-2., .1, 2.5)):
        scale = math.sqrt(1+slope*slope)
        mass = tail((loc-width)/scale)-tail((loc+width)/scale)
        def density(z):
            mid = loc-slope*z
            return (tail(mid-width)-tail(mid+width))*phi(z)/mass
        close(quad(density), 1., 1.e-10)
        for delta in (.05, .5):
            # density times exp(positive part of the information increment).
            # Use its equivalent expression, which retains tiny residual slices.
            charge = quad(lambda z: max(density(z), phi(z)*math.exp(z*z/4)/delta))
            require(charge <= 1.+math.sqrt(2)/delta+1.e-6, "residual density cancellation")
            n_slice += 1

    # A small interleaving with two rows. For each row a new observation may
    # produce a large scalar change or enter a rare high-information branch.
    # Evaluate the correction on the whole conditional law, then enumerate
    # outcomes, checking martingality of the interval product at the leaves.
    probs = (F(1, 20), F(1, 10), F(7, 20), F(1, 2))
    price = F(1, 43)
    stop_counts = [0, 0, 0]

    def observe(turn, active, vals, corr, account):
        if turn == 6 or not any(active):
            return math.prod(1+price*x for x in account)
        i = turn % 2
        if not active[i]:
            return observe(turn+1, active, vals, corr, account)
        moves = (F(4+turn), F(-5-turn), F((turn % 3)-1, 4))
        moves += (-dot(probs[:3], moves)/probs[3],)
        require(dot(probs, moves) == 0, "parent is conditional mean")
        safe = [k != 0 and abs(vals[i]+m) <= 3 for k, m in enumerate(moves)]
        bias = sum(p*m for p, m, good in zip(probs, moves, safe) if good)
        if corr[i]+abs(bias) > 1:
            flags = list(active)
            flags[i] = False
            stop_counts[0] += 1
            return observe(turn+1, flags, vals, corr, account)
        total = F(0)
        for p, m, good in zip(probs, moves, safe):
            f, v, c, a = map(list, (active, vals, corr, account))
            f[i] = good
            v[i] += m*good
            c[i] += abs(bias)
            a[i] += m*good-bias
            require(abs(a[i]) <= 7 and c[i] <= 1, "predictable stop")
            stop_counts[1 if good else 2] += 1
            total += p*observe(turn+1, f, v, c, a)
        return total

    interleavings = 0
    for x, y in product((-2, 0, 1, 2), repeat=2):
        zeros = [F(0), F(0)]
        cost = observe(0, [True, True], [F(x), F(y)], zeros, zeros)
        require(cost == 1, "product after adaptive compensation")
        interleavings += 1
    require(all(stop_counts), "correction cap and both branches exercised")

    # For each prefix set count the last choices that strictly shrink the
    # intersection. Include ties, singletons and disjoint or empty intervals.
    def cut(a, b):
        if a is None or b is None:
            return None
        low, high = max(a[0], b[0]), min(a[1], b[1])
        return (low, high) if low <= high else None

    def intersect(rows):
        z = (-10, 10)
        for row in rows:
            z = cut(z, row)
        return z

    nsets = norders = 0
    for family in [((-8, 9), (-5, 4), (-8, 7), (-3, 4), (-1, 3), (-8, 7)),
                   ((2, 3), (-3, 3), (0, 2), (-9, 2), (2, 9), (2, 2)),
                   ((-9, -3), (-5, 3), (1, 2), (-1, 1), (-10, 4), (-4, 0)),
                   (None, (-9, 1), (-3, 4), (-10, -2), (4, 4), (2, 2))]:
        for size in range(1, len(family)+1):
            for rows in combinations(family, size):
                essential = sum(intersect(rows[:i]+rows[i+1:]) != intersect(rows)
                                for i in range(size))
                require(essential <= 2, "one-dimensional removal certificate")
                nsets += 1
        for order in permutations(family):
            current = (-10, 10)
            charges = 0
            for row in order:
                if current is None:
                    break
                if row is None or row[0] > current[0] or row[1] < current[1]:
                    charges += 1
                    current = cut(current, row)
            require(current == intersect(order) and charges <= len(order),
                    "endpoint tests including an empty line")
            norders += 1
    print("Signed witness: %d convolutions, %d initial integrals, %d exact density squares, "
          "%d slice charges, %d compensated interleavings"
          % (convolutions, initial, ns, n_slice, interleavings))
    print("Exact chords: %d subset checks and %d insertion orders" % (nsets, norders))


def check_exact_moment_adjustment():
    """Algebraic ingredients of the exact moment construction, with no claims about asymptotic n."""
    from collections import Counter
    import itertools
    choose, fac = math.comb, math.factorial

    def mul(a, b):
        p = [F(0)]*(len(a)+len(b)-1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                p[i+j] += x*y
        return p

    def hm(k, x):
        # H_k for a scalar or for coefficients of an affine polynomial.
        if k == 0:
            return [F(1)]
        a, b = [F(1)], list(x)
        for j in range(1, k):
            p = mul(b, x)
            for i, y in enumerate(a):
                p[i] -= j*y
            a, b = b, p
        return b

    def gm(k):
        return fac(k)//2**(k//2)//fac(k//2) if not k % 2 else 0

    nd = 0
    for s in range(1, 41):
        seq = [(-1)**(l-1)*choose(s, l) for l in range(1, s+1)]
        for k in range(s+1):
            right = 1 if not k else (0 if k < s else (-1)**(s-1)*fac(s))
            require(sum(v*l**k for l, v in enumerate(seq, 1)) == right,
                    "finite differences including first nonzero error")
            nd += 1

    # Angular conditional identity for mixed Hermite products with two coordinates.
    nh = 0
    for p, q in [(F(3, 5), F(4, 5)), (F(12, 13), F(-5, 13))]:
        for deg in range(2, 11, 2):
            for i, t in product(range(deg+1), (F(-4, 3), F(0), F(2, 7), F(3))):
                a = hm(i, (p*t, -q))
                b = hm(deg-i, (q*t, p))
                out = sum(c*gm(j) for j, c in enumerate(mul(a, b)))
                require(out == p**i*q**(deg-i)*hm(deg, (t,))[0],
                        "signed density response in a transverse slice")
                nh += 1

    # Taylor matching, omitting the common nonzero 2 phi(c)/p_c factor.
    # Invert the Vandermonde by independent Lagrange interpolation.
    nj = 0
    for s in range(2, 10):
        pol = []
        for l in range(1, s+1):
            v = [F(1)]
            for i in range(1, s+1):
                if i != l:
                    v = mul(v, (F(-i, l-i), F(1, l-i)))
            pol.append(v)
        for deg in range(2, 13, 2):
            diag = [(-1)**k * hm(deg+k-1, (F(13),))[0] * 7**k/fac(k)
                    for k in range(s)]
            target = [(-1)**k*choose(deg+k-1, k) for k in range(s)]
            coef = [sum(a*t/b for a, t, b in zip(v, target, diag)) for v in pol]
            for k in range(s):
                require(diag[k]*sum(c*i**k for i, c in enumerate(coef, 1)) == target[k],
                        "Taylor response for normalized monomial")
                nj += 1

    # Positive Schur pivots for covariance on the nonconstant even-total-degree
    # monomials of a uniform ball, including powers of squared radius.
    pivots = 0
    for n, m in [(2, 2), (2, 3), (2, 4), (3, 2), (4, 1)]:
        exps = [a for a in product(range(2*m+1), repeat=n)
                if 0 < sum(a) <= 2*m and sum(a) % 2 == 0]

        def moment(a):
            t = math.prod(gm(i) for i in a)
            return F(t, math.prod(n+2*k for k in range(1, sum(a)//2+1)))

        C = [[moment(tuple(x+y for x, y in zip(a, b)))-moment(a)*moment(b)
              for b in exps] for a in exps]
        for i in range(len(exps)):
            require(C[i][i] > 0, "radial and angular directions both needed")
            pivots += 1
            for j in range(i+1, len(exps)):
                f = C[j][i]/C[i][i]
                for k in range(i+1, len(exps)):
                    C[j][k] -= f*C[i][k]

    # Deterministic linearization for an arbitrary fractional prefix.
    # At a point a partly used cut can remove either zero or one.
    npre = 0
    for n in range(1, 8):
        for bits in product([0, 1], repeat=n):
            for t in range(2*n+1):
                q, odd = divmod(t, 2)
                partial = odd*bits[q] if q < n else 0
                lin = sum(bits[:q])+F(partial, 2)
                for used in range(partial+1):
                    union = int(any(bits[:q]) or used)
                    require(abs(union-lin) <= choose(sum(bits), 2)+partial,
                            "simultaneous prefix and pair correction")
                    npre += 1

    # Parity step of the fixed point argument for all boundary-compatible
    # labels of the order-three triangular lattice.
    sites = [(i, j) for i in range(4) for j in range(4-i)]
    simplexes = []
    for i in range(3):
        for j in range(3-i):
            simplexes.append(((i, j), (i+1, j), (i, j+1)))
            if i+j < 2:
                simplexes.append(((i+1, j), (i, j+1), (i+1, j+1)))
    choices = [[h for h, u in enumerate((3-i-j, i, j)) if u] for i, j in sites]
    nlab = 0
    for col in itertools.product(*choices):
        code = dict(zip(sites, col))
        count = Counter(len({code[a] for a in q}) for q in simplexes)
        require(count[3] % 2 == 1, "fully labeled simplex parity")
        nlab += 1
    print("Exact moments: %d differences, %d angular identities, %d Taylor coefficients, "
          "%d Schur pivots, %d prefix tests, %d boundary labelings"
          % (nd, nh, nj, pivots, npre, nlab))


def check_poly_layers():
    """Finite models for the independent maxima and radial interpolation."""
    def h(j, x):
        z, y = 1., x
        for k in range(j):
            z, y = y, x*y-(k+1)*z
        return z

    def tail(x):
        return math.erfc(x/math.sqrt(2)) if x >= 0 else 1.

    def den(x):
        return math.sqrt(2/math.pi)*math.exp(-x*x/2)

    def solve(mat, target):
        a = [list(row)+[x] for row, x in zip(mat, target)]
        n = len(a)
        for i in range(n):
            k = max(range(i, n), key=lambda j: abs(a[j][i]))
            a[i], a[k] = a[k], a[i]
            require(abs(a[i][i]) > 1.e-15, "pivot in the derivative system")
            a[i] = [v/a[i][i] for v in a[i]]
            for j in range(n):
                if j != i:
                    a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i])]
        val = [row[-1] for row in a]
        for r, t in zip(mat, target):
            close(dot(val, r), t, 5.e-8)
        return val

    rgen = random.Random(73145)
    nlin = 0
    # Directly evaluate every inequality for each small mark.
    for n in (2, 3, 6):
        for count in (1, 2, 7):
            for repeat in range(25):
                def vector():
                    return tuple(F(rgen.randrange(-8, 9), 5) for _ in range(n))
                Y, W, x = vector(), [vector() for _ in range(count)], vector()
                c, w, b = F(3, 2), F(4), F(15, 2)
                got = abs(dot(Y, x))+(b-1)*c*max(abs(dot(v, x)) for v in W)/w
                expanded = [dot([s*y+t*(b-1)*c*z/w for y, z in zip(Y, v)], x)
                            for v, s, t in product(W, (-1, 1), (-1, 1))]
                require(got == max(expanded), "expansion of mark")
                require((got <= b*c) == all(z <= b*c for z in expanded), "signs")
                nlin += len(expanded)

    nt = 0
    for w in (1., 2., 4., 7., 12., 18., 30.):
        count = math.ceil(1/tail(w))
        for k in range(49):
            y = k/4
            up = -math.expm1(count*math.log1p(-tail(w+y/w)))
            down = 0 if y >= w*w else math.exp(count*math.log1p(-tail(w-y/w)))
            require(up <= 2*math.exp(-y)*(1+1.e-10), "upper tail of maximum")
            require(down <= math.exp(-math.exp(y/2))*(1+1.e-10), "lower tail")
            nt += 2

    # A discrete three-valued perturbation of the maximum.
    # Differentiate the Gaussian tail response at each node. A bare binomial
    # choice fails the zeroth equation, whereas solving for the weights corrects it.
    nj = failures = 0
    for s, c in product(range(2, 6), (3.5, 5.5, 7.5)):
        H = 25.
        atoms = [(-.3, .2), (.1, .4), (.9, .4)]
        def response(l, k=0, z=0):
            value = 0
            for d, weight in atoms:
                y = c*(1+l*H*z-(l*H-1)*d/(80*s*H*c*c))
                value += weight*(tail(y) if not k else (-l*H*c)**k*den(y)*h(k-1,y))
            return value/tail(c)
        mat = [[response(l,k)/(1 if not k else (-H*c)**k*den(c)*h(k-1,c)/tail(c))
                for l in range(1,s+1)] for k in range(s)]
        wt = solve(mat, [1.]+[0.]*(s-1))
        bare = [(-1)**(l-1)*math.comb(s,l) for l in range(1,s+1)]
        failures += int(abs(dot(mat[0], bare)-1) > 1e-8)
        for t in (-.0001, .0001):
            close(dot(wt, [response(l,z=t/(s*H*c*c)) for l in range(1,s+1)]),
                  1., 1.e-7)
        nj += s
    require((nj, failures) == (42, 12), "perturbed equations and bare-weight failures")

    # Interpolation with linear thresholds at least a. Compare to the unexpanded response
    # on either side of the matching radius and test the inner-ball condition.
    nl = 0
    for a, s, v in product((6., 9., 14.), range(2, 6), (2, 4, 6)):
        b = [a*math.sqrt(l) for l in range(1, s+1)]
        require(min(b) >= a, "inner ball in additional slabs")
        mat = [[(-x)**k*den(x)*h(v+k-1,x)/(math.factorial(k)*tail(x)*a**(v+2*k))
                for x in b] for k in range(s)]
        target = [(-1)**k*math.comb(v+k-1,k)/a**(2*k) for k in range(s)]
        wt = solve(mat, target)
        for z in (-.0001/a**2, .0001/a**2):
            val = [den(x*(1+z))*h(v-1,x*(1+z))/(tail(x)*a**v) for x in b]
            close(dot(wt,val), (1+z)**(-v), 3.e-8)
        nl += s
    print("Facets: %d signed linear forms, %d maximum tails, "
          "%d perturbed equations, %d uncorrected failures, %d slab equations"
          % (nlin, nt, nj, failures, nl))


def check_design_pricing():
    """Exact support compression, and finite entropy and shell estimates for designs."""
    rnd = random.Random(553192)
    ncomp = nsteps = 0
    for n, extra in product((2, 3, 4, 5), range(1, 9)):
        D = 1+n*(n+1)//2
        pts = [tuple(F(rnd.randrange(-5, 6), 7) for _ in range(n)) for _ in range(D+extra)]
        if extra % 2 == 0:
            pts[0], pts[1] = pts[-1], tuple(-z for z in pts[-2])
        cols = [(F(1),)+tuple(x[i]*x[j] for i in range(n) for j in range(i,n))
                for x in pts]
        p = [F(rnd.randrange(1,30)) for _ in pts]
        p = [z/sum(p) for z in p]
        target = tuple(dot(row, p) for row in zip(*cols))
        while sum(z > 0 for z in p) > D:
            rows = {}
            for j, col in enumerate(cols):
                if p[j] <= 0:
                    continue
                x, y = col, tuple(F(k == j) for k in range(len(p)))
                for i, (u, v) in rows.items():
                    w = x[i]
                    x = tuple(a-w*b for a, b in zip(x,u))
                    y = tuple(a-w*b for a, b in zip(y,v))
                if not any(x):
                    require(not any(dot(row,y) for row in zip(*cols)), "dependence")
                    break
                i = next(j0 for j0, z in enumerate(x) if z)
                rows[i] = (tuple(z/x[i] for z in x), tuple(z/x[i] for z in y))
            else:
                raise AssertionError("missing dependence")
            step = min(z/w for z,w in zip(p,y) if w > 0)
            require(step > 0, "nontrivial step")
            q = [z-step*w for z,w in zip(p,y)]
            require(min(q) >= 0 and sum(z>0 for z in q) < sum(z>0 for z in p),
                    "compression decreases support")
            require(target == tuple(dot(row, q) for row in zip(*cols)), "full second moment")
            p = q
            nsteps += 1
        ncomp += 1

    nent = nshell = nprice = 0
    for n in (2, 3, 5, 10, 40):
        for rep in range(48):
            # Some spectra are close to scalar and some very anisotropic.
            spectrum = [math.exp((rep % 9)*rnd.uniform(-1., 1.)) for _ in range(n)]
            p = [v/sum(spectrum) for v in sorted(spectrum,reverse=True)]
            ent = -sum(math.log(v*n) for v in p)/n
            close(ent, math.log(sum(spectrum)/n)-sum(map(math.log,spectrum))/n)
            for k in range(1,n):
                require(sum(p[:k]) <= k/n+math.sqrt(max(0.,ent)/2)+2e-14,
                        "uniform-to-spectrum entropy")
                nent += 1
    for h in (30, 100, 200, 1000, 10000):
        radii = [F(1)+F(j-1,h) for j in range(12)]
        for j in range(11):
            for num in range(13):
                r = radii[j]+F(num,12*h)
                charge = radii[0]**2+sum(v**2-u**2 for u,v in zip(radii,radii[1:])
                                          if r >= u)
                require(r*r <= charge <= radii[0]**2+F(3,h)*sum(
                        r >= u for u in radii[:-1]), "radial threshold sum")
                nshell += 1
        for j in range(1,12):
            if radii[j] <= F(5,4):
                require(h*(1-1/radii[j]**2) >= j-1, "Mills exponent for paid radii")
                nprice += 1
    print("Designs: %d supports, %d exact reductions, %d spectral tests, "
          "%d layer checks, %d radial exponents" % (ncomp,nsteps,nent,nshell,nprice))


def check_free_sites():
    """Sample-first versus body-first laws and angular charges with free samples."""
    from itertools import product
    # A common core keeps every input nonempty. Finite, uniform base measure.
    grid = list(product(range(-2, 3), repeat=2))
    base = ((1,0),(1,1),(0,1),(1,-1))
    rows = list(product(base, repeat=2))
    shapes = [set(j for j,x in enumerate(grid) if all(abs(dot(x,z)) <= 2 for z in a))
              for a in rows]
    p = [F(sum(i in k for k in shapes),len(rows)) for i in range(len(grid))]
    expect = sum(p)/len(p)
    joint = cases = 0
    for width in (1,2,3):
        law1 = law2 = variation = wrong = F(0)
        for X in product(range(len(grid)),repeat=width):
            feasible = [i for i,k in enumerate(shapes) if all(x in k for x in X)]
            if not feasible:
                continue
            prob = F(len(feasible),len(shapes))
            event = math.prod(p[j] for j in X)
            product_sites = event/(expect*len(grid))**width
            # Conditioning a product of rows on accepting the list preserves independence.
            good = [z for z in base if all(abs(dot(z,grid[j])) <= 2 for j in X)]
            require(list(product(good,repeat=2)) == [rows[i] for i in feasible],
                    "posterior row support in sample-first experiment")
            for i in feasible:
                v = F(len(shapes[i]),len(grid))
                body_first = F(1,len(shapes)*len(shapes[i])**width)
                sample_first = product_sites/len(feasible)
                require(body_first/sample_first == (expect/v)**width*prob/event,
                        "retained array likelihood ratio")
                law1 += body_first
                law2 += sample_first
                variation += abs(body_first-sample_first)
                wrong += int(body_first != sample_first)
                joint += 1
            cases += 1
        require(law1 == 1 == law2 and 0 < variation < 2 and wrong > 0,
                "joint laws have distinct exact masses")

    # Cap losses and transverse interpolation. Keep the shell constants
    # at finite scales that represent both ends of the dimension argument.
    thresholds = prices = distant = 0
    for a in (80, 100, 300, 600):
        for d in (F(1,100000),F(1,200),F(3,a),F(10,a),F(19,a)):
            if d >= F(20,a):
                continue
            for j,h,z in product(range(1,20), (F(0),F(1,3),F(1)), range(1,6)):
                t = d*(1+F(j,20))
                if t >= F(20,a):
                    continue
                projection = a-d*(1+F(z,5))
                num = a+h*t-projection*(1-t*t/2)
                require(num >= 0 and num*num <= 50**2*t*t*(1-t*t/4),
                        "transverse threshold")
                thresholds += 1
        for j in range(20,80):
            z = F(j,a)
            require(F(a*a,2)*(4/(4-z*z)-1) >= j*j/F(8) >= 50,
                    "far two-tail bound")
            distant += 1

    rnd = random.Random(66173)
    for L in (8, 20, 50, 180):
        for _ in range(144):
            cost = 10.**rnd.uniform(-6, 6)
            nsc = rnd.randrange(2,L+1)
            h = [rnd.randrange(1,1000) for _ in range(nsc)]
            delta = [math.sqrt(cost/count) * rnd.random() for count in h]
            first = sum(a*b for a,b in zip(h,delta))
            second = sum(a*b*b for a,b in zip(h,delta))
            require(first**2 <= sum(h)*second*(1+1.e-12), "sum of departures")
            require(second <= L*cost*(1+1.e-12), "dyadic charge")
            # Compare both intersections in log coordinates, with log n = L.
            le = math.log(10)*rnd.uniform(-6,-.5)
            ll = math.log(L)
            first_cut = L + ll - 2*le
            cap = 3*L - 2*le - 16*ll
            floor = 2*L - 2*le - 7.5*ll
            for site_budget, query_budget in ((first_cut, cap), (floor, floor)):
                cross = 4*L - site_budget - 4*le - 15*ll
                close(cross - query_budget, 0.)
                close(2*le + 7.5*ll + (site_budget + query_budget)/2 - 2*L, 0.)
            if L >= 50:
                require(first_cut < floor < cap, "ordered sample regimes")
            prices += 1
    print("Free sites: %d lists, %d joint masses, %d pair exponents, "
          "%d transverse bounds, %d cost comparisons" %
          (cases, joint, distant, thresholds, prices))


def check_projected_normals():
    """Radial conditioning, ties, and adaptive prefix lengths."""
    import itertools
    def chi(d,r):
        return math.exp((1-d/2)*math.log(2)+(d-1)*math.log(r)-
                        r*r/2-math.lgamma(d/2))

    mixtures = slices = integrals = 0
    for d in (1,2,3,5,9,20,50,100):
        for shift,r in product((.1, .75, 2., 4.), (.6, 1.3, 3., 5.)):
            # Compare the radial density by integrating the angular exponential
            # versus a Poisson mixture of chi densities. Small systems only.
            if d == 1:
                fac = math.cosh(shift*r)
            elif d == 3:
                fac = math.sinh(shift*r)/(shift*r)
            else:
                den = num = 0.
                for i in range(1100):
                    z = (i+.5)*math.pi/1100
                    w = math.sin(z)**(d-2)
                    den += w
                    num += w*math.exp(r*shift*math.cos(z))
                fac = num/den
            left = chi(d,r)*math.exp(-shift**2/2)*fac
            x = shift**2/2
            right = math.exp(-x)*sum(x**j/math.factorial(j)*chi(d+2*j,r)
                                      for j in range(95))
            close(left/right, 1., 2.e-6)
            require(right <= math.e, "shifted radial density")
            mixtures += 1
        if d == 1:
            continue
        for r,t in product((.7,2.,3.,10.),(-.999,-.8,-.25,0.,.7,.975)):
            z,rp = r*t,r*(1-t*t)**.5
            lhs = math.exp(-z*z/2)/math.sqrt(2*math.pi)*r/rp*chi(d-1,rp)/chi(d,r)
            rhs = (math.gamma(d/2)/math.gamma((d-1)/2)/math.sqrt(math.pi) *
                   (1-t*t)**((d-3)/2)/r)
            close(lhs/rhs,1.,3.e-9)
            slices += 1
    for r in (.1,.75,1.,1.5,2.,4.,8.,12.,20.,40.,80.,150.):
        value = sum(math.exp(-(r*math.sin(math.pi*(i+.5)/10000))**2/4)
                    for i in range(10000))*math.pi*r/10000
        require(value < 2*math.sqrt(4*math.pi)+math.pi*r*math.exp(-r*r/16),
                "integrated projection charge")
        integrals += 1

    # Lines through vertices, with active inequalities that need not have
    # shortened the interval on insertion. All comparisons here are rational.
    rows = [(F(1),F(0)),(F(0),F(1)),(F(-1),F(0)),(F(0),F(-1)),
            (F(1,2),F(1,2))]
    total = lost = constants = 0
    for order in itertools.permutations(rows):
        for v in [(F(1),F(0)),(F(0),F(1)),(F(1),F(-1)),(F(3),F(1))]:
            x = (F(1),F(1))
            lo,hi = F(-10),F(10)
            known = []
            for y in order:
                a,h = dot(y,v),1-dot(y,x)
                left = lo if a >= 0 else max(lo,h/a)
                right = hi if a <= 0 else min(hi,h/a)
                require(left <= 0 <= right, "test vertex")
                if (lo,hi) != (left,right):
                    known.append(y)
                lo,hi = left,right
            require(0 in (lo,hi), "must touch test vertex")
            choices = [y for y in order if dot(y,x) == 1]
            winner = max(choices)
            require(winner == (1,0), "lexicographic normal")
            lost += int(winner not in known)
            constants += int(not dot(winner,v))
            total += 1
    require((total, lost, constants) == (480, 260, 120), "vertex tie coverage")

    print("Normals: %d radial mixtures, %d conditional slices, %d integrals, "
          "%d vertex ties, %d missed winners, %d constant winners"
          % (mixtures,slices,integrals,total,lost,constants))

    # Here l counts all reads before completion. The selector uses the
    # remaining squared norms. With l=3 the cap excludes three of 25 pairs.
    for l, pair_count, completion_count in ((4, 25, 96), (3, 22, 56)):
        eligible = [(s, t) for s, t in product(range(5), repeat=2) if s+t <= 2*l]
        require(len(eligible) == pair_count, "global prefix cap")
        arrays = completions = 0
        for data in product((1, 2), repeat=8):
            cols = (data[:4], data[4:])
            sizes = [0, 0]
            unmeasured = [norm2(c) for c in cols]
            for step in range(l):
                i = int(unmeasured[1] > unmeasured[0])
                unmeasured[i] -= cols[i][sizes[i]]**2
                sizes[i] += 1
                if sizes[i] > 2:
                    sizes[i] = 4
                    unmeasured[i] = 0
                    completions += 1
            w = sum(norm2(c[:s]) for c, s in zip(cols, sizes))
            cap = sum(2**(norm2(cols[0][:s])+norm2(cols[1][:t])) for s, t in eligible)
            require(tuple(sizes) in eligible and 2**w <= cap, "adaptive prefix envelope")
            arrays += 1
        require((arrays, completions) == (256, completion_count), "adaptive row completion")
        print("Adaptive prefixes: l=%d, cap=%d, %d arrays, %d/25 eligible pairs, "
              "%d row completions" % (l, 2*l, arrays, len(eligible), completions))


def check_chord_priors():
    """Exhaustive conditional pivot checks on finite interval product spaces."""
    from itertools import product, combinations_with_replacement
    # The output interval alone need not leave a product law. At 3/2 a
    # first failure identifies the short row and leaves a product cell.
    states = list(product((1, 2), repeat=2))
    output = [(i, j) for i, j in states if min(i, j) == 1]
    require(len(output) == 3 and (2, 2) not in output, "coarsened record")
    require(all(sum(r[t] == 2 for r in output) == 1 for t in (0, 1)),
            "both marginals give positive probability to 2")
    for failure in (0, 1, 2):
        cell = [(i, j) for i, j in states
                if (0 if i == 1 else 1 if j == 1 else 2) == failure]
        require(set(cell) == set(product({x for x, _ in cell}, {y for _, y in cell})),
                "product cell under the internal record")
    require((1-F(8,64))/32-F(1,1000) > F(1,50), "median success")
    require(1-1/math.e-1/100-1/8 > 1/50, "endpoint success")

    empty = None
    whole = (-10,10)
    intervals = [whole, empty]+[(a,b) for a in (-1,0,1) for b in (-1,0,1) if a <= b]

    def symbolic(ij, plus, t):
        if ij is None or ij == whole:
            return 0
        a,b = ij
        return -int(b<t or (b==t and plus))+int(a>t or (a==t and not plus))

    def balanced_pivot(prior):
        # Each row is uniform on a specified pair, allowing a deterministic row.
        ends = sorted(v for law in prior for t in law
                      if t is not None and t != whole for v in t)
        t = ends[len(ends)//2] if ends else 0
        below = sum(symbolic(j, False, t) for law in prior for j in law)
        above = sum(symbolic(j, True, t) for law in prior for j in law)
        require(above <= 0 <= below,"two median limits")
        theta = F(below,below-above) if below > above else F(0)
        require((1-theta)*below+theta*above == 0, "balanced median coin")
        return t, theta

    pairs = list(combinations_with_replacement(intervals,2))
    third = [(empty,whole), ((0,0),(0,0)), ((-1,0),(0,1)), ((-1,-1),(1,1))]
    laws = worlds = tight = forced = 0
    for first,second,last in product(pairs,pairs,third):
        prior = [first,second,last]
        t, _ = balanced_pivot(prior)
        laws += 1
        for rows in product(*prior):
            worlds += 1
            if empty in rows:
                failed = [x for x in rows if x is None or not x[0]<=t<=x[1]]
                require(empty in failed, "empty row encountered before all-pass")
                require(not any(all(x is not None and x[0]<=a<=x[1] for x in rows)
                                for a in range(-10,11)), "empty witness")
                continue
            lo,hi = max(a for a,b in rows),min(b for a,b in rows)
            failed = [(a,b) for a,b in rows if not a<=t<=b]
            d = max([a for a,b in failed]+[-10])
            e = min([b for a,b in failed]+[10])
            z = min(e,max(t,d))
            require((d<=e and all(a<=z<=b for a,b in rows)) == (lo<=hi),
                    "closest point decides feasibility")
            # For these integer data all symbolic tests agree with a true
            # test one quarter of a unit from the pivot.
            choices = []
            for a,b in rows:
                for plus in (False,True):
                    v = 4*t+(1 if plus else -1)
                    require(symbolic((a,b),plus,t) == int(4*a>v)-int(4*b<v),
                            "finite realizable pivot")
                choices.append([symbolic((a,b),False,t),symbolic((a,b),True,t)])
            for i,j in ((0,1),(0,2),(1,2)):
                if any(x*y<0 for x in choices[i] for y in choices[j]):
                    left = max(rows[i][0],rows[j][0])
                    right = min(rows[i][1],rows[j][1])
                    require(left>right or left==right==t,"opposite witnesses")
                    require((lo<=hi) == (lo<=t<=hi),"remaining singleton check")
                    forced += 1
                    tight += int(left==right)
    require((laws, worlds, forced, tight) == (5184, 41472, 39249, 20893),
            "pivot laws and opposite-pair certificates")
    print("Conditional lines: %d pivot laws, %d arrays, %d opposite-possible pairs, "
          "%d singleton intersections" % (laws, worlds, forced, tight))

    # At b=64 every singleton misses on exactly one side. Group the independent
    # coin outcomes by left count and sample the first two without replacement.
    rows = [(0, 0)] * 128
    t, theta = balanced_pivot([(row, row) for row in rows])
    require(t == 0 and theta == F(1, 2), "fair singleton pivot")
    require(all(symbolic(row, True, t) == -1 and symbolic(row, False, t) == 1
                for row in rows), "opposite singleton signs")
    n = len(rows)
    b = n*theta
    require(b == n*(1-theta) == 64, "high-count pivot threshold")
    balanced = opposite = F(0)
    for left in range(n+1):
        right = n-left
        prob = math.comb(n, left)*theta**left*(1-theta)**right
        pair_prob = F(2*left*right, n*(n-1))
        if all(b/2 <= count <= 2*b for count in (left, right)):
            balanced += prob
            require(pair_prob >= F(1, 32), "opposite sides at balanced counts")
        opposite += prob*pair_prob
    require(balanced >= 1-8/b and opposite == F(1, 2), "high-count pivot probabilities")
    print("High-count pivot: %d singletons, b=%s, opposite first two = %s" % (n, b, opposite))

    def endpoint_attempt(vals, stop, pivot):
        """Return the clipped endpoint, or None for a first-attempt restart."""
        cand = stop
        if pivot < stop:
            cand = next((x for x in vals if 4*x < 4*pivot+1), None)
            if cand is None:
                return None
        inspected = []
        for x in vals:
            if x < cand:
                inspected.append(x)
                if len(inspected) == 8:
                    return None
        return min([cand]+inspected)

    nlaw = equal_mass = finishes = retries = zeros = 0
    types = list(combinations_with_replacement((0,1,2,5,7),2))
    for laws1 in product(types,repeat=3):
        stop = 5
        mass = sorted(x for law in laws1 for x in law)
        # Each entry contributes mass 1/2. Search only if the strict mass exceeds one.
        pivot = mass[1] if mass[2] < stop else stop
        below = sum(x < stop for x in mass)
        require((pivot == stop) == (below <= 2), "cap at strict mass at most one")
        equal_mass += int(below == 2)
        require(sum(x<pivot for x in mass) <= 2, "strict mass at quantile")
        if pivot<stop:
            require(sum(x<=pivot for x in mass) >= 2,"weak mass at quantile")
        nlaw += 1
        hits = 0
        for vals in product(*laws1):
            got = endpoint_attempt(vals, stop, pivot)
            if got is None:
                require(pivot < stop and min(vals) > pivot, "missing quantile witness")
                retries += 1
                continue
            hits += 1
            require(got==min(stop,*vals), "posterior endpoint search")
            finishes += 1
            zeros += int(got==0)
        if pivot < stop:
            require(hits/8 >= 1-math.exp(-1), "quantile hit probability")
    require((nlaw, equal_mass, finishes, retries, zeros) == (3375, 486, 25128, 1872, 13176),
            "endpoint law and first-attempt counts")
    print("Endpoints: %d quantile laws (%d at mass one), %d first attempts, "
          "%d completions, %d retries, %d zero exits"
          % (nlaw, equal_mass, finishes+retries, finishes, retries, zeros))

    # Nine independent distances, with Pr(U_i=0)=1/10 and Pr(U_i=1)=9/10.
    stop, p = 1, F(1, 10)
    require(9*p < 1, "start at the public cap")
    restart = F(0)
    for vals in product((0, 1), repeat=9):
        failures = vals.count(0)
        got = endpoint_attempt(vals, stop, stop)
        if failures >= 8:
            require(got is None, "eight-failure restart")
            restart += p**failures*(1-p)**(9-failures)
        else:
            require(got == min(vals), "endpoint before the cutoff")
    require(restart == F(82, 10**9), "exact restart probability")
    print("Endpoint cutoff: R=%d, 9 distances, p=%s, eight-failure restart = %s/10^9"
          % (stop, p, restart*10**9))


if __name__ == "__main__":
    check_cap_hermite()
    check_frequency_and_depth()
    check_cap_transcripts()
    check_cap_volume()
    check_cap_stronger_oracles()
    check_exact_moment_adjustment()
    check_poly_layers()
    check_design_pricing()
    check_free_sites()
    check_projected_normals()
    check_chord_priors()
