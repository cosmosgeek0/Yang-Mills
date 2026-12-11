#!/usr/bin/env python3
"""Reproducible SU(2) six-staple and Poisson-truncation checks.
Dependencies: Python 3, scipy. No external services or project files needed.
The finite-beta outputs test exact special-function identities, not the continuum gap.
"""
from math import atan2, cos, sin, sqrt, log, exp, isclose
from scipy.special import ive
from scipy.stats import poisson


def bessel_ratio(n, t):
    return float(ive(n, t) / ive(1, t))


def logZ(t):
    return log(2.0) + t + log(float(ive(1, t))) - log(t)


def row(beta):
    theta = 1.0 / sqrt(beta)
    r = sqrt(26.0 + 10.0*cos(theta))
    phi = atan2(5.0*sin(theta), 1.0 + 5.0*cos(theta))
    s = 0.5*sqrt(74.0 + 70.0*cos(theta))
    t = beta*r
    m = bessel_ratio(2, t)
    mp = 1.0 - m*m - 3.0*m/t
    defect = beta*(6.0-r)
    affinity = exp(logZ(beta*s) - 0.5*(logZ(6.0*beta)+logZ(t)))
    mean_diff = beta*(bessel_ratio(2, 6.0*beta)-m*(1.0+5.0*cos(theta))/r)
    variance = beta*beta*((1.0-cos(phi))**2*mp+sin(phi)**2*m/t)
    return defect, affinity, mean_diff, variance


def verify():
    limit = (5.0/12.0, exp(-25.0/48.0), 25.0/72.0, 25.0/216.0)
    print('beta       beta*defect       affinity        mean difference     centered variance')
    for beta in (10.0, 100.0, 1000.0, 10000.0):
        x = row(beta)
        print(f'{beta:7.0f}   {x[0]:.10f}     {x[1]:.10f}     {x[2]:.10f}         {x[3]:.10f}')
    print('limits   ', ' '.join(f'{x:.10f}' for x in limit))
    assert max(abs(x-y) for x,y in zip(row(10000.0),limit)) < 1.5e-4

    # For the 1D sign representation of Z/2, A(1)=1, A(-1)=-1.
    # B=(1+A)/2 is the indicator of the identity. Every truncated
    # coefficient in the character expansion is manifestly nonnegative.
    beta, K = 3.0, 20
    from math import factorial
    w_plus = exp(-2*beta)*sum((2*beta)**j/factorial(j) for j in range(K+1))
    w_minus = exp(-2*beta)
    a_trivial = (w_plus+w_minus)/2
    a_sign = (w_plus-w_minus)/2
    assert a_trivial >= a_sign >= 0
    tail = poisson.sf(K, 2*beta)
    assert isclose(1-w_plus,tail,abs_tol=1e-14)
    # Contrast erroneous historical prefactor, which fails the ratio identity.
    bad_prefactor_w_plus = exp(-beta)*sum((2*beta)**j/factorial(j) for j in range(K+1))
    assert abs((1-bad_prefactor_w_plus)-tail) > 0.1
    print('Poisson/character and prefactor correction: PASS')
    print('SU(2) asymptotic comparisons: PASS (numerical, not formal verification)')

if __name__ == '__main__':
    verify()
