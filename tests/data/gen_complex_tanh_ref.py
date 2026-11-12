"""Generate tests/data/complex_tanh_ref.txt: correctly rounded complex64 tanh
and tan references (mpmath at 200 bits, each component rounded to float32),
for tests/test_complex_tan.py.  mpmath is not a test dependency, so the
tables are committed; rerun this script (with mpmath installed) to
regenerate them:

    python tests/data/gen_complex_tanh_ref.py > tests/data/complex_tanh_ref.txt
    python tests/data/gen_complex_tanh_ref.py band \
        > tests/data/complex_tanh_ref_band.txt
    python tests/data/gen_complex_tanh_ref.py pi2 \
        > tests/data/complex_tanh_ref_pi2.txt
    python tests/data/gen_complex_tanh_ref.py small \
        > tests/data/complex_tanh_ref_small.txt

The default table is a coarse product grid.  `band` holds |a| in [0.125, 3)
(the expm1 arguments 2a there are where an exp(x)-1 expm1 is 3-4 ULP),
the points next to |a| = 0.125, and the review's worst points.  `pi2` holds
b next to k*pi/2 for k up to 2.9e7 with small |a|: tanh's real part there is
sinh 2a / (4 cos^2 b + ...), which doubles the relative error of cos b.
`small` holds small |a| (< 0.4) at every scale of b, near k*pi/2 or not:
there 4 cos^2 b dominates the denominator, so the error of cos b reaches
the result doubled wherever b is (the second review's worst points with
the GPU's own cos / sin, and random ones).
(tan rows are the same z; the role of a and b is swapped for tan.)

Columns: re im tanh.re tanh.im tan.re tan.im, each as float.hex of a float32.
"""
import itertools

import mpmath as mp
import numpy as np

mp.mp.prec = 200

A = [0.0, 1e-30, 1e-6, 0.03, 0.5, 1.0, 2.0, 3.0, 5.0, 8.6, 9.1, 12.0, 20.0,
     44.0, 44.4, 45.0, 88.8, 100.0, 1000.0, 1e10]
B = [1e-30, 1e-6, 0.3, 1.0, float(np.float32(np.pi / 2)), 2.0,
     float(np.float32(np.pi)), float(np.float32(3 * np.pi / 2)), 10.0, 100.0,
     1e4]


def f32(x):
    return float(np.float32(float(x)))


def grid():
    for a, b in itertools.product(A, B):
        for sa, sb in itertools.product((1, -1), (1, -1)):
            yield f32(sa * a), f32(sb * b)


# The first review's worst points on the exp(x)-1 expm1 (7 ULP there).
REVIEW = [(0.12500004, 4.712389), (-0.12500004, 4.712389),
          (-46.44873, -0.15423168), (33.036663, 0.2190022),
          (-10.965299, 0.17773403), (4.4387584, -13.194187),
          (-4.05763, -12.657681), (5.2152934, 12.317241),
          (11.123039, -3.5154116), (26.409971, -6.320677)]


def band():
    rng = np.random.default_rng(20261112)
    for re, im in REVIEW:
        yield f32(re), f32(im)
        yield f32(im), f32(re)  # the tan role
    c = np.float32(0.125)
    for k in range(-6, 7):
        a = c
        for _ in range(abs(k)):
            a = np.nextafter(a, np.float32(9 if k > 0 else 0))
        for b in (4.712389, 1.0, 0.3, 12.5):
            yield f32(a), f32(b)
            yield f32(b), f32(-a)
    for _ in range(300):
        a = np.exp(rng.uniform(np.log(0.125), np.log(3.0)))
        b = rng.uniform(0.0, 40.0)
        sa, sb = rng.choice((1, -1), 2)
        yield f32(sa * a), f32(sb * b)
        yield f32(sb * b), f32(sa * a)


def pi2():
    for k in (3, 63, 575, 4097, 65537, 1 << 20, 29128371):
        c = np.float32(k * np.pi / 2)
        bs = [c]
        for d in (1, 2):
            bs.append(np.float32(c + d * np.spacing(c)))
            bs.append(np.float32(c - d * np.spacing(c)))
        for b, a in itertools.product(bs, (1e-37, 1e-3, 0.5)):
            yield f32(a), f32(b)
            yield f32(b), f32(-a)
    yield f32(1e-37), f32(903.2078)
    yield f32(0.001), f32(4.575665e7)


# The second review's worst points with the GPU's cos / sin (5-7 ULP, CPU
# 0-3), 12 per component, plus the first review's tanh(0.01648052-60.709187j)
# (5 ULP from a correctly ROUNDED cos: the reason sin / cos carry low parts).
REVIEW2 = [
    (-6.9372576e+30, 1.5811137e-28),
    (-7.358262e+24, -1.7841921e-31),
    (-6.80869e+21, 6.012605e-28),
    (-2.707065e+21, -5.7637424e-22),
    (-4.5662943e+15, -8.071749e-21),
    (-4.0658984e+15, 6.6985986e-11),
    (-2.9308778e+10, -3.6629787e-21),
    (-9.832136e+09, -1.6480609e-08),
    (-7.295418e+07, 1.3920181e-37),
    (-48.830276, 0.0039025412),
    (-26.834332, 0.00404706),
    (-11.419844, 0.0052218945),
    (-0.0005121554, -1.9540018e+16),
    (-1e-04, 2.6577362e+08),
    (-1.3747764e-06, -8.71571e+34),
    (-1.2219602e-06, -192.42067),
    (-4.0498827e-10, -5.9247353e+22),
    (-8.824474e-15, -29705.129),
    (-1.798756e-18, -5.0768605e+33),
    (-1.4643677e-23, 3.7714574e+35),
    (-3.391435e-27, 2.0845784e+08),
    (-5.271613e-29, 9.54378e+12),
    (-3e-30, -3441.6145),
    (9.862779e-36, 4.5315535e+06),
    (4.668249e-32, -8.8443444e+33),
    (3.4719026e-22, -4.2186898e+21),
    (6.82539e-07, 8.759157e+28),
    (0.0015339182, -8.645535),
    (0.0018519458, 0.057764813),
    (0.0109139215, -107.56815),
    (0.044339266, 0.030376926),
    (1.4706693, -54.969772),
    (2.5, -6.4029012e+07),
    (2.5, 15619.994),
    (7.035477, -10.665303),
    (10.706255, -8.377415),
    (42.633587, -0.02400897),
    (1128.6028, -2.2735197e-32),
    (2844.8425, 1.4013968e-14),
    (7.3883955e+06, 2.0057768e-15),
    (1.48733e+08, -9.1175656e-26),
    (5.308322e+17, -8.3858606e-05),
    (1.2874762e+23, 3.132511e-10),
    (3.5416294e+25, -4.833842e-16),
    (8.918342e+30, 1.0171537e-20),
    (6.388734e+32, -4.6782127e-34),
    (1.8144072e+38, 8.775103e-06),
    (0.01648052, -60.709187),
    (-2.4290354, 0.30508435),
]


def small():
    rng = np.random.default_rng(20261113)
    for re, im in REVIEW2:
        yield f32(re), f32(im)
    for k in range(300):
        a = np.exp(rng.uniform(np.log(1e-6), np.log(0.4)))
        if k % 2:
            b = rng.uniform(0.0, 100.0)
        else:
            b = np.exp(rng.uniform(np.log(100.0), np.log(1e30)))
        sa, sb = rng.choice((1, -1), 2)
        yield f32(sa * a), f32(sb * b)
        yield f32(sb * b), f32(sa * a)


def main(which="grid"):
    print("# re im tanh.re tanh.im tan.re tan.im  (float32 values, float.hex)")
    for re, im in {"grid": grid, "band": band, "pi2": pi2,
                      "small": small}[which]():
        z = mp.mpc(re, im)
        t = mp.tanh(z)
        u = mp.tan(z)
        row = [re, im, f32(t.real), f32(t.imag), f32(u.real), f32(u.imag)]
        print(" ".join(float(v).hex() for v in row))


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
