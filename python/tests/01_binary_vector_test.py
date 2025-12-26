import pytest

import math
import numpy as np
from typing import Tuple

from lwe import binomial
from lwe import binary_vector as bv


# === Compress Binary Tests ===
def check_compress(v, rep):
    assert isinstance(rep, int)
    if isinstance(v, np.ndarray):
        for i in range(v.shape[0]):
            if v[i]:
                assert rep & (1 << i)
            else:
                assert not (rep & (1 << i))
        assert rep >> v.shape[0] == 0
    else:
        for i in range(len(v)):
            if v[i]:
                assert rep & (1 << i)
            else:
                assert not (rep & (1 << i))
        assert rep >> len(v) == 0


@pytest.mark.parametrize(
    "v",
    [
        np.array([0, 1, 0, 1], dtype=np.bool_),
        np.array([0, 0, 0, 0], dtype=np.bool_),
        np.array([1, 1, 1, 1], dtype=np.bool_),
        np.array([0, 1, 0, 1, 1, 0], dtype=np.bool_),
    ],
)
@pytest.mark.dependency(name="binary_compress")
def test_compress(v):
    rep = bv.compress(v)
    check_compress(v, rep)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="binary_compress_RND", depends=["binary_compress"])
def test_compress_random():
    n = np.random.randint(1, 100)
    v = np.random.choice([0, 1], size=n).astype(np.bool_)

    rep = bv.compress(v)

    check_compress(v, rep)


@pytest.mark.parametrize(
    "v",
    [(0, 1, 0, 1), (1, 0, 0, 0), (1, 1, 1, 1), (0, 1, 0, 1, 1, 0)],
)
@pytest.mark.dependency(name="binary_compress_v2")
def test_compress_v2(v):
    rep = bv.compress_v2(v)
    check_compress(v, rep)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="binary_compress_v2_RND", depends=["binary_compress_v2"])
def test_compress_v2_random():
    n = np.random.randint(1, 100)
    v = tuple(bool(x) for x in np.random.choice([0, 1], size=n))

    rep = bv.compress_v2(v)  # type: ignore

    check_compress(v, rep)


# === CTZ Tests ===
def check_ctz(b, c):
    assert b == 0 or (b & ((1 << c) - 1)) == 0
    assert b == 0 or (b & (1 << c)) != 0


@pytest.mark.parametrize(
    "b", [0b0000, 0b0001, 0b0010, 0b0100, 0b1000, 0b0110, 0b10100, 0b100000]
)
@pytest.mark.dependency(name="ctz")
def test_ctz(b):
    c = bv.ctz(b)
    check_ctz(b, c)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="ctz_RND", depends=["ctz"])
def test_ctz_random():
    b = np.random.randint(0, 1 << 20)
    c = bv.ctz(b)
    check_ctz(b, c)


# === Next Weighted Tests ===
def check_next_weighted(b, nb):
    assert nb.bit_count() == b.bit_count()
    assert nb > b

    b += 1
    while b.bit_count() != nb.bit_count():
        b += 1
    assert b == nb


@pytest.mark.parametrize("b", [0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100, 0b1110])
@pytest.mark.dependency(
    name="binary_next_weighted", depends=["ctz", "Binomial_RND"], scope="session"
)
def test_next_weighted(b):
    nb = bv.next_weighted(b)
    check_next_weighted(b, nb)


@pytest.mark.repeat(100)
@pytest.mark.dependency(
    name="binary_next_weighted_RND", depends=["binary_next_weighted"]
)
def test_next_weighted_random():
    b = np.random.randint(1, 1 << 12)
    nb = bv.next_weighted(b)
    check_next_weighted(b, nb)


# === Get Weighted Ith Tests ===
def check_get_weighted_ith(i, n, w, b):
    assert b.bit_count() == w
    assert b < (1 << n)
    for nb in range(1 << n):
        if nb.bit_count() == w:
            if i == 0:
                assert nb == b
                return
            else:
                assert nb != b
                i -= 1


@pytest.mark.parametrize(
    "i,n,w", [(0, 4, 2), (1, 4, 2), (2, 4, 2), (3, 4, 2), (0, 5, 3), (5, 5, 3)]
)
@pytest.mark.dependency(name="binary_get_weighted_ith")
def test_get_weighted_ith(i, n, w):
    binomial.precompute(n)
    b = bv.get_weighted_ith(i, n, w)
    check_get_weighted_ith(i, n, w, b)


@pytest.mark.repeat(100)
@pytest.mark.dependency(
    name="binary_get_weighted_ith_RND", depends=["binary_get_weighted_ith"]
)
def test_get_weighted_ith_random():
    n = np.random.randint(1, 20)
    w = np.random.randint(0, n + 1)
    i = np.random.randint(0, math.comb(n, w))

    binomial.precompute(n)
    b = bv.get_weighted_ith(i, n, w)
    check_get_weighted_ith(i, n, w, b)
