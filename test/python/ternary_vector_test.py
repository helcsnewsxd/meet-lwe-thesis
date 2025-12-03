import pytest

import os
import sys
import numpy as np
from math import comb
from collections.abc import Iterable

path = os.path.join(os.path.dirname(__file__), "..", "..", "src", "python")
sys.path.append(path)
import ternary_vector as tv


# === Is Ternary Vector Tests ===
@pytest.mark.parametrize(
    "x, q",
    [
        (np.array([0, -1, 2], dtype=np.int8), 3),
        (np.array([1, 2, 0, 2, 1], dtype=np.int8), 3),
        (np.array([-1, 0, 1, 0, 30], dtype=np.int8), 31),
    ],
)
def test_is_ternary_vector_valid(x, q):
    assert tv.is_ternary(x, q) is np.True_


@pytest.mark.repeat(10)
def test_is_ternary_vector_valid_random():
    n = np.random.randint(1, 100)
    q = np.random.randint(2, 256)
    x = np.random.choice([q - 1, 0, 1], size=n).astype(np.int32)

    assert tv.is_ternary(x, q) is np.True_


@pytest.mark.parametrize(
    "x, q",
    [
        (np.array([0, 1, 3], dtype=np.int8), 3),
        (np.array([1, 2, 0, 4, 1], dtype=np.int8), 3),
        (np.array([30, 0, -2, 0, 30], dtype=np.int8), 31),
    ],
)
def test_is_ternary_vector_invalid(x, q):
    assert tv.is_ternary(x, q) is np.False_


@pytest.mark.repeat(10)
def test_is_ternary_vector_invalid_random():
    n = np.random.randint(1, 100)
    q = np.random.randint(2, 256)
    x = np.random.choice([q - 1, 0, 1], size=n).astype(np.int32)

    idx = np.random.randint(0, n)
    x[idx] = -q

    assert tv.is_ternary(x, q) is np.False_


# === Get Random Ternary Vector Tests ===
@pytest.mark.parametrize(
    "n, w, is_balanced",
    [
        (10, 4, False),
        (15, 7, True),
        (20, 10, False),
        (25, 13, True),
    ],
)
def test_get_random_ternary_vector(n, w, is_balanced):
    rng = np.random.default_rng()
    v = tv.get_random(n, w, rng, is_balanced)

    assert v.shape == (n,)
    assert np.count_nonzero(v) == w
    assert np.all(np.isin(v, [-1, 0, 1]))
    if is_balanced:
        assert np.sum(v == -1) == w // 2
        assert np.sum(v == 1) == (w + 1) // 2


@pytest.mark.repeat(10)
def test_get_random_ternary_vector_random():
    n = np.random.randint(1, 100)
    w = np.random.randint(1, n + 1)
    is_balanced = np.random.choice([True, False])

    rng = np.random.default_rng()
    v = tv.get_random(n, w, rng, is_balanced)

    assert v.shape == (n,)
    assert np.count_nonzero(v) == w
    assert np.all(np.isin(v, [-1, 0, 1]))
    if is_balanced:
        assert np.sum(v == -1) == w // 2
        assert np.sum(v == 1) == (w + 1) // 2


# === Get All Ternary Vectors Tests ===
@pytest.mark.parametrize(
    "n, w, is_balanced",
    [
        (5, 2, False),
        (6, 3, True),
        (7, 4, False),
        (8, 5, True),
    ],
)
def test_get_all_ternary_vectors(n, w, is_balanced):
    vectors = list(tv.get_all(n, w, is_balanced))

    if is_balanced:
        assert len(set(map(tuple, vectors))) == comb(n, w) * comb(w, w // 2)
    else:
        assert len(set(map(tuple, vectors))) == comb(n, w) * (2**w)

    for v in vectors:
        assert v.shape == (n,)
        assert np.count_nonzero(v) == w
        assert np.all(np.isin(v, [-1, 0, 1]))
        if is_balanced:
            assert np.sum(v == -1) == w // 2
            assert np.sum(v == 1) == (w + 1) // 2


@pytest.mark.repeat(10)
def test_get_all_ternary_vectors_random():
    n = np.random.randint(1, 10)
    w = np.random.randint(1, n + 1)
    is_balanced = np.random.choice([True, False])
    vectors = list(tv.get_all(n, w, is_balanced))

    if is_balanced:
        assert len(set(map(tuple, vectors))) == comb(n, w) * comb(w, w // 2)
    else:
        assert len(set(map(tuple, vectors))) == comb(n, w) * (2**w)

    for v in vectors:
        assert v.shape == (n,)
        assert np.count_nonzero(v) == w
        assert np.all(np.isin(v, [-1, 0, 1]))
        if is_balanced:
            assert np.sum(v == -1) == w // 2
            assert np.sum(v == 1) == (w + 1) // 2


@pytest.mark.parametrize(
    "d, n, w, is_balanced",
    [
        (5, 5, 2, False),
        (5, 6, 3, True),
        (5, 7, 4, False),
        (5, 8, 5, True),
    ],
)
def test_get_all_ternary_vectors_distributed(d, n, w, is_balanced):
    iterators = tv.get_all_distributed(d, n, w, is_balanced)

    assert len(iterators) == d

    if is_balanced:
        expected_total = comb(n, w) * comb(w, w // 2)
    else:
        expected_total = comb(n, w) * (2**w)
    expected_per_iterator = expected_total // d

    tv_set = set()
    for it in iterators:
        assert isinstance(it, Iterable)
        qnt = 0
        for v in it:
            qnt += 1
            tv_set.add(tuple(v))
            assert v.shape == (n,)
            assert np.count_nonzero(v) == w
            assert np.all(np.isin(v, [-1, 0, 1]))
            if is_balanced:
                assert np.sum(v == -1) == w // 2
                assert np.sum(v == 1) == (w + 1) // 2
        assert qnt == expected_per_iterator or qnt == expected_per_iterator + 1
    assert len(tv_set) == expected_total


@pytest.mark.repeat(10)
def test_get_all_ternary_vectors_distributed_random():
    d = np.random.randint(2, 16)
    n = np.random.randint(1, 10)
    w = np.random.randint(1, n + 1)
    is_balanced = np.random.choice([True, False])
    iterators = tv.get_all_distributed(d, n, w, is_balanced)

    assert len(iterators) == d

    if is_balanced:
        expected_total = comb(n, w) * comb(w, w // 2)
    else:
        expected_total = comb(n, w) * (2**w)
    expected_per_iterator = expected_total // d

    tv_set = set()
    for it in iterators:
        assert isinstance(it, Iterable)
        qnt = 0
        for v in it:
            qnt += 1
            tv_set.add(tuple(v))
            assert v.shape == (n,)
            assert np.count_nonzero(v) == w
            assert np.all(np.isin(v, [-1, 0, 1]))
            if is_balanced:
                assert np.sum(v == -1) == w // 2
                assert np.sum(v == 1) == (w + 1) // 2
        assert qnt == expected_per_iterator or qnt == expected_per_iterator + 1
    assert len(tv_set) == expected_total
