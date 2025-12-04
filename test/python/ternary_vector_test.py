import pytest

import os
import sys
import numpy as np
from math import comb
from collections.abc import Iterable

path = os.path.join(os.path.dirname(__file__), "..", "..", "src", "python")
sys.path.append(path)
import ternary_vector as tv  # noqa: E402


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


@pytest.mark.repeat(100)
def test_is_ternary_vector_valid_random():
    n = np.random.randint(1, 100)
    q = np.random.randint(2, 256)
    x = np.random.choice([q - 1, 0, 1], size=n).astype(np.int32)

    assert tv.is_ternary(x, np.int32(q)) is np.True_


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


@pytest.mark.repeat(100)
def test_is_ternary_vector_invalid_random():
    n = np.random.randint(1, 100)
    q = np.random.randint(2, 256)
    x = np.random.choice([q - 1, 0, 1], size=n).astype(np.int32)

    idx = np.random.randint(0, n)
    x[idx] = -q

    assert tv.is_ternary(x, np.int32(q)) is np.False_


# === Compression and Decompression Tests ===
@pytest.mark.parametrize(
    "x",
    [
        (np.array([0, -1, 1, 0, -1], dtype=np.int8)),
        (np.array([-1, -1, -1, -1, -1], dtype=np.int8)),
        (np.array([1, 1, 1, 1, 1], dtype=np.int8)),
        (np.array([0, 0, 0, 0, 0], dtype=np.int8)),
    ],
)
def test_compress(x):
    rep = tv.compress(x)

    assert isinstance(rep, tuple)
    assert len(rep) == 2
    for pos in rep:
        assert isinstance(pos, int)
        assert pos >= 0
        assert pos >> x.shape[0] == 0
    for i in range(x.shape[0]):
        if x[i] == -1:
            assert rep[0] & (1 << i)
            assert not (rep[1] & (1 << i))
        elif x[i] == 1:
            assert rep[1] & (1 << i)
            assert not (rep[0] & (1 << i))
        else:
            assert not (rep[0] & (1 << i))
            assert not (rep[1] & (1 << i))


@pytest.mark.repeat(100)
def test_compress_random():
    n = np.random.randint(1, 100)
    x = np.random.choice([-1, 0, 1], size=n).astype(np.int8)

    rep = tv.compress(x)

    assert isinstance(rep, tuple)
    assert len(rep) == 2
    for pos in rep:
        assert isinstance(pos, int)
        assert pos >= 0
        assert pos >> x.shape[0] == 0
    for i in range(x.shape[0]):
        if x[i] == -1:
            assert rep[0] & (1 << i)
            assert not (rep[1] & (1 << i))
        elif x[i] == 1:
            assert rep[1] & (1 << i)
            assert not (rep[0] & (1 << i))
        else:
            assert not (rep[0] & (1 << i))
            assert not (rep[1] & (1 << i))


@pytest.mark.parametrize(
    "rep, n",
    [
        ([0b10101, 0b01010], 5),
        ([0b11100, 0b00011], 5),
        ([0b00000, 0b00000], 5),
        ([0b11111, 0b11111], 5),
    ],
)
def test_decompress(rep, n):
    v = tv.decompress(rep, n)

    assert v.shape == (n,)
    for i in range(n):
        if rep[0] & (1 << i):
            assert v[i] == -1
        elif rep[1] & (1 << i):
            assert v[i] == 1
        else:
            assert v[i] == 0


@pytest.mark.repeat(100)
def test_decompress_random():
    n = np.random.randint(1, 60)
    rep_neg = np.random.randint(0, 1 << n)
    rep_pos = np.random.randint(0, 1 << n) & ~rep_neg
    rep = (rep_neg, rep_pos)

    v = tv.decompress(rep, n)

    assert v.shape == (n,)
    for i in range(n):
        if rep[0] & (1 << i):
            assert v[i] == -1
        elif rep[1] & (1 << i):
            assert v[i] == 1
        else:
            assert v[i] == 0


@pytest.mark.repeat(100)
def test_compress_decompress_inverse():
    n = np.random.randint(1, 500)
    v = np.random.choice([-1, 0, 1], size=n).astype(np.int8)

    assert np.array_equal(tv.decompress(tv.compress(v), n), v)


# === Combination Tests ===
def check_combination(p, v, is_balanced):
    n = v.shape[0]
    w = np.count_nonzero(v)
    fst, _ = v[p[: n // 2]], v[p[n // 2 :]]

    condition = np.count_nonzero(fst) == w // 2
    if is_balanced:
        condition = condition and np.sum(fst == -1) == (w // 2) // 2

    return condition


@pytest.mark.parametrize(
    "v, is_balanced",
    [
        (np.array([1, -1, 0, 0], dtype=np.int8), False),
        (np.array([1, -1, 0, 1, -1, 0], dtype=np.int8), True),
        (np.array([1, 1, -1, 0, 0, 0], dtype=np.int8), False),
        (np.array([0, 0, 1, -1, 1, -1, 0, 0], dtype=np.int8), True),
    ],
)
def test_get_good_combinations(v, is_balanced):
    n = v.shape[0]
    w = np.count_nonzero(v)
    iter = tv.get_good_combinations(v, is_balanced)

    assert isinstance(iter, Iterable)
    combinations = set()
    for p in iter:
        combinations.add(tuple(p))
        assert p.shape == (n,)
        assert p.dtype == np.intp
        assert check_combination(p, v, is_balanced)

    expected_qnt = (
        comb(w // 2, (w // 2) // 2)
        * comb((w + 1) // 2, (w // 2 + 1) // 2)
        * comb(n - w, n // 2 - w // 2)
        if is_balanced
        else comb(w, w // 2) * comb(n - w, n // 2 - w // 2)
    )
    assert len(combinations) == expected_qnt


@pytest.mark.repeat(100)
def test_get_good_combinations_random():
    n = np.random.randint(2, 8)
    w = np.random.randint(2, n + 1)
    is_balanced = np.random.choice([True, False])
    v = tv.get_random(n, w, np.random.default_rng(), is_balanced)

    iter = tv.get_good_combinations(v, is_balanced)

    assert isinstance(iter, Iterable)
    combinations = set()
    for p in iter:
        combinations.add(tuple(p))
        assert p.shape == (n,)
        assert p.dtype == np.intp
        assert check_combination(p, v, is_balanced)

    expected_qnt = (
        comb(w // 2, (w // 2) // 2)
        * comb((w + 1) // 2, (w // 2 + 1) // 2)
        * comb(n - w, n // 2 - w // 2)
        if is_balanced
        else comb(w, w // 2) * comb(n - w, n // 2 - w // 2)
    )
    assert len(combinations) == expected_qnt


@pytest.mark.parametrize(
    "v, is_balanced",
    [
        (np.array([1, -1, 0, 0], dtype=np.int8), False),
        (np.array([1, -1, 0, 1, -1, 0], dtype=np.int8), True),
        (np.array([1, 1, -1, 0, 0, 0], dtype=np.int8), False),
        (np.array([0, 0, 1, -1, 1, -1, 0, 0], dtype=np.int8), True),
    ],
)
def test_get_bad_combinations(v, is_balanced):
    n = v.shape[0]
    w = np.count_nonzero(v)
    iter = tv.get_bad_combinations(v, is_balanced)

    assert isinstance(iter, Iterable)
    combinations = set()
    for p in iter:
        combinations.add(tuple(p))
        assert p.shape == (n,)
        assert p.dtype == np.intp
        assert (sorted(p) == np.arange(n)).all()
        assert not check_combination(p, v, is_balanced)

    expected_qnt = comb(n, n // 2) - (
        comb(w // 2, (w // 2) // 2)
        * comb((w + 1) // 2, (w // 2 + 1) // 2)
        * comb(n - w, n // 2 - w // 2)
        if is_balanced
        else comb(w, w // 2) * comb(n - w, n // 2 - w // 2)
    )
    assert len(combinations) == expected_qnt


@pytest.mark.repeat(100)
def test_get_bad_combinations_random():
    n = np.random.randint(2, 8)
    w = np.random.randint(2, n + 1)
    is_balanced = np.random.choice([True, False])
    v = tv.get_random(n, w, np.random.default_rng(), is_balanced)

    iter = tv.get_bad_combinations(v, is_balanced)

    assert isinstance(iter, Iterable)
    combinations = set()
    for p in iter:
        combinations.add(tuple(p))
        assert p.shape == (n,)
        assert p.dtype == np.intp
        assert np.all(sorted(p) == np.arange(n))
        assert not check_combination(p, v, is_balanced)

    expected_qnt = comb(n, n // 2) - (
        comb(w // 2, (w // 2) // 2)
        * comb((w + 1) // 2, (w // 2 + 1) // 2)
        * comb(n - w, n // 2 - w // 2)
        if is_balanced
        else comb(w, w // 2) * comb(n - w, n // 2 - w // 2)
    )
    assert len(combinations) == expected_qnt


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


@pytest.mark.repeat(100)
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


@pytest.mark.repeat(100)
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


@pytest.mark.repeat(100)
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
