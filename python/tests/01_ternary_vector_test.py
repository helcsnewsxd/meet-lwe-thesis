import pytest

import numpy as np
from math import comb
from collections.abc import Iterable

from lwe import binomial
from lwe import ternary_vector as tv


# === Is Ternary Vector Tests ===
@pytest.mark.parametrize(
    "x, q",
    [
        (np.array([0, -1, 2], dtype=np.int8), 3),
        (np.array([1, 2, 0, 2, 1], dtype=np.int8), 3),
        (np.array([-1, 0, 1, 0, 30], dtype=np.int8), 31),
    ],
)
@pytest.mark.dependency(name="is_ternary_valid")
def test_is_ternary_vector_valid(x, q):
    assert tv.is_ternary(x, q) is np.True_


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="is_ternary_valid_RND", depends=["is_ternary_valid"])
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
@pytest.mark.dependency(name="is_ternary_invalid")
def test_is_ternary_vector_invalid(x, q):
    assert tv.is_ternary(x, q) is np.False_


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="is_ternary_invalid_RND", depends=["is_ternary_invalid"])
def test_is_ternary_vector_invalid_random():
    n = np.random.randint(1, 100)
    q = np.random.randint(2, 256)
    x = np.random.choice([q - 1, 0, 1], size=n).astype(np.int32)

    idx = np.random.randint(0, n)
    x[idx] = -q

    assert tv.is_ternary(x, np.int32(q)) is np.False_


# === Compression and Decompression Tests ===
def check_compress(x, rep):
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
    "x",
    [
        (np.array([0, -1, 1, 0, -1], dtype=np.int8)),
        (np.array([-1, -1, -1, -1, -1], dtype=np.int8)),
        (np.array([1, 1, 1, 1, 1], dtype=np.int8)),
        (np.array([0, 0, 0, 0, 0], dtype=np.int8)),
    ],
)
@pytest.mark.dependency(name="ternary_compress")
def test_compress(x):
    rep = tv.compress(x)
    check_compress(x, rep)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="ternary_compress_RND", depends=["ternary_compress"])
def test_compress_random():
    n = np.random.randint(1, 100)
    x = np.random.choice([-1, 0, 1], size=n).astype(np.int8)

    rep = tv.compress(x)
    check_compress(x, rep)


def check_decompress(rep, n, v):
    assert v.shape == (n,)
    for i in range(n):
        if rep[0] & (1 << i):
            assert v[i] == -1
        elif rep[1] & (1 << i):
            assert v[i] == 1
        else:
            assert v[i] == 0


@pytest.mark.parametrize(
    "rep, n",
    [
        ([0b10101, 0b01010], 5),
        ([0b11100, 0b00011], 5),
        ([0b00000, 0b00000], 5),
        ([0b11111, 0b11111], 5),
    ],
)
@pytest.mark.dependency(name="ternary_decompress")
def test_decompress(rep, n):
    v = tv.decompress(rep, n)
    check_decompress(rep, n, v)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="ternary_decompress_RND", depends=["ternary_decompress"])
def test_decompress_random():
    n = np.random.randint(1, 60)
    rep_neg = np.random.randint(0, 1 << n, dtype=np.int64)
    rep_pos = np.random.randint(0, 1 << n, dtype=np.int64) & ~rep_neg
    rep = (rep_neg, rep_pos)

    v = tv.decompress(rep, n)
    check_decompress(rep, n, v)


@pytest.mark.repeat(100)
@pytest.mark.dependency(
    name="ternary_compress_decompress",
    depends=["ternary_compress_RND", "ternary_decompress_RND"],
)
def test_compress_decompress_inverse():
    n = np.random.randint(1, 500)
    v = np.random.choice([-1, 0, 1], size=n).astype(np.int8)

    assert np.array_equal(tv.decompress(tv.compress(v), n), v)


def check_decompress_v2(rep, n, v):
    assert v.shape == (n,)
    qnt = 0
    for i in range(n):
        if rep[0] & (1 << i):
            assert v[i] == -1
        elif rep[1] & (1 << qnt):
            assert v[i] == 1
            qnt += 1
        else:
            assert v[i] == 0
            qnt += 1


@pytest.mark.parametrize(
    "rep, n",
    [
        ([0b10101, 0b11], 5),
        ([0b11100, 0b11], 5),
        ([0b00000, 0b10100], 5),
        ([0b11111, 0b0], 5),
    ],
)
@pytest.mark.dependency(name="ternary_decompress2")
def test_decompress_v2(rep, n):
    v = tv.decompress_v2(rep, n)
    check_decompress_v2(rep, n, v)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="ternary_decompress2_RND", depends=["ternary_decompress2"])
def test_decompress_v2_random():
    n = np.random.randint(1, 20)
    rep_neg = np.random.randint(0, 1 << n)
    rep_pos = np.random.randint(0, 1 << (n - rep_neg.bit_count()))
    rep = (rep_neg, rep_pos)

    v = tv.decompress_v2(rep, n)
    check_decompress_v2(rep, n, v)


# === Combination Tests ===
def check_combination(p, v, is_balanced, meetlwe=False):
    n = v.shape[0]
    w = np.count_nonzero(v)
    fst, snd = v[p[: n // 2]], v[p[n // 2:]]

    non_zero_count = w // 4 + (w + 1) // 4 if meetlwe else w // 2
    condition = np.count_nonzero(fst) == non_zero_count
    if is_balanced:
        negative_count = (
            w // 8 + (w // 2 + 1) // 4 if meetlwe else (w // 2) // 2
        )
        condition = condition and np.sum(fst == -1) == negative_count
        if meetlwe:
            condition = condition and np.sum(snd == -1) == w // 2 - negative_count

    return condition


def check_get_good_combinations(v, is_balanced, iter, meetlwe=False):
    n = v.shape[0]
    w = np.count_nonzero(v)
    assert isinstance(iter, Iterable)
    combinations = set()
    for p in iter:
        combinations.add(tuple(p))
        assert p.shape == (n,)
        assert p.dtype == np.intp
        assert set(p) == set(range(n))
        assert check_combination(p, v, is_balanced, meetlwe)

    if is_balanced:
        negative_count = (
            w // 8 + (w // 2 + 1) // 4 if meetlwe else (w // 2) // 2
        )
        non_zero_count = w // 4 + (w + 1) // 4 if meetlwe else w // 2
        positive_count = non_zero_count - negative_count
        expected_qnt = (
            comb(w // 2, negative_count)
            * comb((w + 1) // 2, positive_count)
            * comb(n - w, n // 2 - non_zero_count)
        )
    else:
        non_zero_count = w // 4 + (w + 1) // 4 if meetlwe else w // 2
        expected_qnt = comb(w, non_zero_count) * comb(
            n - w, n // 2 - non_zero_count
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
@pytest.mark.dependency(name="ternary_good_combs")
def test_get_good_combinations(v, is_balanced):
    iter = tv.get_good_combinations(v, is_balanced)
    check_get_good_combinations(v, is_balanced, iter)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="ternary_good_combs_RND", depends=["ternary_good_combs"])
def test_get_good_combinations_random():
    n = np.random.randint(2, 8)
    w = np.random.randint(2, n + 1)
    is_balanced = np.random.choice([True, False])
    v = tv.get_random(n, w, np.random.default_rng(), is_balanced)

    iter = tv.get_good_combinations(v, is_balanced)
    check_get_good_combinations(v, is_balanced, iter)


@pytest.mark.parametrize(
    "v, is_balanced",
    [
        (np.array([1, -1, 0, 1, -1, 0], dtype=np.int8), True),
        (np.array([1, -1, 1, 0, 0, 0], dtype=np.int8), False),
        (np.array([1, -1, 1, -1, 1, -1, 0, 0], dtype=np.int8), True),
    ],
)
@pytest.mark.dependency(name="ternary_good_combs_meetlwe")
def test_get_good_combinations_meetlwe(v, is_balanced):
    iter = tv.get_good_combinations(v, is_balanced, meetlwe=True)
    check_get_good_combinations(v, is_balanced, iter, meetlwe=True)


@pytest.mark.repeat(100)
@pytest.mark.dependency(
    name="ternary_good_combs_meetlwe_RND",
    depends=["ternary_good_combs_meetlwe"],
)
def test_get_good_combinations_meetlwe_random():
    n = np.random.randint(2, 9)
    w = np.random.randint(2, n + 1)
    is_balanced = np.random.choice([True, False])
    v = tv.get_random(n, w, np.random.default_rng(), is_balanced)

    iter = tv.get_good_combinations(v, is_balanced, meetlwe=True)
    check_get_good_combinations(v, is_balanced, iter, meetlwe=True)


def check_get_bad_combinations(v, is_balanced, iter):
    n = v.shape[0]
    w = np.count_nonzero(v)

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


@pytest.mark.parametrize(
    "v, is_balanced",
    [
        (np.array([1, -1, 0, 0], dtype=np.int8), False),
        (np.array([1, -1, 0, 1, -1, 0], dtype=np.int8), True),
        (np.array([1, 1, -1, 0, 0, 0], dtype=np.int8), False),
        (np.array([0, 0, 1, -1, 1, -1, 0, 0], dtype=np.int8), True),
    ],
)
@pytest.mark.dependency(name="ternary_bad_combs")
def test_get_bad_combinations(v, is_balanced):
    iter = tv.get_bad_combinations(v, is_balanced)
    check_get_bad_combinations(v, is_balanced, iter)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="ternary_bad_combs_RND", depends=["ternary_bad_combs"])
def test_get_bad_combinations_random():
    n = np.random.randint(2, 8)
    w = np.random.randint(2, n + 1)
    is_balanced = np.random.choice([True, False])
    v = tv.get_random(n, w, np.random.default_rng(), is_balanced)

    iter = tv.get_bad_combinations(v, is_balanced)
    check_get_bad_combinations(v, is_balanced, iter)


# === Get Random Ternary Vector Tests ===
def check_get_random_ternary_vector(n, w, is_balanced, v):
    assert v.shape == (n,)
    assert np.count_nonzero(v) == w
    assert np.all(np.isin(v, [-1, 0, 1]))
    if is_balanced:
        assert np.sum(v == -1) == w // 2
        assert np.sum(v == 1) == (w + 1) // 2


@pytest.mark.parametrize(
    "n, w, is_balanced",
    [
        (10, 4, False),
        (15, 7, True),
        (20, 10, False),
        (25, 13, True),
    ],
)
@pytest.mark.dependency(name="ternary_random")
def test_get_random_ternary_vector(n, w, is_balanced):
    rng = np.random.default_rng()
    v = tv.get_random(n, w, rng, is_balanced)
    check_get_random_ternary_vector(n, w, is_balanced, v)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="ternary_random_RND", depends=["ternary_random"])
def test_get_random_ternary_vector_random():
    n = np.random.randint(1, 100)
    w = np.random.randint(1, n + 1)
    is_balanced = np.random.choice([True, False])

    rng = np.random.default_rng()
    v = tv.get_random(n, w, rng, is_balanced)
    check_get_random_ternary_vector(n, w, is_balanced, v)


# === Get From Range Tests ===
@pytest.mark.parametrize(
    "n, w, qnt_negative, div",
    [
        (4, 2, None, 2),
        (4, 2, 1, 2),
        (5, 3, None, 3),
        (5, 3, 2, 3),
        (6, 4, None, 4),
        (6, 4, 2, 4),
    ],
)
@pytest.mark.dependency(
    name="get_from_range",
    depends=[
        "ternary_decompress2_RND",
        "binary_get_weighted_ith_RND",
        "binary_next_weighted_RND",
    ],
    scope="session",
)
def test_get_from_range(n, w, qnt_negative, div):
    binomial.precompute(n)

    # Full
    vectors = list(tv.get_from_range(n, w, qnt_negative, 0, None))
    check_get_all_ternary_vectors(n, w, qnt_negative, vectors)

    # In ranges
    total = comb(n, w) * (comb(w, qnt_negative) if qnt_negative is not None else 2**w)
    range_size = (total + div - 1) // div

    vectors = []
    for i in range(div):
        act_vectors = list(
            tv.get_from_range(n, w, qnt_negative, i * range_size, range_size)
        )
        vectors.extend(act_vectors)

    check_get_all_ternary_vectors(n, w, qnt_negative, vectors)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="get_from_range_RND", depends=["get_from_range"])
def test_get_from_range_random():
    n = np.random.randint(1, 10)
    w = np.random.randint(1, n + 1)
    qnt_negative = None if np.random.random() < 0.5 else np.random.randint(0, w + 1)
    div = np.random.randint(2, 10)

    binomial.precompute(n)

    # Full
    vectors = list(tv.get_from_range(n, w, qnt_negative, 0, None))
    check_get_all_ternary_vectors(n, w, qnt_negative, vectors)

    # In ranges
    total = comb(n, w) * (comb(w, qnt_negative) if qnt_negative is not None else 2**w)
    range_size = (total + div - 1) // div

    vectors = []
    for i in range(div):
        act_vectors = list(
            tv.get_from_range(n, w, qnt_negative, i * range_size, range_size)
        )
        vectors.extend(act_vectors)

    check_get_all_ternary_vectors(n, w, qnt_negative, vectors)


# === Get All Ternary Vectors Tests ===
def check_get_all_ternary_vectors(n, w, qnt_negative, vectors):
    if qnt_negative is not None:
        assert len(set(map(tuple, vectors))) == comb(n, w) * comb(w, qnt_negative)
    else:
        assert len(set(map(tuple, vectors))) == comb(n, w) * (2**w)

    for v in vectors:
        assert v.shape == (n,)
        assert np.count_nonzero(v) == w
        assert np.all(np.isin(v, [-1, 0, 1]))
        if qnt_negative is not None:
            assert np.sum(v == -1) == qnt_negative
            assert np.sum(v == 1) == w - qnt_negative


@pytest.mark.parametrize(
    "n, w, qnt_negative",
    [
        (5, 2, None),
        (6, 3, 3),
        (7, 4, None),
        (8, 5, 4),
    ],
)
@pytest.mark.dependency(name="all_ternary")
def test_get_all_ternary_vectors(n, w, qnt_negative):
    vectors = list(tv.get_all(n, w, qnt_negative))
    check_get_all_ternary_vectors(n, w, qnt_negative, vectors)


@pytest.mark.parametrize("specify_negative", [True, False])
@pytest.mark.repeat(100)
@pytest.mark.dependency(name="all_ternary_RND", depends=["all_ternary"])
def test_get_all_ternary_vectors_random(specify_negative):
    n = np.random.randint(1, 10)
    w = np.random.randint(1, n + 1)
    qnt_negative = np.random.choice(range(0, w + 1)) if specify_negative else None
    vectors = list(tv.get_all(n, w, qnt_negative))
    check_get_all_ternary_vectors(n, w, qnt_negative, vectors)


def check_get_all_distributed(d, n, w, qnt_negative, iterators):
    assert len(iterators) == d

    if qnt_negative is not None:
        expected_total = comb(n, w) * comb(w, qnt_negative)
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
            if qnt_negative is not None:
                assert np.sum(v == -1) == qnt_negative
                assert np.sum(v == 1) == w - qnt_negative
        assert qnt == expected_per_iterator or qnt == expected_per_iterator + 1
    assert len(tv_set) == expected_total


@pytest.mark.parametrize(
    "d, n, w, qnt_negative",
    [
        (5, 5, 2, None),
        (5, 6, 3, 3),
        (5, 7, 4, None),
        (5, 8, 5, 4),
    ],
)
@pytest.mark.dependency(name="all_ternary_distributed", depends=["all_ternary_RND"])
def test_get_all_ternary_vectors_distributed(d, n, w, qnt_negative):
    iterators = tv.get_all_distributed(d, n, w, qnt_negative)
    check_get_all_distributed(d, n, w, qnt_negative, iterators)


@pytest.mark.parametrize("specify_negative", [True, False])
@pytest.mark.repeat(100)
@pytest.mark.dependency(
    name="all_ternary_distributed_RND", depends=["all_ternary_distributed"]
)
def test_get_all_ternary_vectors_distributed_random(specify_negative):
    d = np.random.randint(2, 16)
    n = np.random.randint(1, 10)
    w = np.random.randint(1, n + 1)
    qnt_negative = np.random.choice(range(0, w + 1)) if specify_negative else None
    iterators = tv.get_all_distributed(d, n, w, qnt_negative)
    check_get_all_distributed(d, n, w, qnt_negative, iterators)
