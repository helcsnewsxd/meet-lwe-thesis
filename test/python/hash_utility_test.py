import pytest

import os
import sys
import numpy as np
from collections.abc import Iterable

path = os.path.join(os.path.dirname(__file__), "..", "..", "src", "python")
sys.path.append(path)
import hash_utility as hu  # noqa: E402


# === Compress Binary Tests ===
@pytest.mark.parametrize(
    "v",
    [
        np.array([0, 1, 0, 1], dtype=np.bool_),
        np.array([0, 0, 0, 0], dtype=np.bool_),
        np.array([1, 1, 1, 1], dtype=np.bool_),
        np.array([0, 1, 0, 1, 1, 0], dtype=np.bool_),
    ],
)
def test_compress_binary(v):
    rep = hu.compress_binary(v)

    assert isinstance(rep, int)
    for i in range(v.shape[0]):
        if v[i]:
            assert rep & (1 << i)
        else:
            assert not (rep & (1 << i))
    assert rep >> v.shape[0] == 0


@pytest.mark.repeat(100)
def test_compress_binary_random():
    n = np.random.randint(1, 100)
    v = np.random.choice([0, 1], size=n).astype(np.bool_)

    rep = hu.compress_binary(v)

    assert isinstance(rep, int)
    for i in range(v.shape[0]):
        if v[i]:
            assert rep & (1 << i)
        else:
            assert not (rep & (1 << i))
    assert rep >> v.shape[0] == 0


# === Listed Half-Section Hashing Tests ===
@pytest.mark.parametrize(
    "x, q",
    [
        (np.array([0, 1, 2, 3], dtype=np.int32), 6),
        (np.array([2, 3, 4, 5], dtype=np.int32), 8),
        (np.array([1, 2, 3, 4], dtype=np.int32), 10),
        (np.array([0, 3, 4, 9], dtype=np.int32), 12),
        (np.array([15, 15, 15, 15], dtype=np.int32), 16),
    ],
)
def test_listed_half_section(x, q):
    hashes = hu.listed_half_section(x, q)

    assert isinstance(hashes, Iterable)
    qnt = [[0, 0] for _ in x]
    total = 0
    for h in hashes:
        total += 1
        assert isinstance(h, int)
        for i in range(x.shape[0]):
            qnt[i][h & (1 << i) > 0] += 1

    b = 0
    for i in range(x.shape[0]):
        if 0 <= x[i] < q // 2 - 1:
            assert qnt[i][0] == total and qnt[i][1] == 0
        elif q // 2 <= x[i] < q - 1:
            assert qnt[i][0] == 0 and qnt[i][1] == total
        else:
            b += 1
            assert qnt[i][0] == total // 2 and qnt[i][1] == total // 2

    assert total == 2**b


@pytest.mark.repeat(100)
def test_listed_half_section_random():
    n = np.random.randint(1, 10)
    q = np.random.randint(4, 20)
    x = np.random.randint(0, q, size=n).astype(np.int32)

    hashes = hu.listed_half_section(x, np.int32(q))

    assert isinstance(hashes, Iterable)
    qnt = [[0, 0] for _ in x]
    total = 0
    for h in hashes:
        total += 1
        assert isinstance(h, int)
        for i in range(x.shape[0]):
            qnt[i][h & (1 << i) > 0] += 1

    b = 0
    for i in range(x.shape[0]):
        if 0 <= x[i] < q // 2 - 1:
            assert qnt[i][0] == total and qnt[i][1] == 0
        elif q // 2 <= x[i] < q - 1:
            assert qnt[i][0] == 0 and qnt[i][1] == total
        else:
            b += 1
            assert qnt[i][0] == total // 2 and qnt[i][1] == total // 2

    assert total == 2**b
