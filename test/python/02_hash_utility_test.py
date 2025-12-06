import pytest

import os
import sys
import numpy as np
from collections.abc import Iterable

path = os.path.join(os.path.dirname(__file__), "..", "..", "src", "python")
sys.path.append(path)
import hash_utility as hu  # noqa: E402


# === Listed Half-Section Hashing Tests ===
def check_listed_half_section_hashes(x, q, hashes):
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
@pytest.mark.dependency(
    name="odlyzko_hashing", depends=["binary_compress_RND"], scope="session"
)
def test_listed_half_section(x, q):
    hashes = hu.listed_half_section(x, q)
    check_listed_half_section_hashes(x, q, hashes)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="odlyzko_hashing_RND", depends=["odlyzko_hashing"])
def test_listed_half_section_random():
    n = np.random.randint(1, 10)
    q = np.random.randint(4, 20)
    x = np.random.randint(0, q, size=n).astype(np.int32)

    hashes = hu.listed_half_section(x, np.int32(q))
    check_listed_half_section_hashes(x, q, hashes)
