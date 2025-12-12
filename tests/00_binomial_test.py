import pytest

import math
import numpy as np

from lwe import binomial


@pytest.mark.parametrize(
    "n, v_list",
    [
        (20, [(5, 2), (10, 3), (15, 7), (20, 10)]),
        (25, [(6, 3), (12, 4), (18, 9), (25, 12)]),
        (30, [(10, 5), (15, 7), (20, 10), (30, 15)]),
        (35, [(7, 3), (14, 5), (21, 10), (35, 17)]),
    ],
)
@pytest.mark.dependency(name="Binomial")
def test_binomial(n, v_list):
    binomial.precompute(n)
    assert len(binomial.binomial_table) == n + 1
    for m, k in v_list:
        assert binomial.get(m, k) == math.comb(m, k)

    with pytest.raises(ValueError):
        binomial.get(n + 1, 0)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="Binomial_RND", depends=["Binomial"])
def test_binomial_random():
    n = np.random.randint(1, 100)
    binomial.precompute(n)
    assert len(binomial.binomial_table) == n + 1
    for _ in range(20):
        m = np.random.randint(0, n + 1)
        k = np.random.randint(-5, n + 6)
        assert binomial.get(m, k) == (math.comb(m, k) if 0 <= k <= m else 0)

    for _ in range(5):
        with pytest.raises(ValueError):
            m = np.random.randint(n + 1, n + 100)
            k = np.random.randint(0, m + 1)
            binomial.get(m, k)
