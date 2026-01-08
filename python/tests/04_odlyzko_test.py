import pytest

import numpy as np

from lwe import lwe, odlyzko


@pytest.mark.repeat(100)
@pytest.mark.parametrize("is_balanced", [True, False])
@pytest.mark.dependency(
    name="odlyzko_fixed_attack",
    depends=[
        "IntListDict_RND",
        "odlyzko_hashing_RND",
        "ternary_compress_decompress",
        "lwe_s_valid_RND",
    ],
    scope="session",
)
def test_get_secret_random(is_balanced):
    n = np.random.randint(4, 12)
    w = np.random.randint(1, n)
    q = np.int32(100)
    rng = np.random.default_rng()

    public_data, private_data, permutation_data = lwe.get_random(
        n, w, q, rng, is_balanced, (1, 1)
    )

    # Check invalid permutation
    s = odlyzko.attack(public_data, is_balanced, permutation_data[0])
    assert s is None

    # Check valid permutation
    s = odlyzko.attack(public_data, is_balanced, permutation_data[1])
    assert s is not None
    assert np.array_equal(s, private_data[1])


@pytest.mark.repeat(100)
@pytest.mark.parametrize("is_balanced", [True, False])
@pytest.mark.dependency(
    name="odlyzko_attack",
    depends=["odlyzko_fixed_attack"],
)
def test_attack(is_balanced):
    n = np.random.randint(4, 12)
    w = np.random.randint(1, n)
    q = np.int32(100)
    rng = np.random.default_rng()

    public_data, private_data, _ = lwe.get_random(n, w, q, rng, is_balanced, (1, 1))

    s = odlyzko.attack(public_data, is_balanced, None)
    assert s is not None
    assert np.array_equal(s, private_data[1])


@pytest.mark.repeat(100)
@pytest.mark.parametrize("is_balanced", [True, False])
@pytest.mark.dependency(
    name="odlyzko_attack_random",
    depends=["odlyzko_attack"],
)
def test_attack_random(is_balanced):
    n = np.random.randint(4, 12)
    w = np.random.randint(1, n)
    q = np.int32(100)
    rng = np.random.default_rng()

    public_data, private_data, _ = lwe.get_random(n, w, q, rng, is_balanced, (1, 1))

    s = odlyzko.attack(public_data, is_balanced, rng=rng)
    assert s is not None
    assert np.array_equal(s, private_data[1])
