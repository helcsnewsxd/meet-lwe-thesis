import pytest

import numpy as np

from lwe import lwe


# === Read/Write tests ===
@pytest.mark.repeat(100)
@pytest.mark.parametrize(
    "has_private, has_permutation, has_permutation_meetlwe",
    [
        (has_private, has_permutation, has_permutation_meetlwe)
        for has_private in (True, False)
        for has_permutation in (True, False)
        for has_permutation_meetlwe in (True, False)
    ],
)
@pytest.mark.dependency(name="lwe_read_write")
def test_read_write(
    tmp_path, has_private, has_permutation, has_permutation_meetlwe
):
    dir = tmp_path / "lwe_read_write_test"
    dir.mkdir()
    assert dir.exists() and dir.is_dir()

    # Random data
    n = np.random.randint(6, 10)
    w = np.random.randint(2, n + 1)
    q = np.random.randint(7, 20)
    A = np.random.randint(0, q, size=(n, n)).astype(np.int32)
    b = np.random.randint(0, q, size=n).astype(np.int32)
    e = np.random.choice([-1, 0, 1], size=n).astype(np.int8)
    s = np.random.choice([-1, 0, 1], size=n).astype(np.int8)
    permutations = np.random.randint(0, n, size=(3, n)).astype(np.intp)
    permutations_meetlwe = np.random.randint(0, n, size=(2, n)).astype(np.intp)

    public_data = (n, w, np.int32(q), A, b)
    private_data = (e, s)
    permutation_data = permutations
    permutation_data_meetlwe = permutations_meetlwe
    # Checks
    lwe.write(
        (dir / "public.txt", public_data),
        (dir / "private.txt", private_data) if has_private else None,
        (dir / "permutation.txt", permutation_data) if has_permutation else None,
        (
            dir / "permutation_meetlwe.txt",
            permutation_data_meetlwe
        )
        if has_permutation_meetlwe
        else None,
    )
    public_data_read, private_data_read, permutation_data_read = lwe.read(
        dir / "public.txt",
        dir / "private.txt" if has_private else None,
        dir / "permutation.txt" if has_permutation else None,
    )

    assert len(public_data_read) == 5
    assert public_data_read[0] == n
    assert public_data_read[1] == w
    assert public_data_read[2] == q
    assert np.array_equal(public_data_read[3], A)
    assert np.array_equal(public_data_read[4], b)

    if has_private:
        assert private_data_read is not None
        assert len(private_data_read) == 2
        assert np.array_equal(private_data_read[0], e)
        assert np.array_equal(private_data_read[1], s)
    else:
        assert private_data_read is None

    if has_permutation:
        assert permutation_data_read is not None
        assert np.array_equal(permutation_data_read, permutations)
    else:
        assert permutation_data_read is None

    if has_permutation_meetlwe:
        _, _, permutation_data_meetlwe_read = lwe.read(
            dir / "public.txt", permutation_file=dir / "permutation_meetlwe.txt"
        )
        assert permutation_data_meetlwe_read is not None
        assert np.array_equal(permutation_data_meetlwe_read, permutations_meetlwe)
    else:
        assert not (dir / "permutation_meetlwe.txt").exists()


# === Random LWE instance generation tests ===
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


def check_get_random(
    n, w, q, is_balanced, qnt_combinations, public_data, private_data, permutation_data
):
    # Check LWE instance
    n_out, w_out, q_out, A, b = public_data
    e, s = private_data
    permutations = permutation_data

    assert n_out == n
    assert w_out == w
    assert q_out == q
    assert A.shape == (n, n)
    assert b.shape == (n,)
    assert e.shape == (n,)
    assert s.shape == (n,)
    assert np.issubdtype(A.dtype, np.int32)
    assert np.issubdtype(b.dtype, np.int32)
    assert np.issubdtype(e.dtype, np.int8)
    assert np.issubdtype(s.dtype, np.int8)
    assert np.all(A >= 0) and np.all(A < q)
    assert np.all(b >= 0) and np.all(b < q)
    assert np.all(np.isin(e, [-1, 0, 1]))
    assert np.all(np.isin(s, [-1, 0, 1]))
    assert np.sum(s != 0) == w
    assert np.array_equal((A @ s - e) % q, b)

    # Check permutation data
    assert len(permutations) == 3
    for i in range(3):
        qnt_limit = qnt_combinations[0 if i == 0 else 1]
        assert permutations[i].shape[0] <= qnt_limit
        assert permutations[i].shape[0] == 0 or permutations[i].shape[1] == n
        assert np.issubdtype(permutations[i].dtype, np.intp)
        combination = set()
        for p in permutations[i]:
            combination.add(tuple(p))
            assert set(p) == set(range(n))
            if i == 0:
                assert not check_combination(p, s, is_balanced)
            elif i == 2:
                assert check_combination(p, s, is_balanced, meetlwe=True)
            else:
                assert check_combination(p, s, is_balanced)
        assert len(combination) == permutations[i].shape[0]


@pytest.mark.parametrize(
    "n,w,q,is_balanced,qnt_combinations",
    [
        (4, 2, np.int32(7), False, (2, 4)),
        (5, 3, np.int32(11), True, (4, 3)),
        (6, 4, np.int32(13), False, (5, 4)),
        (7, 3, np.int32(17), True, (6, 5)),
        (8, 6, np.int32(19), True, (5, 4)),
    ],
)
@pytest.mark.dependency(
    name="lwe_random",
    depends=[
        "ternary_random",
        "ternary_good_combs_RND",
        "ternary_bad_combs_RND",
    ],
    scope="session",
)
def test_get_random(n, w, q, is_balanced, qnt_combinations):
    rng = np.random.default_rng()
    public_data, private_data, permutation_data = lwe.get_random(
        n, w, q, rng, is_balanced, qnt_combinations
    )
    check_get_random(
        n,
        w,
        q,
        is_balanced,
        qnt_combinations,
        public_data,
        private_data,
        permutation_data,
    )


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="lwe_random_RND", depends=["lwe_random"])
def test_get_random_randomized():
    n = np.random.randint(6, 10)
    w = np.random.randint(2, n + 1)
    q = np.random.randint(7, 20)
    is_balanced = np.random.choice([True, False])
    qnt_combinations = (
        np.random.randint(0, 5),
        np.random.randint(0, 5),
    )
    rng = np.random.default_rng()

    public_data, private_data, permutation_data = lwe.get_random(
        n, w, np.int32(q), rng, is_balanced, qnt_combinations
    )
    check_get_random(
        n,
        w,
        np.int32(q),
        is_balanced,
        qnt_combinations,
        public_data,
        private_data,
        permutation_data,
    )


# === Is Valid Secret tests ===
def check_is_valid_secret(A, b, s, q, is_valid):
    if np.all(np.isin((A @ s - b) % q, [-1, 0, 1, q - 1])):
        assert is_valid
    else:
        assert not is_valid


@pytest.mark.parametrize(
    "A,b,s,q",
    [
        (
            np.array([[1, 2], [3, 4]], dtype=np.int32),
            np.array([1, 2], dtype=np.int32),
            np.array([0, 1], dtype=np.int8),
            np.int32(5),
        ),
        (
            np.array([[2, 3], [4, 5]], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.array([1, -1], dtype=np.int8),
            np.int32(7),
        ),
        (
            np.array([[1, 1], [1, 1]], dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            np.array([1, 1], dtype=np.int8),
            np.int32(3),
        ),
        (
            np.array([[0, 2], [2, 0]], dtype=np.int32),
            np.array([1, 1], dtype=np.int32),
            np.array([-1, 1], dtype=np.int8),
            np.int32(4),
        ),
    ],
)
@pytest.mark.dependency(
    name="lwe_s_valid",
    depends=["is_ternary_valid_RND"],
    scope="session",
)
def test_is_valid_secret(A, b, s, q):
    is_valid = lwe.is_valid_secret(A, b, s, q)
    check_is_valid_secret(A, b, s, q, is_valid)


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="lwe_s_valid_RND", depends=["lwe_s_valid"])
def test_is_valid_secret_random():
    n = np.random.randint(4, 8)
    A = np.random.randint(0, 20, size=(n, n)).astype(np.int32)
    s = np.random.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3]).astype(np.int8)
    q = np.random.randint(7, 20)
    if np.random.rand() < 0.5:
        # Make s a valid secret
        e = np.random.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3]).astype(np.int8)
        b = (A @ s - e) % q
    else:
        b = np.random.randint(0, q, size=n).astype(np.int32)

    is_valid = lwe.is_valid_secret(A, b, s, np.int32(q))
    check_is_valid_secret(A, b, s, np.int32(q), is_valid)
