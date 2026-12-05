import itertools
import more_itertools
import numpy as np
import numpy.typing as npt
from typing import Iterator, Tuple, List

from . import binary_vector, binomial


# === Little utils ===
def is_ternary(x: npt.NDArray[np.int32], q: np.int32) -> np.bool:
    """
    Check if the input vector is a ternary vector in the set {-1, 0, 1}.

    Parameters
    ----------
    x: npt.NDArray[np.int32]
        Vector to check.
    q: int
        Modulus value.

    Returns
    -------
    b: np.bool
        Boolean indicating if the vector is ternary.
    """

    return np.all(np.isin(x, [-1, 0, 1, int(q) - 1]))


def compress(v: npt.NDArray[np.int8]) -> Tuple[int, int]:
    """
    Compress a ternary vector into a tuple of two integers representing
    negative and positive positions.

    Parameters
    ----------
    v: npt.NDArray[np.int8]
        Vector to compress.

    Returns
    -------
    pos: Tuple[int, int]
        Positions of negative and positive entries.
    """

    negative_positions = binary_vector.compress(v == -1)
    positive_positions = binary_vector.compress(v == 1)
    return negative_positions, positive_positions


def decompress(rep: Tuple[int, int], n: int) -> npt.NDArray[np.int8]:
    """
    Decompress a tuple of two integers representing negative and positive
    positions into a ternary vector.

    Parameters
    ----------
    rep: Tuple[int, int]
        Compressed representation of the vector.
    n: int
        Vector length.

    Returns
    -------
    v: npt.NDArray[np.int8]
        Vector of shape (n,).
    """

    negative_positions, positive_positions = rep

    v = np.zeros(shape=(n,), dtype=np.int8)
    for i in range(n):
        if negative_positions & (1 << i):
            v[i] = -1
        elif positive_positions & (1 << i):
            v[i] = 1
    return v


def decompress_v2(rep: Tuple[int, int], n: int) -> npt.NDArray[np.int8]:
    """
    Decompress a tuple of two integers representing negative and positive
    positions into a ternary vector.
    This version assumes that positive positions are stored
    in a compacted manner.

    Parameters
    ----------
    rep: Tuple[int, int]
        Representation of the vector.
    n: int
        Size of the vector.

    Returns
    -------
    v: npt.NDArray[np.int8]
        Vector of shape (n,).
    """

    negative_positions, positive_positions = rep

    v = np.zeros(shape=(n,), dtype=np.int8)
    pos_idx = 0
    for i in range(n):
        if negative_positions & (1 << i):
            v[i] = -1
        else:
            if positive_positions & (1 << pos_idx):
                v[i] = 1
            pos_idx += 1
    return v


# === Permutation utilities ===
def get_good_combinations(
    v: npt.NDArray[np.int8], is_balanced: bool = False, meetlwe: bool = False
) -> Iterator[npt.NDArray[np.intp]]:
    """
    Generate all good combinations of a ternary vector `v` of length `n`.
    By good combinations, we mean those that split `v` into two halves
    with equal weight `w//2` and, if `is_balanced` is True, with non-zero
    values equally distributed.

    Parameters
    ----------
    v: npt.NDArray[np.int8]
        Ternary vector to permute.
    is_balanced: bool, optional
        If True, the generated combinations will have w//2 quantity of -1
    meetlwe: bool, optional
        If True, the generated combinations will be suitable for the MeetLWE algorithm.
        I.e., if balanced is True, the generated combinations will have (w//8 + (w//2 + 1)//4)
        quantity of -1 in the first n//2 coordinates, and ((w//4 + 1) // 2 + (((w//2 + 1) // 2) + 1) // 2)
        quantity of -1 in the last (n + 1)//2 coordinates.

    Returns
    -------
    P: Iterator[npt.NDArray[np.intp]]
        Iterator of permutation indices of shape (n,).
    """

    n = v.shape[0]

    full_idx = np.arange(n)
    non_zero_positions = np.nonzero(v)[0]
    zero_positions = np.setdiff1d(full_idx, non_zero_positions)

    w = non_zero_positions.shape[0]

    if is_balanced:
        negative_positions = np.where(v == -1)[0]
        positive_positions = np.where(v == 1)[0]

        if meetlwe:
            non_zero_count = w // 4 + (w + 1) // 4
            negative_count = w // 8 + (w // 2 + 1) // 4
        else:
            non_zero_count = w // 2
            negative_count = (w // 2) // 2

        positive_count = non_zero_count - negative_count
        zero_count = n // 2 - non_zero_count

        for neg_part in itertools.combinations(negative_positions, negative_count):
            for pos_part in itertools.combinations(
                positive_positions, positive_count
            ):
                for zero_part in itertools.combinations(
                    zero_positions, zero_count
                ):
                    fst = np.array(
                        tuple(itertools.chain(neg_part, pos_part, zero_part)),
                        dtype=np.intp,
                    )
                    snd = np.setdiff1d(full_idx, fst)
                    yield np.concatenate((fst, snd))
    else:
        # w//2 non-zero values with arbitrary negative ones
        non_zero_count = w // 4 + (w + 1) // 4 if meetlwe else w // 2
        for non_zero_part in itertools.combinations(non_zero_positions, non_zero_count):
            for zero_part in itertools.combinations(zero_positions, n // 2 - non_zero_count):
                fst = np.array(
                    tuple(itertools.chain(non_zero_part, zero_part)),
                    dtype=np.intp,
                )
                snd = np.setdiff1d(full_idx, fst)
                yield np.concatenate((fst, snd))


def get_bad_combinations(
    v: npt.NDArray[np.int8], is_balanced: bool = False
) -> Iterator[npt.NDArray[np.intp]]:
    """
    Generate all bad combinations of a ternary vector `v` of length `n`.
    By bad combinations, we mean those that do not split `v` into two halves
    with equal weight `w//2` or, if `is_balanced` is True,
    those that do not have non-zero values equally distributed.

    Parameters
    ----------
    v: npt.NDArray[np.int8]
        Vector to permute.
    is_balanced: bool, optional
        If True, the generated permutations will have w//2 quantity of -1

    Returns
    -------
    P: Iterator[npt.NDArray[np.intp]]
        Iterator of permutation indices of shape (n,).
    """

    n = v.shape[0]

    full_idx = np.arange(n)
    non_zero_positions = np.nonzero(v)[0]
    zero_positions = np.setdiff1d(full_idx, non_zero_positions)

    w = non_zero_positions.shape[0]

    # Wrong first-half weight (k != w//2)
    for k in range(min(w, n // 2) + 1):
        if k == w // 2:
            continue

        for zero_part in itertools.combinations(zero_positions, n // 2 - k):
            for non_zero_part in itertools.combinations(non_zero_positions, k):
                fst = np.array(
                    tuple(itertools.chain(non_zero_part, zero_part)),
                    dtype=np.intp,
                )
                snd = np.setdiff1d(full_idx, fst)
                yield np.concatenate((fst, snd))

    # Good first-half weight (k == w//2) but wrong quantity of negative ones (g != k//2)
    if is_balanced:
        k = w // 2
        negative_positions = np.where(v == -1)[0]
        positive_positions = np.where(v == 1)[0]

        for g in range(k + 1):
            if g == k // 2:
                continue
            for neg_part in itertools.combinations(negative_positions, g):
                for pos_part in itertools.combinations(positive_positions, k - g):
                    for zero_part in itertools.combinations(zero_positions, n // 2 - k):
                        fst = np.array(
                            tuple(itertools.chain(neg_part, pos_part, zero_part)),
                            dtype=np.intp,
                        )
                        snd = np.setdiff1d(full_idx, fst)
                        yield np.concatenate((fst, snd))


# === Get random ternary vector ===
def get_random(
    n: int, w: int, rng: np.random.Generator, is_balanced: bool = False
) -> npt.NDArray[np.int8]:
    """
    Generate a random ternary vector of length `n` with `w` non-zero entries.

    Parameters
    ----------
    n: int
        Vector length.
    w: int
        Vector weight (number of non-zero entries).
    rng: np.random.Generator
        Random number generator instance.
    is_balanced: bool, optional
        If True, the generated vector will have w//2 quantity of -1
        and (w+1)//2 quantity of +1.
        Default is False.

    Returns
    -------
    v: npt.NDArray[np.int8]
        Random ternary vector of shape (n,).
    """

    # 1. Choose w different non-zero positions
    weighted_positions = rng.choice(n, size=w, replace=False)

    # 2. Generate random +/-1 for those positions
    if is_balanced:
        negative_values = rng.choice(w, size=w // 2, replace=False)
        values = np.ones(shape=(w,), dtype=np.int8)
        values[negative_values] = -1
    else:
        values = rng.choice([-1, 1], size=w, replace=True)

    # 3. Create the ternary vector
    v = np.zeros(shape=(n,), dtype=np.int8)
    v[weighted_positions] = values

    return v


# === Get ternary vectors list ===
def get_from_range(
    n: int,
    w: int,
    qnt_negative: int | None = None,
    start: int = 0,
    max_to_get: int | None = None,
) -> Iterator[npt.NDArray[np.int8]]:
    """
    Generate ternary vectors of length `n` with `w` non-zero entries,
    starting from a specific index and yielding a specific quantity of vectors.

    Parameters
    ----------
    n: int
        Vector length.
    w: int
        Vector weight (number of non-zero entries).
    qnt_negative: int | None, optional
        Quantity of negative entries (-1) in the generated vectors
        (default is None).
    start: int, optional
        Starting index for vector generation (default is 0).
    max_to_get: int | None, optional
        Quantity of vectors to generate (default is None,
        meaning all of them that are after start).
    """

    total = binomial.get(n, w) * (
        binomial.get(w, qnt_negative) if qnt_negative is not None else 2**w
    )
    if start >= total:
        return

    # 1. Search ith ternary vector
    # 1.1 Get quantity of negative values (isn't necessary binSearch 'cause
    # LWE W parameter is small)
    i = start
    neg_range = [qnt_negative] if qnt_negative is not None else list(range(w + 1))
    jneg = 0
    for j, k in enumerate(neg_range):
        c = binomial.get(n, k) * binomial.get(n - k, w - k)
        if i < c:
            jneg = j
            break
        i -= c

    # 1.2 Get number of binary permutation for negative and positive position
    # representations
    qnt_positive_vectors = binomial.get(n - neg_range[jneg], w - neg_range[jneg])
    neg_perm_idx = i // qnt_positive_vectors
    pos_perm_idx = i - neg_perm_idx * qnt_positive_vectors

    # 1.3 Get binary permutations with specific indexes
    neg_perm = binary_vector.get_weighted_ith(neg_perm_idx, n, neg_range[jneg])
    pos_perm = binary_vector.get_weighted_ith(
        pos_perm_idx, n - neg_range[jneg], w - neg_range[jneg]
    )

    # 2. Iterate and yield ternary vectors
    if max_to_get is None:
        max_to_get = total
    assert max_to_get is not None

    for j in range(jneg, len(neg_range)):
        k = neg_range[j]
        if j > jneg:
            neg_perm = (1 << k) - 1
            pos_perm = (1 << (w - k)) - 1

        limit, limit_pos = 1 << n, 1 << (n - k)
        while max_to_get > 0 and (neg_perm & limit) == 0:
            yield decompress_v2((neg_perm, pos_perm), n)
            max_to_get -= 1

            pos_perm = binary_vector.next_weighted(pos_perm)
            if (pos_perm & limit_pos) != 0:
                pos_perm = (1 << (w - k)) - 1
                neg_perm = binary_vector.next_weighted(neg_perm)


def get_all(
    n: int, w: int, qnt_negative: int | None = None
) -> Iterator[npt.NDArray[np.int8]]:
    """
    Generate all ternary vectors of length `n` with `w` non-zero entries.

    Parameters
    ----------
    n: int
        Vector length.
    w: int
        Vector weight (number of non-zero entries).
    qnt_negative: int | None, optional
        Quantity of negative entries (-1) in the generated vectors.
        If None, all combinations of -1 and +1 are generated.
        Default is None.

    Returns
    -------
    v: Iterator[npt.NDArray[np.int8]]
        Vector iterator of shape (n,).
    """

    def balanced_list(negative_weight: int) -> Iterator[Tuple[int, ...]]:
        return more_itertools.distinct_permutations(
            [-1] * negative_weight + [1] * (w - negative_weight) + [0] * (n - w)
        )

    iterator = (
        balanced_list(qnt_negative)
        if qnt_negative is not None
        else itertools.chain.from_iterable(map(balanced_list, range(w + 1)))
    )
    return map(lambda x: np.array(x, np.int8), iterator)


def get_all_distributed(
    d: int, n: int, w: int, qnt_negative: int | None = None
) -> List[Iterator[npt.NDArray[np.int8]]]:
    """
    Generate all ternary vectors of length `n` with `w` non-zero entries,
    using distributed computation to split the workload into `d` parts.

    Parameters
    ----------
    d: int
        Workload distribution factor.
    n: int
        Vector length.
    w: int
        Vector weight (number of non-zero entries).
    qnt_negative: int | None, optional
        Quantity of negative entries (-1) in the generated vectors.
        If None, all combinations of -1 and +1 are generated.
        Default is None.

    Returns
    -------
    v: List[Iterator[npt.NDArray[np.int8]]]
        List of vector iterators of shape (n,).
    """

    return more_itertools.distribute(d, get_all(n, w, qnt_negative))
