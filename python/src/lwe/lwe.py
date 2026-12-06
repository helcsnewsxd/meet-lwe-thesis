import os
import itertools
import numpy as np
import numpy.typing as npt
from typing import Tuple

from . import ternary_vector


# === Save/Load Functions ===
def read(
    public_file: str,
    private_file: str | None = None,
    permutation_file: str | None = None,
) -> Tuple[
    Tuple[int, int, np.int32, npt.NDArray[np.int32], npt.NDArray[np.int32]],
    Tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]] | None,
    npt.NDArray[np.intp] | None,
]:
    """
    Read LWE instance data from the specified files.

    Parameters
    ----------
    public_file : str
        Path to the public file containing LWE parameters and data.
    private_file : str | None, optional
        Path to the private file containing secret vectors (default is None).
    permutation_file : str | None, optional
        Path to the permutation file containing permutation vectors (default is None).

    Returns
    -------
    (public_data, private_data, permutation_data) : Tuple
        Tuple containing:
        - public_data: Tuple of (n, w, q, A, b)
        - private_data: Tuple of (e, s) or None
        - permutation_data: Index permutation vectors or None
    """

    for file in [public_file, private_file, permutation_file]:
        if file is None:
            continue
        elif not os.path.exists(file):
            raise FileNotFoundError(f"File {file} doesn't exists")
        elif not os.path.isfile(file):
            raise IsADirectoryError(f"Isn't a file: {file}")

    public_data, private_data, permutation_data = None, None, None

    # Public file
    with open(public_file, "r") as f:
        n, w, q = [int(x) for x in f.readline().split(" ")]
        q = np.int32(q)
        f.readline()

        A = np.loadtxt(f, dtype=np.int32, max_rows=n)
        f.readline()

        b = np.loadtxt(f, dtype=np.int32, max_rows=n)
        public_data = (n, w, q, A, b)

    # Private file
    if private_file:
        with open(private_file, "r") as f:
            e = np.loadtxt(f, dtype=np.int8, max_rows=n)
            f.readline()

            s = np.loadtxt(f, dtype=np.int8, max_rows=n)
            private_data = (e, s)

    # Permutation file
    if permutation_file:
        with open(permutation_file, "r") as f:
            qnt = int(f.readline())
            f.readline()

            permutation_list = np.zeros(shape=(qnt, n), dtype=np.intp)
            for i in range(qnt):
                permutation_list[i] = np.loadtxt(f, dtype=np.intp, max_rows=n)
                f.readline()

            permutation_data = permutation_list

    return public_data, private_data, permutation_data


def write(
    public_data: Tuple[
        str, Tuple[int, int, np.int32, npt.NDArray[np.int32], npt.NDArray[np.int32]]
    ],
    private_data: Tuple[str, Tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]]]
    | None = None,
    permutation_data: Tuple[str, npt.NDArray[np.intp]] | None = None,
    permutation_data_meetlwe: Tuple[str, npt.NDArray[np.intp]] | None = None,
) -> None:
    """
    Write LWE instance data to the specified files.

    Parameters
    ----------
    public_data : Tuple[str, Tuple[int, int, np.int32, npt.NDArray[np.int32],
                        npt.NDArray[np.int32]]]
        Path to the public file and public data (n, w, q, A, b).
    private_data : Tuple[str, Tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]]]
                   | None, optional
        Path to the private file and private data (e, s) (default is None).
    permutation_data : Tuple[str, npt.NDArray[np.intp]] | None, optional
        Path to the permutation file and permutation data (default is None).
    permutation_data_meetlwe : Tuple[str, npt.NDArray[np.intp]] | None, optional
        Path to the MeetLWE permutation file and permutation data (default is None).

    Returns
    -------
    None
    """

    # Public data
    public_file, (n, w, q, A, b) = public_data
    with open(public_file, "w") as f:
        f.write(f"{n} {w} {int(q)}\n\n")
        np.savetxt(f, A, fmt="%d")
        f.write("\n")
        np.savetxt(f, b, fmt="%d")

    # Private data
    if private_data:
        private_file, (e, s) = private_data
        with open(private_file, "w") as f:
            np.savetxt(f, e, fmt="%d")
            f.write("\n")
            np.savetxt(f, s, fmt="%d")

    # Permutation data
    if permutation_data:
        permutation_file, permutations = permutation_data
        with open(permutation_file, "w") as f:
            f.write(f"{permutations.shape[0]}\n\n")
            for perm in permutations:
                np.savetxt(f, perm, fmt="%d")
                f.write("\n")

    # Permutation data for MeetLWE
    if permutation_data_meetlwe:
        permutation_file_meetlwe, permutations_meetlwe = permutation_data_meetlwe
        with open(permutation_file_meetlwe, "w") as f:
            f.write(f"{permutations_meetlwe.shape[0]}\n\n")
            for perm in permutations_meetlwe:
                np.savetxt(f, perm, fmt="%d")
                f.write("\n")


# === Random Generation Functions ===
def get_random(
    n: int,
    w: int,
    q: np.int32,
    rng: np.random.Generator,
    is_balanced: bool = False,
    qnt_combinations: Tuple[int, int] = (0, 0),
) -> Tuple[
    Tuple[int, int, np.int32, npt.NDArray[np.int32], npt.NDArray[np.int32]],
    Tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]],
    Tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]],
]:
    """
    Generate a random LWE instance along with secret vectors and permutation data.

    Parameters
    ----------
    n: int
        Vector/matrix dimension.
    w: int
        Secret vector weight (number of non-zero entries).
    q: np.int32
        Modulus.
    rng: np.random.Generator
        Random number generator instance.
    is_balanced: bool, optional
        If True, the generated secret and error vectors will have w//2 quantity of -1
        and (w+1)//2 quantity of +1.
    qnt_combinations: Tuple[int, int], optional
        Quantity of bad and good combinations to generate (default is (0, 0)).

    Returns
    -------
    (public_data, private_data, permutation_data) : Tuple
        Tuple containing:
        - public_data: Tuple of (n, w, q, A, b)
        - private_data: Tuple of (e, s)
        - permutation_data: Index permutation vectors
        - permutation_data_meetlwe: Index permutation vectors for MeetLWE algorithm
    """

    # Public and private data
    A = rng.integers(low=0, high=q, size=(n, n)).astype(np.int32)
    s = ternary_vector.get_random(n, w, rng, is_balanced)
    e = ternary_vector.get_random(n, w, rng, rng.choice([True, False]))
    b = (A @ s - e) % q

    # Permutation data
    bad_combinations = list(
        itertools.islice(
            ternary_vector.get_bad_combinations(s, is_balanced), qnt_combinations[0]
        )
    )
    good_combinations = list(
        itertools.islice(
            ternary_vector.get_good_combinations(s, is_balanced), qnt_combinations[1]
        )
    )
    good_combinations_meetlwe = list(
        itertools.islice(
            ternary_vector.get_good_combinations(s, is_balanced, meetlwe=True),
            qnt_combinations[1],
        )
    )

    return (
        (n, w, q, A, b),
        (e, s),
        (
            np.array(bad_combinations, dtype=np.intp),
            np.array(good_combinations, dtype=np.intp),
            np.array(good_combinations_meetlwe, dtype=np.intp)
        ),
    )


# === Calculation Functions ===
def is_valid_secret(
    A: npt.NDArray[np.int32],
    b: npt.NDArray[np.int32],
    s: npt.NDArray[np.int8],
    q: np.int32,
) -> np.bool:
    """
    Check if the given secret vector `s` is valid for the LWE instance defined by
    public parameters `A`, `b`, and modulus `q`.

    Parameters
    ----------
    A : npt.NDArray[np.int32]
        Public matrix.
    b : npt.NDArray[np.int32]
        Public vector result.
    s : npt.NDArray[np.int8]
        Secret vector to be validated.
    q : np.int32
        Modulus.

    Returns
    -------
    b: np.bool
        Indicates whether `s` is a valid secret vector for the given LWE instance.
    """

    return ternary_vector.is_ternary((A @ s - b) % q, q)
