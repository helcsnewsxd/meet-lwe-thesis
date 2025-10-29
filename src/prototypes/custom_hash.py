import zlib
import numpy as np
import numpy.typing as npt
from numba import njit


def compress_binary(x: npt.NDArray[np.bool_]) -> bytes:
    """
    Compressing binary vectors.

    Parameters
    ----------
    x: npt.NDArray[np.bool_]
        Binary vector

    Returns
    -------
    b: bytes
        Compressed vector
    """
    return np.packbits(x).tobytes()


def decompress_binary(n: int, b: bytes) -> npt.NDArray[np.bool_]:
    """
    Decompressing binary vectors.

    Parameters
    ----------
    n: int
        Original vector length
    b: bytes
        Compressed vector

    Returns
    -------
    x: npt.NDArray[np.bool_]
        Binary vector
    """
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))[:n].astype(np.bool_)


def compress_vector(x: npt.NDArray[np.int32]) -> bytes:
    """
    Compressing vectors.

    Parameters
    ----------
    x: npt.NDArray[np.int32]
        Vector

    Returns
    -------
    b: bytes
        Compressed vector
    """
    return zlib.compress(x.tobytes())


def decompress_vector(b: bytes) -> npt.NDArray[np.int32]:
    """
    Decompressing vectors.

    Parameters
    ----------
    b: bytes
        Compressed vector

    Returns
    -------
    x: npt.NDArray[np.int32]
        Original vector
    """
    return np.frombuffer(zlib.decompress(b), dtype=np.int32)


@njit
def listed_hash(q: int, x: npt.NDArray[np.int32]) -> npt.NDArray[np.bool_]:
    """
    Returns the hash proposed in "How to Meet Ternary LWE Keys" paper.

    Parameters
    ----------
    q: int
        LWE modulus
    x: npt.NDArray[np.int32]
        Vector to hash

    Returns
    -------
    ret_hash: npt.NDArray[np.bool_]
        List of hashes (product for boundary positions)

    Hash definition
    ---------------
    For each position we'll have h(x_i) = {0} if (0 <= x_i < q//2-1)
                                        = {1} if (q//2 <= x_i < q-1)
                                        = {0,1} if x_i in {q//2-1, q-1}
    Final hash for x will be product of each individual hash (i.e., all possible
    combinations).
    So, it's a list of boolean vector hashes with size 2^{boundary values}.
    """
    n = x.shape[0]

    # Fixed values
    ind_hash = np.zeros(shape=(n,), dtype=np.bool_)
    boundary_pos = np.zeros(shape=(n,), dtype=np.bool_)
    m = 0
    for i in range(n):
        if 0 <= x[i] < q // 2 - 1:
            # --> [0]
            pass
        elif q // 2 <= x[i] < q - 1:
            # --> [1]
            ind_hash[i] = 1
        else:
            # --> [0, 1]
            m += 1
            boundary_pos[i] = 1

    # Free values
    sz = 1 << m
    ret_hash = np.zeros(shape=(sz, n), dtype=np.bool_)
    for msk in range(sz):
        qnt = 0
        for i in range(n):
            if boundary_pos[i]:
                ret_hash[msk][i] = (msk >> qnt) & 1
                qnt += 1
            else:
                ret_hash[msk][i] = ind_hash[i]

    return ret_hash
