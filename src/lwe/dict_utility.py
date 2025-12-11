from __future__ import annotations

import math
import mmh3
import numpy as np
import numpy.typing as npt
from typing import List, Iterator, Tuple

# === Dictionaries ===


class IntListDict:
    """
    Custom dictionary that maps integers to lists of tuples of integers.
    If a key has only one value, it stores it as a tuple for memory efficiency.
    """

    def __init__(self, filter: BloomFilter | None = None) -> None:
        self.dict = dict()
        self.filter = filter

    def append(self, key: int, value: Tuple[int, int]) -> None:
        """
        Append a value to the list of values for the given key.

        Parameters
        ----------
        key: int
            Key to append the value to.
        value: Tuple[int, int]
            Value to append.

        Returns
        -------
        None
        """

        v = self.dict.get(key)
        if v is None:
            self.dict[key] = value
            if self.filter is not None:
                self.filter.append(key)
        elif isinstance(v, tuple):
            self.dict[key] = [v, value]
        else:
            v.append(value)

    def query(self, key: int, h: List[int] | None = None) -> List[Tuple[int, int]]:
        """
        Query the list of values for the given key.

        Parameters
        ----------
        key: int
            Key to query.

        Returns
        -------
        v: List[Tuple[int, int]]
            List of values for the given key.
        """

        if self.filter is not None:
            if h is None:
                if not self.filter.query(key):
                    return []
            else:
                if not self.filter.query_hash(h):
                    return []

        v = self.dict.get(key)
        if v is None:
            return []
        elif isinstance(v, tuple):
            return [v]
        return v


class DistributedDict:
    """
    Distributed dictionary that manages multiple IntListDicts.
    """

    def __init__(self, filter: BloomFilter | None = None) -> None:
        self.dict_list = []
        self.filter = filter

    def append(self, d: IntListDict) -> None:
        """
        Append a new IntListDict to the distributed dictionary.

        Parameters
        ----------
        d: IntListDict
            IntListDict to append.

        Returns
        -------
        None
        """

        self.dict_list.append(d)
        if self.filter is not None:
            if d.filter is None:
                raise ValueError("Sub-dictionary appended doesn't have related filter")
            self.filter.merge(d.filter)

    def query_lazy(self, key: int) -> Iterator[Tuple[int, int]]:
        """
        Query the list of values for the given key across all IntListDicts lazily.

        Parameters
        ----------
        key: int
            Key to query.

        Returns
        -------
        iter: Iterator[Tuple[int, int]]
            Iterator over the values for the given key.
        """

        if self.filter is not None:
            h = self.filter._hash(key)
            if self.filter.query_hash(h):
                for d in self.dict_list:
                    for v in d.query(key, h):
                        yield v
        else:
            for d in self.dict_list:
                for v in d.query(key):
                    yield v


# === Probabilistic Filters ===
class BloomFilter:
    """
    Probabilistic Bloom filter for integer membership testing.
    Kirsch–Mitzenmacher optimization is used for hashing.
    """

    def __init__(
        self, n: int, m: int, k: int, S: npt.NDArray[np.uint8] | None = None
    ) -> None:
        """
        Initialize the Bloom filter.

        Parameters
        ----------
        n: int
            Number of elements expected to be added to the filter.
        m: int
            Size of the bit array.
        k: int
            Number of hash functions.
        S: npt.NDArray[np.uint8] | None
            Optional pre-allocated bit array.
        """
        self.n = n
        self.m = m
        self.k = k
        if S is not None:
            self.S = S
        else:
            self.S = np.zeros(shape=(m,), dtype=np.uint8)

    @classmethod
    def from_probability(cls, n: int, p: float) -> BloomFilter:
        """
        Create a Bloom filter from the desired probability of false positives.

        Parameters
        ----------
        n: int
            Number of elements expected to be added to the filter.
        p: float
            Desired probability of false positives.

        Returns
        -------
        BloomFilter
            A new Bloom filter instance.

        Note
        ----
        K is minimized to achieve the desired false positive rate with less
        quantity of hash functions.
        """
        if not (0 <= p <= 1):
            raise ValueError(f"Invalid value of probability p: {p:.2f}")

        m = round(-n * math.log(p) / math.log(2) ** 2)
        k = round(m / n * math.log(2))
        return cls(n, m, k)

    def merge(self, f: BloomFilter) -> None:
        """
        Merge another Bloom filter into this one.

        Parameters
        ----------
        f: BloomFilter
            Bloom filter to merge.

        Returns
        -------
        None
        """
        if not (self.n == f.n and self.m == f.m and self.k == f.k):
            raise ValueError("Filter parameters doesn't match")
        self.S |= f.S

    @staticmethod
    def _int_to_bytes(v: int) -> bytes:
        """
        Convert an integer to bytes.

        Parameters
        ----------
        v: int
            Integer to convert.

        Returns
        -------
        bytes
            Byte representation of the integer.
        """
        if v < 0:
            raise ValueError("Negative numbers for filter isn't allowed")

        if v == 0:
            return b"\x00"
        sz = (v.bit_length() + 7) // 8
        return v.to_bytes(sz, "big", signed=False)

    def _hash(self, v: int) -> List[int]:
        """
        Compute the hash values for a given integer.
        Implements the Kirsch–Mitzenmacher optimization.

        Parameters
        ----------
        v: int
            Integer to hash.

        Returns
        -------
        List[int]
            List of hash values.
        """
        x = self._int_to_bytes(v)
        h0 = mmh3.hash(x, seed=0) & 0xFFFFFFFF
        h1 = mmh3.hash(x, seed=1) & 0xFFFFFFFF
        return [(h0 + h1 * i) % self.m for i in range(self.k)]

    def append(self, v: int) -> None:
        """
        Add an element to the Bloom filter.

        Parameters
        ----------
        v: int
            Integer to add.
        """
        h = self._hash(v)
        self.S[h] = 1

    def query(self, v: int) -> np.bool_:
        """
        Check if an element is in the Bloom filter.

        Parameters
        ----------
        v: int
            Integer to check.

        Returns
        -------
        np.bool_
            True if the element is in the filter, False otherwise.
        """
        h = self._hash(v)
        return self.S[h].all()

    def query_hash(self, h: List[int]) -> np.bool_:
        """
        Check if a set of hash values is in the Bloom filter.

        Parameters
        ----------
        h: List[int]
            List of hash values to check.

        Returns
        -------
        np.bool_
            True if the hash values are in the filter, False otherwise.
        """
        return self.S[h].all()
