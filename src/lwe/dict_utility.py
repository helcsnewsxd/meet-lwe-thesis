from typing import List, Iterator, Tuple


class IntListDict:
    """
    Custom dictionary that maps integers to lists of tuples of integers.
    If a key has only one value, it stores it as a tuple for memory efficiency.
    """

    def __init__(self) -> None:
        self.dict = dict()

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
        elif isinstance(v, tuple):
            self.dict[key] = [v, value]
        else:
            v.append(value)

    def query(self, key: int) -> List[Tuple[int, int]]:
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

    def __init__(self) -> None:
        self.dict_list = []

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

        for d in self.dict_list:
            for v in d.query(key):
                yield v
