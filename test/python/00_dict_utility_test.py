import pytest

import os
import sys
import numpy as np
from collections.abc import Iterable

path = os.path.join(os.path.dirname(__file__), "..", "..", "src", "python")
sys.path.append(path)
import dict_utility  # noqa: E402


# === IntListDict Tests ===
@pytest.mark.dependency(name="IntListDict")
def test_int_list_dict_append_and_query():
    my_dict = dict_utility.IntListDict()

    for i in range(5):
        assert my_dict.query(i) == []
        my_dict.append(i, (10, 15))
        assert my_dict.query(i) == [(10, 15)]
        my_dict.append(i, (20, 25))
        assert my_dict.query(i) == [(10, 15), (20, 25)]

    for i in range(5):
        assert my_dict.query(i + 10) == []
        assert my_dict.query(i) == [(10, 15), (20, 25)]


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="IntListDict_RND", depends=["IntListDict"])
def test_int_list_dict_append_and_query_random():
    my_dict = dict_utility.IntListDict()
    keys = map(lambda x: int(x), np.random.randint(0, 100, size=200))
    values = map(lambda x: tuple(x), np.random.randint(0, 1000, size=(200, 2)))

    reference = dict()

    for k, v in zip(keys, values):
        my_dict.append(k, v)
        reference.setdefault(k, []).append(v)

        assert my_dict.query(k) == reference[k]


# === DistributedDict Tests ===
@pytest.mark.dependency(name="DistributedDict", depends=["IntListDict_RND"])
def test_distributed_dict_append_and_query():
    my_dist_dict = dict_utility.DistributedDict()
    for i in range(5):
        my_dict = dict_utility.IntListDict()
        for j in range(3):
            my_dict.append(i, (i * 10 + j, i * 10 + j + 5))
            my_dict.append(100, (i * 100 + j, i * 100 + j + 5))
        my_dist_dict.append(my_dict)

    for i in range(5):
        iter = my_dist_dict.query_lazy(i)
        assert isinstance(iter, Iterable)

        values = list(iter)
        assert values == [(i * 10 + j, i * 10 + j + 5) for j in range(3)]
    assert list(my_dist_dict.query_lazy(100)) == [
        (i * 100 + j, i * 100 + j + 5) for i in range(5) for j in range(3)
    ]

    for j in range(10, 15):
        assert list(my_dist_dict.query_lazy(j)) == []


@pytest.mark.repeat(100)
@pytest.mark.dependency(name="DistributedDict_RND", depends=["DistributedDict"])
def test_distributed_dict_append_and_query_random():
    my_dist_dict = dict_utility.DistributedDict()
    reference = dict()

    num_dicts = np.random.randint(2, 6)
    for _ in range(num_dicts):
        my_dict = dict_utility.IntListDict()
        keys = map(lambda x: int(x), np.random.randint(0, 100, size=200))
        values = map(lambda x: tuple(x), np.random.randint(0, 1000, size=(200, 2)))
        for k, v in zip(keys, values):
            my_dict.append(k, v)
            reference.setdefault(k, []).append(v)
        my_dist_dict.append(my_dict)

    for k, v in reference.items():
        iter = my_dist_dict.query_lazy(k)
        assert isinstance(iter, Iterable)
        assert list(iter) == v

    for _ in range(10):
        while True:
            k = int(np.random.randint(100, 200))
            if k not in reference:
                break

        iter = my_dist_dict.query_lazy(k)
        assert isinstance(iter, Iterable)
        assert list(iter) == []
