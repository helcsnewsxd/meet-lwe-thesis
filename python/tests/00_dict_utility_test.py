import pytest

import numpy as np
from collections.abc import Iterable

from lwe import dict_utility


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

    for k, v in zip(keys, values, strict=True):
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
        for k, v in zip(keys, values, strict=True):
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


# === Probabilistic Filters ===
@pytest.mark.dependency(name="BloomFilter")
def test_bloom_filter():
    n = np.random.randint(0, 10**5)
    p = np.random.rand()
    filter = dict_utility.BloomFilter.from_probability(n, p)

    keys = map(lambda x: int(x), np.random.randint(0, 10**8, size=n))
    s = set()
    for k in keys:
        filter.append(k)
        s.add(k)

    queries = map(lambda x: int(x), np.random.randint(0, 10**8, size=n))
    for q in queries:
        if not filter.query(q):
            assert q not in s


# === Dictionaries with probabilistic filters
@pytest.mark.dependency(
    name="IntListDictBloomFilter", depends=["IntListDict_RND", "BloomFilter"]
)
def test_int_list_dict_append_and_query_filter():
    filter = dict_utility.BloomFilter.from_probability(10, 0.05)
    my_dict = dict_utility.IntListDict(filter)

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
@pytest.mark.dependency(
    name="IntListDictBloomFilter_RND", depends=["IntListDictBloomFilter"]
)
def test_int_list_dict_append_and_query_filter_random():
    filter = dict_utility.BloomFilter.from_probability(200, 0.05)
    my_dict = dict_utility.IntListDict(filter)
    keys = map(lambda x: int(x), np.random.randint(0, 100, size=200))
    values = map(lambda x: tuple(x), np.random.randint(0, 1000, size=(200, 2)))

    reference = dict()

    for k, v in zip(keys, values, strict=True):
        my_dict.append(k, v)
        reference.setdefault(k, []).append(v)

        assert my_dict.query(k) == reference[k]


@pytest.mark.dependency(
    name="DistributedDictBloomFilter",
    depends=["DistributedDict_RND", "IntListDictBloomFilter_RND"],
)
def test_distributed_dict_append_and_query_filter():
    filter = dict_utility.BloomFilter.from_probability(15, 0.05)
    my_dist_dict = dict_utility.DistributedDict(filter)
    for i in range(5):
        filter_aux = dict_utility.BloomFilter.from_probability(15, 0.05)
        my_dict = dict_utility.IntListDict(filter_aux)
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
@pytest.mark.dependency(
    name="DistributedDictBloomFilter_RND", depends=["DistributedDictBloomFilter"]
)
def test_distributed_dict_append_and_query_filter_random():
    filter = dict_utility.BloomFilter.from_probability(200 * 3, 0.05)
    my_dist_dict = dict_utility.DistributedDict(filter)
    reference = dict()

    num_dicts = np.random.randint(2, 6)
    for _ in range(num_dicts):
        filter_aux = dict_utility.BloomFilter.from_probability(200 * 3, 0.05)
        my_dict = dict_utility.IntListDict(filter_aux)
        keys = map(lambda x: int(x), np.random.randint(0, 100, size=200))
        values = map(lambda x: tuple(x), np.random.randint(0, 1000, size=(200, 2)))
        for k, v in zip(keys, values, strict=True):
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
