binomial_table = []


def precompute(n: int) -> None:
    binomial_table.clear()
    binomial_table.append([1])

    # Pascal's triangle with C(n, k) = C(n, n - k) optimization
    for i in range(1, n + 1):
        binomial_table.append([1])
        for j in range(1, (i // 2) + 1):
            binomial_table[i].append(get(i - 1, j - 1) + get(i - 1, j))


def get(n: int, k: int) -> int:
    if not binomial_table or n >= len(binomial_table):
        raise ValueError(f"Binomial table not precomputed for this n: {n}")
    elif k < 0 or k > n:
        return 0
    if k > n // 2:
        k = n - k
    return binomial_table[n][k]
