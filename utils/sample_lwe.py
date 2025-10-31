import os
import argparse
import itertools
import numpy as np
import numpy.typing as npt


def gen_ternary_vector(
    n: int, w: int, rng: np.random.Generator, half: bool = False
) -> npt.NDArray[np.int8]:
    """
    Get a random ternary vector of size and with weight w

    Parameters
    ----------
    n: int
        Vector size
    w: int
        Vector weight
    rng: np.random.Generator
        Random Number Generator to use for generation
    half: bool
        If it has w//2 quantity of -1 and (w+1)//2 of +1.
        Default False.

    Returns
    -------
    v: npt.NDArray[np.int32]
        Random ternary vector of size n and weight w.
        And with half quantity of -1 and +1 if required.
    """
    # Choose w non-zero positions and
    # then generate binary vector to know sign
    pos = rng.choice(range(n), size=w, replace=False)

    if half:
        idx = rng.choice(range(w), size=w // 2, replace=False)

        sign = np.ones(shape=(w,), dtype=np.int8)
        sign[idx] = -1
    else:
        sign = rng.choice([-1, 1], size=w, replace=True)

    v = np.zeros(shape=(n,), dtype=np.int8)
    v[pos] = sign

    return v


def main(
    n: int,
    q: int,
    w: int,
    m: int,
    half: bool,
    perm: int,
    seed: int | None,
    dir: str | None,
):
    # Check if parameters are correct
    if n <= 0:
        raise ValueError("Matrix size must be a positive value")
    elif q <= 0:
        raise ValueError("Modulus q must be a positive value")
    elif w <= 0:
        raise ValueError("Weight w must be a positive value")
    elif m <= 0:
        raise ValueError("Number of samples m must be a positive value")
    elif dir is not None and not (os.path.exists(dir) and os.path.isdir(dir)):
        raise ValueError("Invalid directory path")

    # Instantiate random generator
    rng = np.random.default_rng(seed)

    # Generate LWE instances
    nlist = np.arange(n)
    isz = len(str(m - 1))
    instances = []
    for _ in range(m):
        A = rng.integers(low=0, high=q, size=(n, n))
        s = gen_ternary_vector(n, w, rng, half)
        e = gen_ternary_vector(n, w, rng, half)

        b = (A @ s - e) % q

        permutations = []
        if perm > 0:
            if half:
                qnt = [
                    (n + 1) // 2 - (w + 1) // 2,  # 0
                    (w // 2 + 1) // 2,  # -1
                    (w + 1) // 2 - (w // 2 + 1) // 2,  # 1
                ]

                # Add perm-1 incorrects
                cmb = itertools.combinations(nlist, (n + 1) // 2)
                while len(permutations) < perm - 1:
                    try:
                        P = np.array(next(cmb), dtype=np.int32)
                        if (
                            np.count_nonzero(s[P] == -1) != qnt[1]
                            or np.count_nonzero(s[P] == 1) != qnt[2]
                        ):
                            permutations.append(
                                np.concatenate((P, np.setdiff1d(nlist, P)))
                            )
                    except StopIteration:
                        break

                # Add correct one
                i, j = 0, 0
                P = np.zeros(shape=((n + 1) // 2,), dtype=np.int32)
                while not (qnt[0] == 0 and qnt[1] == 0 and qnt[2] == 0):
                    if s[i] == 0 and qnt[0] != 0:
                        P[j] = i
                        qnt[0] -= 1
                        j += 1
                    elif s[i] == -1 and qnt[1] != 0:
                        P[j] = i
                        qnt[1] -= 1
                        j += 1
                    elif s[i] == 1 and qnt[2] != 0:
                        P[j] = i
                        qnt[2] -= 1
                        j += 1

                    i += 1
            else:
                qnt = [
                    (n + 1) // 2 - (w + 1) // 2,  # 0
                    (w + 1) // 2,  # -1,1
                ]

                # Add perm-1 incorrects
                cmb = itertools.combinations(nlist, (n + 1) // 2)
                while len(permutations) < perm - 1:
                    try:
                        P = np.array(next(cmb), dtype=np.int32)
                        if np.count_nonzero(s[P]) != qnt[1]:
                            permutations.append(
                                np.concatenate((P, np.setdiff1d(nlist, P)))
                            )
                    except StopIteration:
                        break

                # Add correct one
                i, j = 0, 0
                P = np.zeros(shape=((n + 1) // 2,), dtype=np.int32)
                while not (qnt[0] == 0 and qnt[1] == 0):
                    if s[i] == 0 and qnt[0] != 0:
                        P[j] = i
                        qnt[0] -= 1
                        j += 1
                    elif s[i] != 0 and qnt[1] != 0:
                        P[j] = i
                        qnt[1] -= 1
                        j += 1

                    i += 1

            permutations.append(np.concatenate((P, np.setdiff1d(nlist, P))))

        instances.append(((A, b), (s, e), permutations))

    # Show samples
    if dir is None:
        print(f"{n} {q} {w} {m}\n")
        for i, ((A, b), (s, e), permutations) in enumerate(instances):
            print(f"=== Case {i} ===")
            print(f"- Public parameters:\n{A}\n{b}\n")
            print(f"- Private parameters:\n{e}\n{s}\n")
            print(f"- Permutations:\n{permutations}\n")
    else:
        for i, ((A, b), (s, e), permutations) in enumerate(instances):
            with open(dir + f"/{str(i).zfill(isz)}-public.txt", "w") as f:
                f.write(f"{n} {q} {w}\n\n")
                np.savetxt(f, A, fmt="%d")
                np.savetxt(f, b[None:], fmt="%d")

            with open(dir + f"/{str(i).zfill(isz)}-private.txt", "w") as f:
                np.savetxt(f, e[None:], fmt="%d")
                f.write("\n")
                np.savetxt(f, s[None:], fmt="%d")

            if perm:
                with open(dir + f"/{str(i).zfill(isz)}-permutations.txt", "w") as f:
                    f.write(f"{len(permutations)}\n\n")
                    for P in permutations:
                        np.savetxt(f, P, fmt="%d")
                        f.write("\n")


if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser(description="LWE instace generator")

    parser.add_argument("-n", type=int, required=True, help="Matrix size A length")
    parser.add_argument("-q", type=int, required=True, help="Modulus q")
    parser.add_argument("-w", type=int, required=True, help="Secret (s) weight")
    parser.add_argument(
        "-m", type=int, default=1, required=False, help="Number of samples"
    )
    parser.add_argument(
        "--half", action="store_true", help="If we want same quantity of -1 as +1"
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=0,
        help="Quantity of permutations to be generated (p-1 fails LWE and the last is the correct \\\
              one that solves it: for Odlyzko's attack)",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=None,
        required=False,
        help="Seed for random functions",
    )
    parser.add_argument(
        "-d",
        "--directory",
        default=None,
        required=False,
        help="Directory where to save LWE instances",
    )

    args = parser.parse_args()

    main(
        n=args.n,
        q=args.q,
        w=args.w,
        m=args.m,
        half=args.half,
        perm=args.permutations,
        seed=args.seed,
        dir=args.directory,
    )
