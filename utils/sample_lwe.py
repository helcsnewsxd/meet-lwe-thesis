import os
import argparse
import numpy as np
import numpy.typing as npt


def gen_ternary_vector(
    n: int, w: int, rng: np.random.Generator
) -> npt.NDArray[np.int32]:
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

    Returns
    -------
    v: npt.NDArray[np.int32]
        Random ternary vector of size n and weight w
    """
    # Choose w non-zero positions and
    # then generate binary vector to know sign
    pos = rng.choice(range(n), size=w, replace=False)
    sign = rng.integers(low=0, high=2, size=w)

    v = [0] * n
    for i in range(w):
        v[pos[i]] = -1 if sign[i] else 1

    return np.array(v, dtype=np.int32)


def main(n: int, q: int, w: int, m: int, seed: int | None, dir: str | None):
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
    isz = len(str(m - 1))
    instances = []
    for _ in range(m):
        A = rng.integers(low=0, high=q, size=(n, n))
        s = gen_ternary_vector(n, w, rng)
        e = gen_ternary_vector(n, w, rng)

        b = (A @ s - e) % q
        instances.append(((A, b), (s, e)))

    # Show samples
    if dir is None:
        print(f"{n} {q} {w} {m}\n")
        for i, ((A, b), (s, e)) in enumerate(instances):
            print(f"=== Case {i} ===")
            print(f"- Public parameters:\n{A}\n{b}\n")
            print(f"- Private parameters:\n{s}\n{e}")
    else:
        for i, ((A, b), (s, e)) in enumerate(instances):
            with open(dir + f"/{str(i).zfill(isz)}-public.txt", "w") as f:
                f.write(f"{n} {q} {w}\n\n")
                np.savetxt(f, A, fmt="%d")
                np.savetxt(f, b[None:], fmt="%d")

            with open(dir + f"/{str(i).zfill(isz)}-private.txt", "w") as f:
                np.savetxt(f, e[None:], fmt="%d")
                f.write("\n")
                np.savetxt(f, s[None:], fmt="%d")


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

    main(n=args.n, q=args.q, w=args.w, m=args.m, seed=args.seed, dir=args.directory)
