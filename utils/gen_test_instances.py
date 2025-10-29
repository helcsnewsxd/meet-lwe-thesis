import os
import argparse
import itertools
import logging as log
from typing import List
from sample_lwe import main as sample


def main(
    n: List[int],
    q: List[int],
    w: List[float],
    m: int,
    half: bool,
    perm: int,
    seed: int | None,
    dir: str,
):
    if not (os.path.exists(dir) and os.path.isdir(dir)):
        raise ValueError("Invalid dirpath")
    if any([not (0 <= wi <= 1) for wi in w]):
        raise ValueError("Invalid weigths (not into [0,1] range)")

    for ni, qi in list(itertools.product(n, q)):
        for wi in w:
            wi_abs = int(ni * wi)
            if wi_abs == 0:
                continue
            log.info(
                f"Generating {'half' if half else 'general'} instance for {ni} x {qi} x {wi_abs} with {m} samples and {perm} permutations"
            )
            folder = f"{dir}/{ni}x{qi}x{wi_abs}"
            os.makedirs(folder)
            sample(ni, qi, wi_abs, m, half, perm, seed, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test instaces generator")
    parser.add_argument("dirpath", help="Test directory where to put test instances")
    parser.add_argument(
        "-n", nargs="+", type=int, required=True, help="Matrix sizes (list)"
    )
    parser.add_argument(
        "-q", nargs="+", type=int, required=True, help="LWE modulus (list)"
    )
    parser.add_argument(
        "-w", nargs="+", type=float, required=True, help="Secret weigths (relative)"
    )
    parser.add_argument(
        "-m",
        type=int,
        required=True,
        help="Quantity of samples to generate in each case",
    )
    parser.add_argument(
        "--half", action="store_true", help="If we want same quantity of -1 as +1"
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=0,
        help="Quantity of permutations to be generated that fails LWE and also the correct \\\
              one that solves it (for Odlyzko's attack)",
    )
    parser.add_argument("--seed", default=None, type=int, help="Seed")
    args = parser.parse_args()

    log.basicConfig(
        level=log.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    main(
        n=args.n,
        q=args.q,
        w=args.w,
        m=args.m,
        half=args.half,
        perm=args.permutations,
        seed=args.seed,
        dir=args.dirpath,
    )
