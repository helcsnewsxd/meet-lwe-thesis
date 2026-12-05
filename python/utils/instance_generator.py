import os
import logging
import argparse
import itertools
import numpy as np
from typing import List, Tuple

from lwe import lwe


def main(
    dir: str,
    n_list: List[int],
    wr_list: List[float],
    q_list: List[np.int32],
    is_balanced: bool,
    qnt_combinations: Tuple[int, int],
    qnt_instances: int,
    rng: np.random.Generator,
) -> None:
    if not (os.path.exists(dir) and os.path.isdir(dir)):
        raise NotADirectoryError(f"Invalid directory {dir}")
    if any([not (0 <= wr <= 1) for wr in wr_list]):
        raise ValueError("Invalid weigths (not into [0, 1] range)")

    n_digits = len(str(max(n_list)))
    t_digits = len(str(qnt_instances - 1))
    for n, wr, q in list(itertools.product(n_list, wr_list, q_list)):
        instance_dir = f"{dir}/{str(n).zfill(n_digits)}x{wr}x{q}/"
        os.makedirs(instance_dir, exist_ok=True)

        for t in range(qnt_instances):
            w = int(wr * n)
            public_data, private_data, permutation_data = lwe.get_random(
                n, w, q, rng, is_balanced, qnt_combinations
            )

            if permutation_data[0].shape[0] > 0:
                permutations = np.concatenate(
                    (permutation_data[0], permutation_data[1])
                )
                permutations_meetlwe = np.concatenate(
                    (permutation_data[0], permutation_data[2])
                )
            else:
                permutations = permutation_data[1]
                permutations_meetlwe = permutation_data[2]

            lwe.write(
                (f"{instance_dir}/{str(t).zfill(t_digits)}-public.txt", public_data),
                (f"{instance_dir}/{str(t).zfill(t_digits)}-private.txt", private_data),
                (
                    f"{instance_dir}/{str(t).zfill(t_digits)}-permutation.txt",
                    permutations,
                ),
                (
                    f"{instance_dir}/{str(t).zfill(t_digits)}-permutation-meetlwe.txt",
                    permutations_meetlwe,
                ),
            )

        logging.info(
            f"Generated {qnt_instances} instances for n={n}, wr={wr},"
            f"q={q} in {instance_dir}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LWE Instance Generator")

    parser.add_argument("dir", type=str, help="Output directory for instances")
    parser.add_argument(
        "-n", type=int, nargs="+", required=True, help="List of n values"
    )
    parser.add_argument(
        "-wr", type=float, nargs="+", required=True, help="List of weight ratios"
    )
    parser.add_argument(
        "-q", type=np.int32, nargs="+", required=True, help="List of q values"
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Balanced secret (same number of +1 and -1)",
    )
    parser.add_argument(
        "--qnt_combinations",
        type=int,
        nargs=2,
        default=(0, 0),
        help="Quantity of permutations (bad, good)",
    )
    parser.add_argument(
        "--qnt_instances",
        type=int,
        default=1,
        help="Number of instances per parameter set",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for instance generation"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    main(
        args.dir,
        args.n,
        args.wr,
        args.q,
        args.balanced,
        args.qnt_combinations,
        args.qnt_instances,
        np.random.default_rng(args.seed),
    )
