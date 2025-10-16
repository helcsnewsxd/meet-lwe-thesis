import os
import argparse
import itertools
import logging as log
from sample_lwe import main as sample


def main(dir: str):
    if not (os.path.exists(dir) and os.path.isdir(dir)):
        raise ValueError("Invalid dirpath")

    seed = 426156122622990717980293229455

    m = 100
    q = [2048, 4096, 4591, 4621, 5167]
    n = range(4, 21, 2)

    for ni, qi in list(itertools.product(n, q)):
        for wi in [ni // 2, ni // 3]:
            log.info(f"Generating instance for {ni} x {qi} x {wi} with {m} samples")
            folder = f"{dir}/{ni}x{qi}x{wi}"
            os.makedirs(folder)
            sample(ni, qi, wi, m, seed, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test instaces generator")
    parser.add_argument("dirpath", help="Test directory where to put test instances")
    args = parser.parse_args()

    log.basicConfig(
        level=log.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    main(dir=args.dirpath)
