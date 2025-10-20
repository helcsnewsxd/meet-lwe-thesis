import os
import subprocess
import argparse
import numpy as np
import numpy.typing as npt
from tqdm import tqdm
from typing import Tuple


def get_LWE_values(
    file_prefix: str,
) -> Tuple[int, int, int, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    # Read LWE public values from file
    with open(f"{file_prefix}-public.txt", "r") as f:
        n, q, w = [int(x) for x in f.readline().split(" ")]
        f.readline()
        A = np.loadtxt(f, dtype=int, max_rows=n)
        b = np.loadtxt(f, dtype=int, max_rows=n)

    with open(f"{file_prefix}-private.txt", "r") as f:
        e = np.loadtxt(f, dtype=int, max_rows=n)
        f.readline()
        s = np.loadtxt(f, dtype=int, max_rows=n)

    return (n, q, w, A, b, e, s)


def is_ternary(q: int, x: npt.NDArray) -> bool:
    mod = x % q
    return bool(np.all((mod == 0) | (mod == 1) | (mod == q - 1)))


def main(file: str, flags: str | None, dir_root: str, file_output: str | None) -> None:
    if not (os.path.exists(file) and os.path.isfile(file)):
        raise ValueError("Invalid filepath")
    if not (os.path.exists(dir_root) and os.path.isdir(dir_root)):
        raise ValueError("Invalid dirpath")
    if file_output and not (
        os.path.exists(file_output) and os.path.isfile(file_output)
    ):
        raise ValueError("Invalid diroutput (for metrics)")

    tests = []
    for dir in os.listdir(f"{dir_root}/"):
        cases = sorted({f.name.split("-")[0] for f in os.scandir(f"{dir_root}/{dir}/")})
        tests += [(int(dir.split("x")[0]), dir, c) for c in cases]
    tests = sorted(tests)

    to_review = []
    metric_file = open(f"{file_output}", "w") if file_output else None
    with tqdm(total=len(tests), desc="Metric instances", unit="LWE instance") as pbar:
        correct, wrong, without = 0, 0, 0
        for _, d, c in tests:
            n, q, w, A, b, e, s = get_LWE_values(f"{dir_root}/{d}/{c}")

            proc = subprocess.Popen(
                [
                    "/usr/bin/time" if file_output else "",
                    "python3",
                    file,
                    f"{dir_root}/{d}/{c}-public.txt",
                ]
                + (flags.split(" ") if flags else []),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            try:
                stdout, stderr = proc.communicate()
                print(stdout, stderr)
                if stdout.find("Lost.") != -1:
                    to_review.append(f"{d} {c}")
                    without += 1
                else:
                    my_s = np.fromstring(
                        stdout.split("[")[1].split("]")[0], dtype=int, sep=" "
                    )
                    if not is_ternary(q, (A @ my_s - b) % q):
                        raise RuntimeError(
                            f"Error found for {d}/{c} case -> {(A @ my_s - b) % q} isn't ternary"
                        )

                    if np.array_equal(my_s, s):
                        if metric_file:
                            metric_file.write(f"{d}/{c} case\n{stderr}\n")
                        correct += 1
                    else:
                        to_review.append(f"{d} {c}")
                        wrong += 1

                pbar.update(1)
                pbar.set_postfix(
                    {"(C, WR, WT)": (correct, wrong, without)},
                    refresh=False,
                )
            except KeyboardInterrupt:
                print("Ctrl+C detected - Killing child processes")
                proc.kill()
                exit(0)

    print(
        f"Test summary:\n\tcorrect = {correct}\n\twrong = {wrong}\n\twithout = {without}"
    )
    if len(to_review) > 0:
        print(f"To Review: {to_review}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check if LWE attack is correct.")
    parser.add_argument("filepath", help="Code with LWE MitM attack")
    parser.add_argument("--flags", default=None, type=str, help="Flags for attack code")
    parser.add_argument("dirpath", help="Directory with LWE test instances")
    parser.add_argument(
        "--metrics", default=None, type=str, help="Save metrics data in this file"
    )
    args = parser.parse_args()

    main(args.filepath, args.flags, args.dirpath, args.metrics)
