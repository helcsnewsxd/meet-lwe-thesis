import os
import subprocess
import argparse
import numpy as np
import numpy.typing as npt
from tqdm import tqdm
from typing import Tuple


def get_LWE_values(
    file_prefix: str,
) -> Tuple[
    int,
    int,
    int,
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
]:
    """
    Read LWE instance (public and private) values from file.

    Parameters
    ----------
    file_prefix: str
        Input file prefix with LWE data

    Return
    ------
    (n, q, w, A, b, e, s): Tuple[int, int, int, npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]
        LWE public values

    Raises
    ------
    FileNotFoundError:
        If file doesn't exists
    IsADirectoryError:
        If file given isn't file but directory
    """
    # Read LWE public values from file
    file = file_prefix + "-public.txt"
    if not os.path.exists(file):
        raise FileNotFoundError(f"File {file} doesn't exists")
    elif not os.path.isfile(file):
        raise IsADirectoryError(f"Isn't a file: {file}")

    with open(file, "r") as f:
        n, q, w = [int(x) for x in f.readline().split(" ")]
        f.readline()
        A = np.loadtxt(f, dtype=int, max_rows=n)
        b = np.loadtxt(f, dtype=int, max_rows=n)

    # Read LWE private values from file
    file = file_prefix + "-private.txt"
    if not os.path.exists(file):
        raise FileNotFoundError(f"File {file} doesn't exists")
    elif not os.path.isfile(file):
        raise IsADirectoryError(f"Isn't a file: {file}")

    with open(file, "r") as f:
        e = np.loadtxt(f, dtype=int, max_rows=n)
        f.readline()
        s = np.loadtxt(f, dtype=int, max_rows=n)

    return (n, q, w, A, b, e, s)


def is_ternary(q: int, x: npt.NDArray[np.int32]) -> bool:
    """
    Check if given vector is ternary modulus q (-1, 0, 1 values)

    Parameters
    ----------
    q: int
        Modulus
    x: npt.NDArray[np.int32]
        Vector to check

    Return
    ------
    b: bool
        If x is ternary
    """
    for i in range(x.shape[0]):
        mval = x[i] % q
        if mval != 0 and mval != 1 and mval != q - 1:
            return False
    return True


def get_time() -> str:
    """
    Get 'time' binary path in the system

    Return
    ------
    time_bin: str
        'time' binary path

    Raises
    ------
    RuntimeError:
        If 'time' binary not found in the system
    """
    time_bin = subprocess.run(
        ["which", "time"], capture_output=True, text=True
    ).stdout.strip()

    if time_bin == "":
        raise RuntimeError("Not found 'time' binary in the system. Please install it.")

    return time_bin


def main(
    file: str,
    flags: str | None,
    permutations: bool,
    dir_root: str,
    file_output: str | None,
) -> None:
    if not (os.path.exists(file) and os.path.isfile(file)):
        raise ValueError("Invalid filepath")
    if not (os.path.exists(dir_root) and os.path.isdir(dir_root)):
        raise ValueError("Invalid dirpath")

    tests = []
    for dir in os.listdir(f"{dir_root}/"):
        cases = sorted({f.name.split("-")[0] for f in os.scandir(f"{dir_root}/{dir}/")})
        tests += [(int(dir.split("x")[0]), dir, c) for c in cases]
    tests = sorted(tests)

    to_review = []
    metric_file = open(f"{file_output}", "w") if file_output else None
    time_bin = get_time()
    with tqdm(total=len(tests), desc="Metric instances", unit="LWE instance") as pbar:
        correct, wrong, without = 0, 0, 0
        for _, d, c in tests:
            try:
                n, q, w, A, b, e, s = get_LWE_values(f"{dir_root}/{d}/{c}")

                res = subprocess.run(
                    [
                        time_bin,
                        "python3",
                        file,
                        f"{dir_root}/{d}/{c}-public.txt",
                    ]
                    + (flags.split(" ") if flags else [])
                    + (
                        ["--permutations", f"{dir_root}/{d}/{c}-permutations.txt"]
                        if permutations
                        else []
                    )
                    + (["--log", "INFO"] if metric_file else []),
                    capture_output=True,
                    start_new_session=True,
                    text=True,
                    check=False,
                )

                stdout, stderr = res.stdout, res.stderr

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
                            metric_file.write(f"=== Case {d} | {c} ===\n")
                            metric_file.write(
                                "".join(
                                    [
                                        line.split(" -> ")[1] + "\n"
                                        for line in stderr.splitlines()
                                        if "DATA" in line
                                    ]
                                )
                            )
                            metric_file.write(
                                f"{''.join(line + '\n' for line in stderr.splitlines()[-2:])}\n"
                            )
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
                print("Ctrl+C detected - Force termination")
                raise
            except IndexError:
                print(f"[IndexError] Case {d}/{c}")
                to_review.append(f"{d} {c}")
                without += 1
                pbar.update(1)

    print(
        f"Test summary:\n\tcorrect = {correct}\n\twrong = {wrong}\n\twithout = {without}"
    )
    if len(to_review) > 0:
        print(f"To Review: {to_review}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check if LWE attack is correct.")
    parser.add_argument("filepath", help="Code with LWE MitM attack")
    parser.add_argument("--flags", default=None, type=str, help="Flags for attack code")
    parser.add_argument(
        "--permutations",
        action="store_true",
        help="Added flag with permutations for Odlyzko's attack",
    )
    parser.add_argument("dirpath", help="Directory with LWE test instances")
    parser.add_argument(
        "--metrics", default=None, type=str, help="Save metrics data in this file"
    )
    args = parser.parse_args()

    main(args.filepath, args.flags, args.permutations, args.dirpath, args.metrics)
