import os
import sys
import argparse
import subprocess
import numpy as np
from tqdm import tqdm

path = os.path.join(os.path.dirname(__file__), "..", "src", "python")
sys.path.append(path)
import lwe  # noqa: E402


def get_time() -> str:
    time_bin = subprocess.run(
        ["which", "time"], capture_output=True, text=True
    ).stdout.strip()
    if time_bin == "":
        raise RuntimeError("Not found 'time' binary in the system. Please install it.")
    return time_bin


def main(
    algorithm_path: str,
    flags: str | None,
    has_permutations: bool,
    dir: str,
    metric_file: str | None,
):
    if not (os.path.exists(algorithm_path) and os.path.isfile(algorithm_path)):
        raise ValueError(
            f"Algorithm path '{algorithm_path}' does not exist or is not a file"
        )
    elif not (os.path.exists(dir) and os.path.isdir(dir)):
        raise ValueError(f"Directory '{dir}' does not exist or is not a directory")

    # Gather test cases
    tests = []
    for dir_case in os.listdir(dir):
        dir_path = os.path.join(dir, dir_case)
        if not os.path.isdir(dir_path):
            continue

        cases = sorted({file.name.split("-")[0] for file in os.scandir(dir_path)})
        tests += [(int(dir_case.split("x")[0]), dir_case, c) for c in cases]
    tests = sorted(tests)

    # Run tests
    fout = open(metric_file, "w") if metric_file is not None else None
    time_bin = get_time()
    with tqdm(total=len(tests), desc="Metric instances", unit="LWE instance") as pbar:
        correct, wrong, without = 0, 0, 0
        for _, d, c in tests:
            try:
                # Get LWE data
                public_file = f"{dir}/{d}/{c}-public.txt"
                private_file = f"{dir}/{d}/{c}-private.txt"
                permutation_file = f"{dir}/{d}/{c}-permutation.txt"

                public_data, private_data, _ = lwe.read(public_file, private_file, None)
                if private_data is None:
                    raise ValueError("Private data is None")
                _, _, q, A, b = public_data
                _, s = private_data

                # Run algorithm
                res = subprocess.run(
                    [
                        time_bin,
                        "python3",
                        algorithm_path,
                        public_file,
                    ]
                    + (flags.split(" ") if flags is not None else [])
                    + (
                        ["--permutation_path", permutation_file]
                        if has_permutations
                        else []
                    ),
                    capture_output=True,
                    start_new_session=True,
                    text=True,
                    check=True,
                )

                # Parse output
                stdout, stderr = res.stdout, res.stderr

                if stdout.find("Failed") != -1:
                    without += 1
                else:
                    my_s = np.fromstring(
                        stdout.split("[")[1].split("]")[0], dtype=np.int8, sep=" "
                    )
                    if not lwe.is_valid_secret(A, b, my_s, q):
                        raise RuntimeError(
                            f"Error found for {d}/{c} case: error not ternary"
                        )
                    elif np.array_equal(my_s, s):
                        if fout is not None:
                            fout.write(f"=== Case {d} | {c} ===\n")
                            fout.write(
                                "".join(
                                    [
                                        line.split(" -> ")[1] + "\n"
                                        for line in stderr.splitlines()
                                        if "DATA" in line
                                    ]
                                )
                            )
                            fout.write(
                                f"{''.join(line + '\n' for line in stderr.splitlines()[-2:])}\n"
                            )

                            fout.flush()
                            os.fsync(fout.fileno())

                        correct += 1
                    else:
                        wrong += 1

                    pbar.update(1)
                    pbar.set_postfix(
                        {"(C, WR, WT)": (correct, wrong, without)}, refresh=False
                    )

            except KeyboardInterrupt:
                print("Ctrl+C detected. Exiting...")
                raise
            except IndexError:
                print(f"[IndexError] Case {d}/{c} skipped")
                without += 1
                pbar.update(1)

    print(
        f"Test summary:\n\tcorrect = {correct}\n\twrong = {wrong}\n\twithout = {without}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LWE Metric Tool")

    parser.add_argument(
        "algorithm_path", type=str, help="Path to the LWE algorithm script"
    )
    parser.add_argument("dir", type=str, help="Directory containing LWE test cases")
    parser.add_argument(
        "--flags",
        type=str,
        default=None,
        help="Additional flags to pass to the LWE algorithm",
    )
    parser.add_argument(
        "--has_permutations",
        action="store_true",
        help="Indicates if the algorithm uses permutation files",
    )
    parser.add_argument(
        "--metric_file",
        type=str,
        default=None,
        help="File to save detailed metric results",
    )

    args = parser.parse_args()
    main(
        args.algorithm_path,
        args.flags,
        args.has_permutations,
        args.dir,
        args.metric_file,
    )
