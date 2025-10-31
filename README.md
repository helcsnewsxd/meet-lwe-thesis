# Meet-LWE implementation for ternary key space

> [!note]
> This repository contains the research project (undergraduate thesis) required
> to obtain the "Licenciado" degree in Computer Science at FAMAF - Universidad
> Nacional de Córdoba.
>
> All materials are in English, except for the official academic documents
> (the proposal and the thesis), which are in Spanish as required for submission.

## Auxiliar notes

- Check instances:

  ```sh
  ➜   python3 utils/gen_test_instances.py tests/check_instances/general --seed 426156122622990717980293229455 -n 3 4 5 6 7 8 9 10 11 12 -q 2048 4096 8383489 -w 0.3 0.5 -m 2 --permutations 2

  ➜   python3 utils/gen_test_instances.py tests/check_instances/half --seed 426156122622990717980293229455 -n 3 4 5 6 7 8 9 10 11 12 -q 2048 4096 8383489 -w 0.3 0.5 -m 2 --permutations 2 --half
  ```

- Metric instances:

  ```sh
  ➜   python3 utils/gen_test_instances.py tests/metric_instances/general --seed 426156122622990717980293229455 -n 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 -q 2048 4096 8383489 -w 0.3 0.5 -m 1 --permutations 2

  ➜   python3 utils/gen_test_instances.py tests/metric_instances/half --seed 426156122622990717980293229455 -n 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 -q 2048 4096 8383489 -w 0.3 0.5 -m 1 --permutations 2 --half
  ```
