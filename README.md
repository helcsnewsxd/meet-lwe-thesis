# Meet-LWE implementation for ternary key space

> [!note] This repository contains the research project (undergraduate thesis)
> required to obtain the "Licenciado" degree in Computer Science at FAMAF -
> Universidad Nacional de Córdoba.
>
> All materials are in English, except for the official academic documents (the
> proposal and the thesis), which are in Spanish as required for submission.

## Resources

All experiments were executed on the following machines:

- durga (FAMAF):
  - CPU: Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz
    - 2 sockets, 14 cores per socket, 2 threads per core (56 available threads)
  - RAM: 251Gi
  - DISK: 1.7T
  - SO: Linux durga 6.12.48+deb13-amd64 #1 SMP PREEMPT_DYNAMIC Debian 6.12.48-1
    (2025-09-20) x86_64 GNU/Linux
- [Serafín (CCAD - UNC)](https://supercomputo.unc.edu.ar/equipamiento/cluster-serafin/),
  that is a cluster for High Performance Computing conformed by 60 nodes with
  following specifications (example with rome07 node):
  - CPU: AMD EPYC 7532 32-Core Processor
    - 2 sockets, 32 cores per socket, 1 thread per core (64 available threads)
  - RAM: 251Gi
  - DISK: 1.8T
  - SO: Linux rome07.rome.ccad.unc.edu.ar 4.18.0-553.40.1.el8_10.x86_64 #1 SMP
    Thu Feb 13 13:28:49 UTC 2025 x86_64 x86_64 x86_64 GNU/Linux

Also, Python version used was 3.13.7

## Utils

### LWE instance generation

To generate LWE instances, we use the script
[instance_generator.py](./utils/instance_generator.py), executed as follows:

```sh
python3 utils/instance_generator.py instances/unbalanced -n {2..50} \
  -wr 0.{1..9} -q 2048 4096 8383489 --qnt_combinations 1 1 \
  --qnt_instances 1 --seed 426156122622990717980293229455

python3 utils/instance_generator.py instances/balanced -n {2..50} \
  -wr 0.{1..9} -q 2048 4096 8383489 --qnt_combinations 1 1 \
  --qnt_instances 1 --seed 426156122622990717980293229455 --balanced
```

### LWE metric execution

To execute LWE instances to get runtime and memory usage metrics, we use the
script [metric_execute.sh](./utils/metric_execute.sh), executed in Serafin (with
SLURM) as follows:

```sh
sbatch utils/metric_execute.sh odlyzko balanced serafin 1

sbatch utils/metric_execute.sh odlyzko unbalanced serafin 1
```

It will create the output files in the `results/odlyzko/` folder.

## Odlyzko's MitM attack

### Considerations

For this algorithm, we'll consider the following:

- Each LWE instance is randomly generated from a tuple (n, q, w, is_balanced)
  where:
  - n is the dimension of the secret key and also of matrix A (it's square).
    - We assume n is a 64-bit integer.
  - q is the modulus.
    - We assume this is a 32-bit integer.
  - w is the Hamming weight of the secret key.
  - is_balanced indicates if the secret key is balanced (i.e., equal number of
    +1 and -1). However, since n isn't always even, we consider
    $\left\lfloor\frac{n}{2}\right\rfloor$ quantity of $-1$ and
    $\left\lceil\frac{n}{2}\right\rceil$ quantity of $+1$.

  Notice this implementation specifically targets ternary keys. However, it's
  easier to adapt to another values modifying the half-vector generation
  function.

- Since our focus is runtime and memory usage analysis, we'll execute this
  script with an specific permutation (one wrong to get all correct runtimes for
  each step, and one well to test correctness).
  - However, it can break an instance without specifying a permutation, trying
    sequentially some of them (expected polynomial quantity). So, isn't
    necessary to provide this since it depends on randomness (to secure getting
    a correct permutation in quantity of tries similar to expected value).
- Implementation will use all possible CPUs for parallelization. We expect to
  avoid specific cores to avoid hyperthreading issues and get more consistent
  results.
- Metric calculation will be done with
  $n \in [2, 51), w_r \in \{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9\}$,
  $q \in \{2048, 4096, 8383489\}$, and correctness testing with $n \leq 12$

### Optimizations

- Ternary vector memory usage and runtime:
  - Instead of generating all possible half-vectors and storing them in memory,
    we generate them on-the-fly using a counter that represents the current
    half-vector in lexicographical order. This reduces memory usage
    significantly, especially for larger dimensions.
    - For balanced ternary vectors, to iterate binary vectors of specific
      weight, we use Gosper's hack. See following references:
      [1](https://graphics.stanford.edu/~seander/bithacks.html#NextBitPermutation),
      [2](https://read.seas.harvard.edu/~kohler/class/cs207-s12/lec12.html).
    - To allow full CPU utilization, we distribute the generated on-the-fly
      half-vectors into different CPUs by assigning each CPU a specific range of
      the counter. This way, each CPU can independently generate and process its
      assigned half-vectors without contention.
  - Also, we use a compact representation for ternary vectors, storing each one
    using 2 integers representing one the negative positions and the other the
    positive ones.
- L1 list dictionary:
  - Instead of having one dictionary and merging all sub-dictionaries from each
    CPU, we have a distributed data-structure where each CPU has its own
    dictionary and, therefore, we can avoid the merging step getting a
    constant-time factor in queries.
    - L1 building is better but L2 querying is worse, since we have to query all
      dictionaries.
