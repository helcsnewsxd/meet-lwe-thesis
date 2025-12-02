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

## Odlyzko's MitM attack considerations

For this algorithm, we'll consider the following:

- Each LWE instance is randomly generated from a tuple (n, q, w, is_balanced)
  where:
  - n is the dimension of the secret key and also of matrix A (it's square).
  - q is the modulus.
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
  $n \in [1, 44), w_r \in \{0.1, 0.3, 0.5, 0.7, 0.9\}, q \in \{2048, 8383489\}$,
  and correctness testing with $n \leq 12$
