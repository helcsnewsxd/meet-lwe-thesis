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
