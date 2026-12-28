Compares five changes of tract, each alone, with their common base (`dc4ec38`).

    bash run.sh            # everything: install, build, check, 20 rounds of measures, results.tar.gz
    bash run.sh measure 40 # more rounds

Needs Ubuntu 24.04, sudo for the packages, 16 GB of memory, 10 GB of disk, and a machine that does nothing else.
On 4 vCPU: 15 minutes to build, 1 minute to check, 2 minutes 20 for each round; more with more cores, as 8 and 16 threads are then tried too.

`results/report.md` has the tables, `results/raw.json` every round, `results/machine.txt` the machine.
Each round runs the versions in random order. A change is the median over rounds of its ratio to the base of the
same round, with its 95% interval. `control` is a second copy of the base: read a change against it.
Below ten rounds the intervals mean nothing.

`amx` and `vnni` are the same machine with and without AMX (`TRACT_CPU_ISA`); `native` is what tract picks for f32.
One logical cpu is used for each physical core, as far as the machine tells them apart.
