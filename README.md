# GP Potential

A parallel genetic-programming framework for discovering interatomic potentials using symbolic regression from Density Functional Theory (DFT) data.

## Overview

This project applies symbolic regression in order to discover an analytic potential from reference DFT data. The goal is to evolve some EAM-like potentials to accurately model the W-Mo alloy.

The implementation combines:

- Genetic programming with symbolic regression for potential discovery.
- MPI-based parallel evolution across multiple worker processes.
- Island-model migration to maintain diversity.
- OpenMP implementation for faster fitness calculation.
- Hall of Fame tracking for the best performing individuals.
- Training data parsed from extented xyz files.

## Requirements

The project requires the following tools and libraries:

- CMake 3.10 or newer.
- C++17 compiler.
- MPI implementation.
- OpenMP implementation.

## Clone

```bash
git clone https://github.com/SokratisPas/gp-potential.git
```

## Build

From the project root, configure and build the executable as follows:

```bash
cmake -S . -B build
cmake --build build
```

## Run

Go to `runs/` directory, make a new directory for your run.
Add to your directory an `output/` directory and an `input.txt` like the `example-run/`.

Run the executable from the project root with MPI and OpenMP:

```bash
OMP_NUM_THREADS=YOUR_N_THREADS mpirun -np YOUR_N_PROCESSES ./build/gp-potential --input runs/example-run/input.txt
```

Use the help flag to see any available command-line options:

```bash
./build/gp-potential --help
```

## Input configuration

| Parameter | Description |
| --- | --- |
| pop_size | population size of each island |
| gens | number of generations each population evolves |
| energyLossWeight | weight of the energy loss |
| forceLossWeight | weight of the force loss |
| initial_ind_max_depth | initial depth of each individual |
| tournament_size | size of tournament selection |
| tournSelProbability | probability of selecting each individual in tournament selection |
| mutation_prob | probability for mutation (crossover probability = 1 - mutation probability) |
| const_min | minimum size for constants |
| const_max | maximum size for constatns |
| ndata_sample | number of snapshots to sample for fitness evaluation, (`int` or `ALL` to use all data) |
| last_n_data | number of final snapshots to use for training, (`int` or `ALL` to use all data) |
| cutoffIn | inner cutoff radius |
| cutoffOut | outer cutoff radius |
| n_local_inds | number of individuals each island send to HoF |
| ngens_to_send_inds | number of generations to send individuals to HoF |
| ngens_to_migration | number of generations to perform migration |
| n_migrants | number of individuals each island sends to the next island during migration |
| NgensToUpd_LHOF | generations to add the current best unique individuals to local HOF |
| data_path | path to the training data |
| output_dir | output directory |

## References
This approach is inspired from :
*Hernandez, A., Balasubramanian, A., Yuan, F. et al. Fast, accurate, and transferable many-body interatomic potentials by symbolic regression. npj Comput Mater 5, 112 (2019). https://doi.org/10.1038/s41524-019-0249-1*
