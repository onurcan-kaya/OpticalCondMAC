# Optical Conductivity of MAC

## Model

One pz orbital per atom, tight-binding model of [Cummings et al., Nano Lett. 19, 7418 (2019)](https://doi.org/10.1021/acs.nanolett.9b03112) without spin-orbit coupling.

Onsite energies (eV) and hopping parameters (eV) used in TB model

| | Hexagons only | Each ring smaller than 6 | Each ring larger than 6 |
|---|---|---|---|
| On-site energy | 0 eV | + 0.4988 eV | - 0.497 eV |
| Hopping, first neighbours | -2.414 eV | x 1.0005 | x 1.0414 |
| Hopping, second neighbours | -0.168 eV | x 0.96 | x 0.5905 |

The hoppings decay with the distance r (in Angstrom) between the atoms, as exp[-1.847 (r - 1.42)] for first neighbours and exp[-3.077 (r - 2.46)] for second neighbours. The cutoffs are 1.9 Angstrom and 2.7 Angstrom.

The calculations need [LSQUANT](https://github.com/SantiagoGimenezDC/lsquant-official) and Python with numpy, scipy, matplotlib and numba.

`AutoScript.sh` and `AutoScript_env.sh` run everything as PBS jobs for all films and seeds. The steps for one run are below, started in this folder.

```bash
linqt=/path/to/lsquant-official/build
run=2nd_nn_rings_length_25x25nm2-3c-q3-0-55_ndup14_seed0
```

Full workflow follows steps below:

## Optical conductivity

LSQUANT computes the velocity-velocity moments and the Bastin script turns them into the conductivity. `Optical/Conductivity.txt` has one row per photon energy and one column per chemical potential, in units of e^2/hbar. `analysis.py` averages the seeds and makes the plots.

```bash
$linqt/inline_compute-kpm-nonEqOp aGr gHx gHx 1024 state_0
mkdir Optical
python ../BastinOptical_aGr_Test-v2_CL.py NonEqOpgHx-gHxaGrKPM_M1024x1024_statestate_0.chebmom2D Optical 1024
cd ..
python analysis.py
```

## PDOS

`PDOS_states.py` splits the random phase state by onsite energy and LSQUANT computes the DOS of each part.

```bash
cd $run
mkdir PDOS
ln -s ../operators ../BOUNDS PDOS/
python ../PDOS_states.py operators/aGr.HAM.CSR PDOS 0
cd PDOS
for s in state_all state_m3 state_m2 state_m1 state_0 state_p1 state_p2 state_p3
do
	$linqt/inline_compute-kpm-spectralOp aGr 1 1024 $s
	$linqt/inline_spectralFunctionFromChebmom SpectralOp1aGrKPM_M1024_state$s.chebmom1D 0.0001
done
python ../../ReadPDOS_v1.py . 1024 .
cd ../..
```

## Morphology-PDOS link

`PDOS_states_env.py` splits the random phase state by the three rings of each atom (555 to 777) and LSQUANT computes the DOS of each part. `PlotPDOS_env.py` averages the seeds and plots the groups of each film in `PDOS_env_comparison`.

```bash
python PDOS_states_env.py $run 14 14 0
cd $run
for s in $(cut -d' ' -f1 env_info)
do
	$linqt/inline_compute-kpm-spectralOp aGr 1 1024 $s
	$linqt/inline_spectralFunctionFromChebmom SpectralOp1aGrKPM_M1024_state$s.chebmom1D 0.0001
done
mkdir -p PDOS_env/raw
mv env_info crystallites_info *state_env_* PDOS_env/raw/
cd ..
python PlotPDOS_env.py
```

## Joint Density of States

It is on the way

## Mean Square Displacement and Localisation Length

It is on the way
