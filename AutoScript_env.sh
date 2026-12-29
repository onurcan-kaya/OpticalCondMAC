#!/bin/bash
#PBS -N pdos_env
#PBS -l nodes=1:ppn=16
#PBS -l walltime=24:00:00
#PBS -A cnm84219
#PBS -j oe

cd ${PBS_O_WORKDIR:-$PWD}

#INPUTS
linqtbuild='/home/okaya/lsquant-official/build/'  #linqt build folder

n_dup=14  #number of duplications of the unit cell along x and y
folders="2nd_nn_rings_length_*_ndup"$n_dup"_seed*"  #LSQUANT calculation folders for which the PDOS will be calculated
label='aGr'  #label of the LSQUANT calculation (here imposed by the Hamiltonian + Operators builder)

M_dos=1024  #number of Chebyshev moments used for the DOS
broadening_dos=0.0001  #very small value, so that LSQUANT sums all the moments


#SUBMISSION: one job per calculation folder
if [ -z "$LSQT_folder" ]
then
	for folder in $folders
	do
		qsub -v LSQT_folder=$folder AutoScript_env.sh
	done
	exit
fi


#RUNNING THE CALCULATIONS (inside each job)
export OMP_NUM_THREADS=$PBS_NUM_PPN

rng_seed=${LSQT_folder##*_seed}  #seed of the random phase state, read from the folder name

#states of the groups of atoms
python PDOS_states_env.py $LSQT_folder $n_dup $n_dup $rng_seed

#PDOS of each group
for statename in $(cut -d' ' -f1 $LSQT_folder/env_info)
do
	(cd $LSQT_folder && $linqtbuild'inline_compute-kpm-spectralOp' $label 1 $M_dos $statename)
	(cd $LSQT_folder && $linqtbuild'inline_spectralFunctionFromChebmom' 'SpectralOp1'$label'KPM_M'$M_dos'_state'$statename'.chebmom1D' $broadening_dos)
done

#data file and figure
python ReadPDOS_env.py $LSQT_folder $M_dos $rng_seed
