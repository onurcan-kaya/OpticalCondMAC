#!/bin/bash
#PBS -N lsquant
#PBS -l nodes=1:ppn=64
#PBS -l naccesspolicy=SINGLEJOB -n
#PBS -l walltime=24:00:00
#PBS -A cnm84219
#PBS -j oe

set -eEo pipefail

work_dir="${PBS_O_WORKDIR:-$(pwd)}"
cd "$work_dir"

# INPUTS TO CHANGE

export OMP_NUM_THREADS=16

linqtbuild='/home/okaya/lsquant-official/build/'
self_script="${work_dir}/AutoScript.sh"
ham_script="${work_dir}/aGr_Ham_Topo-pz_2nn_CL_OK.py"

structure_dir='Structure_Gizem'
structure_prefix='25x25nm2-3c-q3'
q3_values=(0-55 0-60 0-65 0-70 0-75 0-80 0-84 0-90)
seed_values=(0 1 2 3 4 5 6 7 8 9)
ndup_values=(14)

model='2nd_nn'
use_ring_correction=true
use_length_correction=true

label='aGr'
Bounds=24
ConductivityOperatorName='gHx'
M_chebmoms=1024
M_optical=1024
broadening_resum=0.0001
OpticalOutput_address='Optical'
PDOSOutput_address='PDOS'
LDOS_energies=()

if [[ -z "${CASE_Q3:-}" ]]; then
    for q3 in "${q3_values[@]}"; do
        for ndup in "${ndup_values[@]}"; do
            for seed in "${seed_values[@]}"; do
                qsub -v CASE_Q3="$q3",CASE_NDUP="$ndup",CASE_SEED="$seed" "$self_script"
            done
        done
    done
    exit 0
fi

q3="$CASE_Q3"
n_dup="$CASE_NDUP"
rng_seed="$CASE_SEED"
structure_address="${structure_dir}/${structure_prefix}-${q3}.data"

# OUTPUT FOLDER NAME

if $use_ring_correction && $use_length_correction; then
    correction_tag='rings_length'
elif $use_ring_correction; then
    correction_tag='rings'
elif $use_length_correction; then
    correction_tag='length'
else
    correction_tag='uncorrected'
fi

LSQT_folder="${work_dir}/${model}_${correction_tag}_${structure_prefix}-${q3}_ndup${n_dup}_seed${rng_seed}"
mkdir -p "$LSQT_folder"

# AUXILIARY VARIABLES

M_dos=$M_chebmoms
M_conductivity=$M_chebmoms
broadening_dos=$broadening_resum
broadening_dc=$broadening_resum
statename="state_${rng_seed}"
Chebmom2Dname="NonEqOp${ConductivityOperatorName}-${ConductivityOperatorName}aGrKPM_M${M_conductivity}x${M_conductivity}_state${statename}.chebmom2D"

# RUN CALCULATIONS

# Build H, gHx, gHy, gHz in the LSQUANT folder.
start_time=$SECONDS
python "$ham_script" "$structure_address" "$LSQT_folder" "$n_dup" "$n_dup" 1 "$use_length_correction" "$use_ring_correction"
duration=$(( SECONDS - start_time ))
rm -- "$LSQT_folder/operators/${label}.gHy.CSR" "$LSQT_folder/operators/${label}.gHz.CSR"

# REPORT FILE SETUP AND FIRST ENTRY
report_file="$LSQT_folder/timing_report.txt"
printf 'Hamiltonian construction: %s s\n' "$duration" > "$report_file"

# DOS and Chebyshev moments
start_time=$SECONDS

(cd "$LSQT_folder" && python "$work_dir/WriteBounds.py" "$Bounds")
python "$work_dir/seed_state.py" "$LSQT_folder/operators/${label}.HAM.CSR" "$LSQT_folder" "$rng_seed"

(cd "$LSQT_folder" && "${linqtbuild}inline_compute-kpm-spectralOp" "$label" 1 "$M_dos" "$statename")
(cd "$LSQT_folder" && "${linqtbuild}inline_spectralFunctionFromChebmom" "SpectralOp1${label}KPM_M${M_dos}_state${statename}.chebmom1D" "$broadening_dos")
(cd "$LSQT_folder" && "${linqtbuild}inline_compute-kpm-nonEqOp" "$label" "$ConductivityOperatorName" "$ConductivityOperatorName" "$M_conductivity" "$statename")

duration=$(( SECONDS - start_time ))
printf 'Computation of DOS and Chebyshev moments: %s s\n' "$duration" >> "$report_file"

#Computation of the DC conductivity
# start_time=$SECONDS
# (cd "$LSQT_folder" && "${linqtbuild}inline_kuboBastinFromChebmom" "$Chebmom2Dname" "$broadening_dc")
# duration=$(( SECONDS - start_time ))
# printf 'DC conductivity: %s s\n' "$duration" >> "$report_file"

#Running the optical calculations
start_time=$SECONDS

mkdir -p "${LSQT_folder}/${OpticalOutput_address}"
(cd "$LSQT_folder" && python "$work_dir/BastinOptical_aGr_Test-v2_CL.py" "$Chebmom2Dname" "$OpticalOutput_address" "$M_optical")

duration=$(( SECONDS - start_time ))
printf 'Optical calculations: %s s\n' "$duration" >> "$report_file"

#PDOS
start_time=$SECONDS

PDOS_folder="${LSQT_folder}/${PDOSOutput_address}"
mkdir -p "$PDOS_folder"
ln -s ../operators "$PDOS_folder/operators"
ln -s ../BOUNDS "$PDOS_folder/BOUNDS"
python "$work_dir/PDOS_states.py" "$LSQT_folder/operators/${label}.HAM.CSR" "$PDOS_folder" "$rng_seed"

for pdos_state in state_all state_m3 state_m2 state_m1 state_0 state_p1 state_p2 state_p3; do
    (cd "$PDOS_folder" && "${linqtbuild}inline_compute-kpm-spectralOp" "$label" 1 "$M_dos" "$pdos_state")
    (cd "$PDOS_folder" && "${linqtbuild}inline_spectralFunctionFromChebmom" "SpectralOp1${label}KPM_M${M_dos}_state${pdos_state}.chebmom1D" "$broadening_dos")
done
python "$work_dir/ReadPDOS_v1.py" "$PDOS_folder" "$M_dos" "$PDOS_folder"

duration=$(( SECONDS - start_time ))
printf 'PDOS: %s s\n' "$duration" >> "$report_file"

#LDOS
#start_time=$SECONDS

#(cd "$LSQT_folder" && "${linqtbuild}inline_compute-kpm-LocalDOS" "$label" 1 "$M_dos" 1 "$statename")
#for energy in "${LDOS_energies[@]}"; do
#    (cd "$LSQT_folder" && "${linqtbuild}inline_localDensitiesFromChebmom" "LOCALSpectral1${label}KPM_M${M_dos}_state_1_${statename}.chebmomLocal.bin" "$broadening_dos" "$energy")
#done

#duration=$(( SECONDS - start_time ))
#printf 'LDOS: %s s\n' "$duration" >> "$report_file"

#Localisation using MSD
# MSD_num_times=
# MSD_max_time=
# MSD_energies=()
# start_time=$SECONDS
# (cd "$LSQT_folder" && "${linqtbuild}inline_compute-kpm-MeanSquareDisplacement" "$label" "$ConductivityOperatorName" "$M_conductivity" "$MSD_num_times" "$MSD_max_time" "$statename")
# for energy in "${MSD_energies[@]}"; do
#     (cd "$LSQT_folder" && "${linqtbuild}inline_timeCorrelationsFromChebmom" "Correlation${ConductivityOperatorName}${label}KPM_M${M_conductivity}_state${MSD_max_time}${statename}.chebmomTD" "$broadening_dc" "$energy")
# done
# duration=$(( SECONDS - start_time ))
# printf 'MSD: %s s\n' "$duration" >> "$report_file"

