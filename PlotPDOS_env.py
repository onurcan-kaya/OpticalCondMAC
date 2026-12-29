import os

import numpy as np
import matplotlib.pyplot as plt

q3_values=['0-55', '0-60', '0-65', '0-70', '0-75', '0-80', '0-84', '0-90']
groups=['555', '556', '557', '566', '567', '577', '666', '667', '677', '777']  #sizes of the three rings of an atom
n_seeds=10
M_dos=1024  #number of Chebyshev moments used for the DOS
folder_out='PDOS_env_comparison/'

def ReadDOS(folder, statename):
	return np.loadtxt(folder+f'meanSpectralOp1aGrKPM_M{M_dos}_state{statename}JACKSON.dat').T

os.makedirs(folder_out, exist_ok=True)

for q3 in q3_values:
	runs=[f'2nd_nn_rings_length_25x25nm2-3c-q3-{q3}_ndup14_seed{seed}/' for seed in range(n_seeds)]
	statenames, counts=np.loadtxt(runs[0]+'PDOS_env/raw/env_info', dtype=str).T
	rings=np.array([statename.split('_')[2] for statename in statenames])
	counts=counts.astype(int)

	#averages over the seeds
	energies, dos=np.mean([ReadDOS(run, f'state_{seed}') for seed, run in enumerate(runs)], axis=0)
	pdos=np.mean([[ReadDOS(run+'PDOS_env/raw/', statename)[1] for statename in statenames] for run in runs], axis=0)

	#DOS per atom of all atoms and of each group
	columns=[energies, dos/counts.sum()]
	labels=[]
	fig, ax=plt.subplots()
	ax.plot(energies, columns[1], 'k', label='all atoms')
	for i, group in enumerate(groups):
		members=rings==group
		if members.any():
			columns.append(pdos[members].sum(axis=0)/counts[members].sum())
			labels.append(f'{group} ({100*counts[members].sum()/counts.sum():.1f}%)')
			ax.plot(energies, columns[-1], color=f'C{i}', label=labels[-1])
	ax.set(xlim=(-9, 7), ylim=(0, None), xlabel='Energy (eV)', ylabel='DOS per atom (states/eV)', title='q3 = '+q3.replace('-', '.'))
	ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
	fig.savefig(folder_out+'PDOS_q3-'+q3+'.png', dpi=300, bbox_inches='tight')
	np.savetxt(folder_out+'PDOS_q3-'+q3+'.dat', np.transpose(columns), header='Energies (eV) | DOS per atom (states/eV) | DOS per atom (states/eV) of '+' | '.join(labels))
