import os

import numpy as np
import matplotlib.pyplot as plt

q3_values=['0-55', '0-60', '0-65', '0-70', '0-75', '0-80', '0-84', '0-90']
n_seeds=10
folder_out='JDOS_comparison/'

os.makedirs(folder_out, exist_ok=True)

for q3 in q3_values:
	#average over the seeds
	runs=[f'2nd_nn_rings_length_25x25nm2-3c-q3-{q3}_ndup14_seed{seed}/' for seed in range(n_seeds)]
	average=np.mean([np.loadtxt(run+'JDOS/JDOS.dat') for run in runs], axis=0)
	np.savetxt(folder_out+'JDOS_q3-'+q3+'.dat', average, header='Photon energy (eV) | JDOS (1/eV/atom^2) | JDOS/photon energy (1/eV^2/atom^2) | Re[sigma(mu = E_F, omega)]')

	omegas, jdos, ratio, sigma=average.T
	fig, ax=plt.subplots()
	ax.plot(omegas, ratio, 'C0')
	ax.set(xlim=(0, None), ylim=(0, None), xlabel='Photon energy (eV)', title='q3 = '+q3.replace('-', '.'))
	ax.set_ylabel('JDOS / photon energy (eV$^{-2}$ atom$^{-2}$)', color='C0')
	ax_sigma=ax.twinx()
	ax_sigma.plot(omegas, sigma, 'C1')
	ax_sigma.set_ylim(0, None)
	ax_sigma.set_ylabel(r'Re$[\sigma(\mu=E_{F}, \omega)]$', color='C1')
	fig.savefig(folder_out+'JDOS_q3-'+q3+'.png', dpi=300, bbox_inches='tight')
