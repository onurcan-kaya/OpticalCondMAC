import os
import sys

import numpy as np
from scipy import integrate

run=sys.argv[1]+'/'  #run folder

energies, dos=np.loadtxt(run+'analysis/DOS.dat').T
Efermi=float(np.loadtxt(run+'analysis/Efermi.dat'))
omegas, sigma=np.loadtxt(run+'analysis/CondFixedMu.dat').T
dos=dos/integrate.trapezoid(dos, energies)  #states per eV and atom

#JDOS/omega is the mean of DOS(E)*DOS(E+omega) for E from Efermi-omega to Efermi
ratio=np.zeros(omegas.size)
for i, omega in enumerate(omegas):
	E=np.linspace(Efermi-omega, Efermi, 1000)
	ratio[i]=np.mean(np.interp(E, energies, dos)*np.interp(E+omega, energies, dos))

os.makedirs(run+'JDOS', exist_ok=True)
np.savetxt(run+'JDOS/JDOS.dat', np.transpose([omegas, omegas*ratio, ratio, sigma]), header='Photon energy (eV) | JDOS (1/eV/atom^2) | JDOS/photon energy (1/eV^2/atom^2) | Re[sigma(mu = E_F, omega)]')
