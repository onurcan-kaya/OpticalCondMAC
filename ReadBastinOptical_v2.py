#v2: same as v1, but includes a 2D plot for Re[sigma(mu, hbar*omega)]

import numpy as np
import matplotlib.pyplot as plt

#Where to find the data
OpticalFolder='/home/okaya/aGr_auto_example3/2nd_nn_rings_length/25x25nm2-nc-q3-0-70/Optical'
#OpticalFolder='Optical'
OpticalFolder+='/'
SaveAddress=OpticalFolder
#Load the data

Egrid=np.loadtxt(OpticalFolder+'energies.txt')
OmegaGrid=np.loadtxt(OpticalFolder+'omegas.txt')

Conductivity_list=np.loadtxt(OpticalFolder+'Conductivity.txt', dtype=complex)
Epsilon_list=np.loadtxt(OpticalFolder+'Epsilon.txt', dtype=complex)


Emin, Emax=np.amin(Egrid), np.amax(Egrid)

#FUNCTIONS
def RenormalizeEpsilon3D(epsilon, h_sim, h_eff):
    """
    For 2D systems, renormalizes epsilon (replaces the height of a simulation cell by a chosen effective thickness for the cell volume).
    epsilon: complex dielectric function.
    h_sim: simulation cell height.
    h_eff: effective height to renormalize epsilon with (must match units with h_sim)
    """
    return 1+(epsilon-1)*h_sim/h_eff


#PLOTS

#%matplotlib inline

#extracting the results for a given chemical potential
mu_0=0   #INPUT: target chemical potential for fixed mu calculations
ind_mu0=np.argwhere(Egrid>=mu_0)[0][0]
mu_ind=ind_mu0  #the energy (mu) index at which we will read; this is how we select the chemical potential
cond_ind=Conductivity_list[:,mu_ind]  #the chemical potential is in columns
eps_ind=Epsilon_list[:,mu_ind]  #the chemical potential is in columns

h_sim=18.1536 #INPUT: the simulation cell height
h_eff=6.15    #INPUT: effective cell height for renormalization
eps_ind=RenormalizeEpsilon3D(eps_ind, h_sim, h_eff) 

OmegaMax_Plot=np.amax(OmegaGrid)  #largest value of photon energy which will be shown in the plots


import matplotlib.pyplot as plt

cond_DC=Conductivity_list[1,:]  #the chemical potential is in columns

#DC conductivity
plt.figure(dpi=150)
plt.plot(Egrid, np.real(cond_DC), label=r'Re$[\sigma(E, \omega=0^{+})]$')
plt.plot(Egrid, np.imag(cond_DC), label=r'Im$[\sigma(E, \omega=0^{+})]$')
plt.xlim((Emin,Emax))
plt.xlabel(r'Energy $E$ (eV)')
plt.ylabel(r'"DC" Conductivity $\sigma(E, \omega=0^+)$')
plt.gca().tick_params(direction='in')
plt.legend()
plt.savefig(SaveAddress+'DCcond_plot.pdf')
#plt.show()


omega_0=2.1 #INPUT: target photon energy for fixed omega plot
ind_w0=np.argwhere(OmegaGrid>=omega_0)[0][0]
cond_w0=Conductivity_list[ind_w0,:]

#Conductivity at omega_0
plt.figure(dpi=150)
plt.plot(Egrid, np.real(cond_w0), label=r'Re$[\sigma(E, \omega_0)]$')
plt.plot(Egrid, np.imag(cond_w0), label=r'Im$[\sigma(E, \omega_0)]$')
plt.xlim((Emin,Emax))
plt.xlabel(r'Energy $E$ (eV)')
plt.ylabel(r'Conductivity $\sigma(E, \omega_0)$'+rf' , $\omega_0\approx{{{omega_0:.2f}}}$ eV')
plt.gca().tick_params(direction='in')
plt.legend()
plt.savefig(SaveAddress+'conductivity-fixedOmega_plot.pdf')
#plt.show()


#Optical conductivity
plt.figure(dpi=150)
plt.plot(OmegaGrid, np.real(cond_ind), label=r'Re$[\sigma(\omega)]$')
plt.plot(OmegaGrid, np.imag(cond_ind), label=r'Im$[\sigma(\omega)]$')
plt.xlim((0,np.amax(OmegaGrid)))
plt.xlabel(r'Energy $\hbar\omega$ (eV)')
plt.ylabel(r'Conductivity $\sigma(\omega)$')
plt.gca().tick_params(direction='in')
plt.legend()
plt.xlim((0, OmegaMax_Plot))
plt.savefig(SaveAddress+'conductivity-fixedMu_plot.pdf')
#plt.show()


#Optical conductivity: 2D plot ofr real part as a function of buth chemical potential and photon energy
plt.figure(dpi=150)
plt.pcolormesh(Egrid, OmegaGrid, np.real(Conductivity_list), cmap='Greys')
plt.xlabel(r'Chemical potential $\mu$')
plt.ylabel(r'Photon energy $\hbar\omega$')
plt.colorbar(label=r'Optical conductivity $Re[\sigma(\mu, \omega)]$')
#plt.show()
plt.savefig(SaveAddress+'conductivity-2dplot.pdf')

#Dielectric function
plt.figure(dpi=150)
plt.plot(OmegaGrid, np.real(eps_ind), label=r'Re$[\epsilon(\omega)]$')
plt.plot(OmegaGrid, np.imag(eps_ind), label=r'Im$[\epsilon(\omega)]$')
plt.xlim((0,np.amax(OmegaGrid)))
plt.xlabel(r'Energy $\hbar\omega$ (eV)')
plt.ylabel(r'Dielectric function $\epsilon(\omega)$')
plt.gca().tick_params(direction='in')
plt.xlim((0, OmegaMax_Plot))
plt.ylim((-6,50))
plt.axhline(0, ls='dotted', color='black')
plt.axhline(1, ls='dotted', color='black')
plt.legend()
plt.savefig(SaveAddress+'epsilon_plot.pdf')
#plt.show()


#EXTRA: optical constants
def Compute_nk(epsilon):   #unitless quantity
    """
    Computes the complex refractive index, N, from the dielectric function, epsilon.
    N is unitless.
    """
    eps1, eps2=epsilon.real, epsilon.imag
    k2=(-eps1+np.sqrt(eps1**2+eps2**2))/2
    n2=(eps1+np.sqrt(eps1**2+eps2**2))/2
    N=np.sqrt(n2)+1j*np.sqrt(k2)
    return N

def energies2wavelengths(energies, val_hc):
    """
    Converts energies to wavelengths.
    energies: the energies to be converted.
    val_hc: numerical value of h*c where h is Plank's constant and c is the speed of light (see note).
    Output will be in units of [val_hc]/[energies]. E.g. given energies in eV and val_hc in eV.nm, the output will be in nm.
    """
    return val_hc/energies

val_hc=1239.8  #value of h*c (Planck constant times light velocity) in eV.nm
N_ind=Compute_nk(eps_ind)

plt.figure(dpi=150)
plt.plot(OmegaGrid, np.real(N_ind), label=r'$n(\omega)=Re[N(\omega)]$')
plt.plot(OmegaGrid, np.imag(N_ind), label=r'$k(\omega)=Im[N(\omega)]$')
plt.xlim((0,np.amax(OmegaGrid)))
plt.xlabel(r'Energy $\hbar\omega$ (eV)')
plt.ylabel(r'Complex refractive index $N(\omega)$')
plt.gca().tick_params(direction='in')
plt.xlim((0, OmegaMax_Plot))
plt.axhline(1, ls='dotted', color='black')
plt.legend()
plt.savefig(SaveAddress+'Refractive_plot.pdf')
#plt.show()


lambdas=energies2wavelengths(OmegaGrid, val_hc)

plt.figure(dpi=150)
plt.plot(lambdas, np.real(N_ind), label=r'$n(\lambda)=Re[N(\lambda)]$')
plt.plot(lambdas, np.imag(N_ind), label=r'$k(\lambda)=Im[N(\lambda)]$')
plt.xlim((400,2000))
plt.xlabel(r'Wavelength $\lambda=\frac{h c}{\hbar\omega}$ (nm)')
plt.ylabel(r'Complex refractive index $N(\lambda)$')
plt.gca().tick_params(direction='in')
plt.ylim((0,10))
plt.legend()
plt.savefig(SaveAddress+'Refractive_wavelength_plot.pdf')
#plt.show()
