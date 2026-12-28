#The script used to make the first tests here.


#Improved test plots a bit
#The "mass" term may be useless: it is already contained in S(0) (see Bastin, KITE and TG notes). This version does not use the mass term and relies on S(0) instead.
#TO CHECK: are we computing the conjugate of the conductivity instead of the conductivity itself? (whence maybe some sign issues with epsilon? Compare with KITE paper results on graphene (and maybe formulas?))
#corrected g_Mass to g_mass (g_Mass was used for tests; this may have biaised some test previously)


import numpy as np

from scipy import integrate

import numba

import time  #to time things

import sys


I=complex(0,1)   #imaginary unit (convenience)


MomentsAddress_str=sys.argv[1]
OutputAddress=sys.argv[2]
M_str=sys.argv[3]


#INPUTS

#LSQUANT inputs
#M=1024*0+256*1   #INPUT: Number of moment to included in the calculation (can use less than the full file)

M=int(M_str)

#2D moments
M1=M  #we require the numer of moments to be the same in both directions (for simplicity...)
M2=M

#MomentsAddress='NonEqOpgHx-gHxaGrKPM_M512x512_statedefault.chebmom2D'  #INPUT: where the chebmom2D are to be found
MomentsAddress=MomentsAddress_str

N_orbitals=int(np.loadtxt(MomentsAddress,max_rows=1)[0])  #numer of orbitals in the system



#2D
MomentMatrixData=np.loadtxt(MomentsAddress,skiprows=2)
N_Moments_data=int(np.sqrt(MomentMatrixData.shape[0]))

MomentMatrix=np.zeros(MomentMatrixData.shape[0],dtype=complex)
MomentMatrix=MomentMatrixData[:,0]+I*MomentMatrixData[:,1]
MomentMatrix=np.reshape(MomentMatrix, (N_Moments_data,N_Moments_data))

MomentMatrix=MomentMatrix[0:M1,0:M2]*(N_orbitals/4)  #rescale due to LSQUANT moments convention


#Energy conversion from Cheb. space to energies
alpha=1  #INPUT: the safety alpha (CUTOFF in LSQUANT)
FactorBounds=np.loadtxt('BOUNDS')[1]  #INPUT: halfwidth of the bounds as passed to LSQUANT in eV (-FactorBounds;+FactorBounds)  (asymmetric bounds are not handled)
Factor=FactorBounds/alpha  #the conversion factor between Cheb. u and energies E (in units of FactorBounds)


#Elementary constants
e2=14.4  #elementary charge squared over 4*pi*epsilon0; this is alpha*hbar*c, units are eV.AA


#System data 
#Geometry (here planned for 2D systems with A1, A2 the periodic directions and A3 orthogonal to their plane the direction of vacuum)
lattice_vectors=np.loadtxt('structure/aGr_supercell_uc')   #INPUT (optional): read lattice vectors to get Area and cell height.
Area_cell=np.linalg.norm(np.cross(lattice_vectors[0], lattice_vectors[1]))  #INPUT: AA (Area of unit cell)   (here we compute it from supercell lattice vectors)
H_cell=np.linalg.norm(lattice_vectors[2])  #INPUT: AA  (Height of unit cell - enters the calculation of epsilon in 3D) (here we read from supercell vectors, BUT ONE WILL NEED TO RENORMALIZE AFTERWARDS WITH AN EFFECTIVE H - the DFT cell height should a priori not be used for this, but we can renormalize later).
#Spin
PrefactorSpin=2  #INPUT: for spin degeneracy (1 for SOC, 2 for no spin)


#Calculation parameters (grids)
#matter grid
Emin,Emax=-12,12  #INPUT: matter energy bounds (eV) (must safely include all matter energies, including effective broadening)
Egrid=np.linspace(Emin/Factor, Emax/Factor, num=2*M*0+512*2)  #INPUT: matter energy integration grid (in Cheb. units) (the input is actuall num=...)

#omega grid
omegaMax=12  #INPUT: max photon energy (actually hbar*omega, in eV) (does NOT have to include all transition energies, but MUST be s.t. E+omega<Factor always)
#OmegaGrid=np.linspace(0,omegaMax/Factor,num=500)  #MUST ALWAYS START AT omega=ZERO
d_omega=0.000005  #INPUT: small domega to get optical values at small omegas and get DC values by "finite differences"
OmegaGrid=np.concatenate((np.array([0,d_omega,2*d_omega]), np.linspace(3*d_omega,omegaMax/Factor,num=500)))   #INPUT: grid of photon energies (essentially pick num=...). MUST ALWAYS HAVE 0 AS FIRST ELEMENT

#It may not be ideal to have OmegaGrid with equidistant points; a grid with two points very close to zero may be better (for better evaluation of Re[epsilon(0)] by what is essentially finite differences)
#d_omega=0.000005
#OmegaGrid=np.concatenate((np.array([0,d_omega,2*d_omega]), np.linspace(3*d_omega, 6/Factor, num=50), np.linspace(6/Factor+d_omega, 12/Factor, num=400)))


#address to save the data
#SaveAddress='Optical'+'/'  #INPUT: where the results will be saved
SaveAddress=OutputAddress+'/'

#Some checks
print(f'Factor is {Factor}')
print(f'Cell area is {Area_cell}')
print(f'Cell height is {H_cell}')

#FUNCTIONS


#Elements of the Gamma-matrix
@numba.njit  #numba is used here to allow for automatic parallelisation laqter
def GammaMatrix_ab(E,omega):  #alpha beta (assumes M1=M2)

    #if M1!=M2: print("Warning, M1!=M2. This is unsupported by GammaMatrix_ab function.")

    #omega independent terms
    mArray=np.arange(0,M1)

    gamma1=np.zeros(M1,dtype=np.complex128)  #ugly "hack" for numba typing
    gamma1+=np.real(np.exp(I*mArray*np.arccos(E)))/np.sqrt(1-E**2)

    #omega dependant terms
    for s in [1]:
        gamma2=s*np.exp(s*I*mArray*np.arccos(E+s*omega))/np.sqrt(1-(E+s*omega)**2)

    GammaMatrix_p=np.outer(gamma1,gamma2)

    for s in [-1]:
        gamma2=s*np.exp(s*I*mArray*np.arccos(E+s*omega))/np.sqrt(1-(E+s*omega)**2)

    GammaMatrix_m=np.outer(gamma2,gamma1)

    GammaMatrix=GammaMatrix_p+GammaMatrix_m

    return GammaMatrix

#Kernels
def LorentzKernel(la,N):  #la is the lambda parameter of the Lorentz kernel
    n=np.arange(0,N)
    g=np.sinh(la*(1-n/N))/np.sinh(la)
    #g[0]=g[0]/2  #not needed <- LSQUANT includes this in the moments already
    return g

def JacksonKernel(la,N):  #there is no lambda in the Jackson Kernel, we keep it here just for consistency of syntax
    n=np.arange(0,N)
    g=(N-n+1)*np.cos(np.pi*n/(N+1))+np.sin(np.pi*n/(N+1))*(1/np.tan(np.pi/(N+1)))
    g=g/(N+1)
    #g[0]=g[0]/2  #not needed <- LSQUANT includes this in the moments already
    return g



#Optical grid calculations
@numba.njit(parallel=True)
def GetOpticalgs_parallel(Egrid,OmegaGrid, Kernel):   #does no integrate (return the gs (small font), i.e. before the intergration in energy)
    N_omega=OmegaGrid.size
    g_array=np.zeros((N_omega,Egrid.size),dtype=np.complex128)
    for nw in numba.prange(N_omega):
        omega=OmegaGrid[nw]
        g_array[nw]=np.array([np.sum(GammaMatrix_ab(E,omega)*MomentMatrix*Kernel) for E in Egrid])  #sum over the moments

    return g_array

def GetOpticalGs_parallel(Egrid,OmegaGrid, Kernel):  #Return the energy-integrated gs, the Gs (big font). Will call the small g computation internaly
    N_omega=OmegaGrid.size
    g_array=GetOpticalgs_parallel(Egrid,OmegaGrid,Kernel)  #we call the parallel function here
    G_array=np.zeros((N_omega,Egrid.size), dtype=np.complex128)
    for nw,gn in enumerate(g_array):  #then we integrate in single core using scipy
        G_array[nw]=integrate.cumulative_trapezoid(gn, x=Egrid, initial=0)  #we do cumulative integration to compute for all chemical potentials "at once"

    return G_array




#COMPUTATIONS ON THE OPTICAL GRID

start_time=time.time()

#evaluation of the prefactors
Prefactor=PrefactorSpin*(4/np.pi)*(1/Area_cell)*(1/Factor**2)  #we have Factor**2 to convert the reduced omega in the denominator. Don't include it twice! This turns out to make it also the right prefactor for the derivative
Prefactor_Epsilon=4*np.pi*e2/(H_cell*Factor)   #to compute Xhi; this should multiply Prefactor, and return results in units of epsilon0


#compute the kernel
#2D
Kernel_g1=JacksonKernel(4,M1)  #could also use the Lorentz Kernel, in optics this is sometimes a better choice
Kernel_g2=JacksonKernel(4,M2)
Kernel=np.outer(Kernel_g1,Kernel_g2)  #we obtain the 2D kernel from the 1D kernels


#actual computation loop for 2D moments
G_list=GetOpticalGs_parallel(Egrid,OmegaGrid,Kernel)  #This is really the "raw" output of the calculation

end_time=time.time()

print(f'Optical grid calculations took {end_time-start_time} s.')

#postprocessing (this should be done more neatly in numpy)
#here we blindly do the calculation for all possible values of mu; but we may not need all of this

G_corr=np.zeros(np.shape(G_list),dtype=np.complex128)
for mu in range(0,Egrid.size):
    G_corr[:,mu]=G_list[:,mu]-G_list[0,mu]  #remove the omega=0 contribution (Kubo-Bastin "gauge" term)
    #G_corr[:,mu]=G_list[:,mu]-G_mass[mu]*G_list[0,250].imag/G_mass[250].imag

G_corr1=np.zeros(np.shape(G_list),dtype=np.complex128)
for nw,w in enumerate(OmegaGrid):
    G_corr1[nw]=G_corr[nw]/w  #for all mu, divide by omega (for the conductivity) (WARNING: we divide by 0 at omega=0; this hould maybe be handled more gracefully)

G_corr2=np.zeros(np.shape(G_list),dtype=np.complex128)
for nw,w in enumerate(OmegaGrid):
    G_corr2[nw]=G_corr[nw]/w**2   #for all mu, divide by omega**2 (for the dielectric function)  (WARNING: we divide by 0 at omega=0; this hould maybe be handled more gracefully)


Conductivity_list=G_corr1*Prefactor
Conductivity_list=np.conj(Conductivity_list)  #TEST

#Xhi_list=(I*(G_corr2)*Prefactor*Prefactor_Epsilon)  #Xhi = Epsilon-1 (normally, but here there may be a sign problem)
#Epsilon_list=(1-np.real(Xhi_list))+I*np.imag(Xhi_list)  #WARNING: minus sign for the real part here??? (should not be there analytically... To be checked...)
Xhi_list=(I*(G_corr2.conj())*Prefactor*Prefactor_Epsilon)  #Xhi = Epsilon-1 (normally, but here there may be a sign problem)
Epsilon_list=1+Xhi_list


#OUTPUTS
#saving: Egrid*Factor ; OmegaGrid*Factor ; Conductivity_list ; Epsilon_list
np.savetxt(SaveAddress+'energies.txt', Egrid*Factor, header='Integration energies (eV)')
np.savetxt(SaveAddress+'omegas.txt', OmegaGrid*Factor, header='Photon energies (eV)')
np.savetxt(SaveAddress+'Conductivity.txt', Conductivity_list, header='2D conductivity (rows = chemical potential, colums=omega)')
np.savetxt(SaveAddress+'Epsilon.txt', Epsilon_list, header='3D Dielectric function (rows = chemical potential, colums=omega)')

