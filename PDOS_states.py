import numpy as np
import matplotlib.pyplot as plt

import scipy.sparse
import time

import sys




#MESSAGE IF NO CL ARGUMENTS:
if len(sys.argv) <= 1:
    print('This script will prepare and split a random phase state according to onsite energies. It requires the following command line arguments:')
    print('Address of the .HAM files.')
    print('Folder where the results should be saved (the script will not create it).')
    print('It will also accept the optional command line argument:')
    print('rng seed for the random phase state (int).')
    exit(1)

#COMMAND LINE ARGUMENTS
arg_nameham=sys.argv[1]     #Input Hamiltonian address
arg_savefold=sys.argv[2]     #Folder where the results should be saved (the script will not create it)
if len(sys.argv) > 3: 
    arg_seed=sys.argv[3]   #random phase seed (optional)
    user_passed_seed=True
else:
    user_passed_seed=False


#FUNCTIONS

#function to read the LSQUANT format Hamiltonian (from P. Alcazar)
def readsparse_to_coo(filename):
    hr=open(filename,'r')

    CSR=hr.readlines()
    ishape=np.array(CSR[0].strip().split(' '),dtype=int)
    shape=[ishape[0],ishape[0]]
    values=np.array(CSR[1].strip().split(' '),dtype=float)
    indices=np.array(CSR[2].strip().split(' '),dtype=int)
    indptrs=np.array(CSR[3].strip().split(' '),dtype=int)
    valuescomplex=[values[2*i]+values[2*i+1]*1j for i in range(len(values)//2)]
    np.array(valuescomplex,dtype=complex)
    CSR_MAT=scipy.sparse.csr_matrix((valuescomplex,indices,indptrs),shape=shape)
    COO_MAT=CSR_MAT.tocoo()



    return COO_MAT

#function to create a random phase state
def RandomPhaseState(N_orbitals, rng=None, seed=None):
    """
    Generates a random phase state of dimension N_orbitals.
    INPUTS:
    N_orbitals (int): the dimension of the state to be generated.
    rng: rng from numpy.random which will be used to draw N_orbital random numbers in [0,1[, phi_n.
    seed: if no rng is passed, will create and use rng=np.random.default(seed).
    OUTPUT:
    random_phase_state: np array of complex numbers of size N_orbitals with elements exp(2*i*pi*phi_n)/sqrt(N_orbitals) (thus the state is normalized).
    NOTES:
    According to numpy.random.default_rng documentation, if seed=None, \"fresh, unpredictable entropy will be pulled from the OS\".
    If rng is passed, seed will not be used.
    Warning: if the function is called with rng=None and the same seed several times in sequence, it will always return the same output.
    """
    
    if rng is None:
        rng = np.random.default_rng(seed=seed)
    elif seed is not None:
        print('WARNING (RandomPhaseState): both rng and seed were passed. seed will be discarded and rng used instead.')
    
    phases = rng.random(N_orbitals)

    random_phase_state=np.exp(2*1j*np.pi*phases)/np.sqrt(N_orbitals)
    
    return random_phase_state

def WriteState(address_Save_State, State, Verbose=False):
    """
    Write the state State (np.array of complex numbers) to disk at address_Save_State.
    """
    random_phase_to_write=np.c_[np.real(State), np.imag(State)]

    header='vector'+'\n'+'1'+'\n'+f'{State.size}'
    np.savetxt(address_Save_State,random_phase_to_write, header=header, comments='')
    if Verbose: print('Random phase saved.')


#USE

#Read the Hamiltonian
address_ham=arg_nameham
HamCOO_c=readsparse_to_coo(address_ham)

onsites=np.real(HamCOO_c.diagonal())  #extract the onsites from it

#find the indices for each onsite category
Onsites_m3=np.ravel(np.argwhere(onsites<-1.3))
Onsites_m2=np.ravel(np.argwhere(np.logical_and(onsites>-1.2, onsites<-0.8)))
Onsites_m1=np.ravel(np.argwhere(np.logical_and(onsites>-0.7, onsites<-0.3)))
Onsites_0=np.ravel(np.argwhere(np.logical_and(onsites>-0.2, onsites<0.2)))
Onsites_p1=np.ravel(np.argwhere(np.logical_and(onsites>0.3, onsites<0.7)))
Onsites_p2=np.ravel(np.argwhere(np.logical_and(onsites>0.8, onsites<1.2)))
Onsites_p3=np.ravel(np.argwhere(onsites>1.3))

Onsites_Partial=[Onsites_m3, Onsites_m2, Onsites_m1, Onsites_0, Onsites_p1, Onsites_p2, Onsites_p3]



#Generating and saving the random phase states
#address where the random phase state will be saved:
save_adr=arg_savefold
save_adr+='/'


np.savetxt(save_adr+'onsites_info', np.array([np.size(Ons) for Ons in Onsites_Partial]+[onsites.size], dtype=int), header='Nb sites with onsites about (eV): -1.5 | -1 | -0.5 | 0 | 0.5 | 1 | 1.5 | total', fmt='%i')

#system dimension
N_orbitals=onsites.size

#set up the rng
if user_passed_seed:
    seed=int(arg_seed)  #if the user passed a seed, we use it to set the rng
    print(f'Using seed: {seed} .')
else:
    seed=None
    print(f'No seed was passed, defaulting to numpy randomness.')

rng=np.random.default_rng(seed=seed)


State=RandomPhaseState(N_orbitals, rng=rng)  #create the state over the full system

WriteState(save_adr+'state_all', State, Verbose=True)

names=['m3', 'm2', 'm1', '0', 'p1', 'p2', 'p3']
for i, inds in enumerate(Onsites_Partial):   #carve out parts of the state for the various onsite classes
    State_n=np.zeros(State.size, dtype=complex)
    State_n[inds]=State[inds]
    WriteState(save_adr+'state_'+names[i], State_n, Verbose=True)
