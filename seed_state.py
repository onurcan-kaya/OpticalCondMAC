import numpy as np
import matplotlib.pyplot as plt

import scipy.sparse
import time

import sys




#MESSAGE IF NO CL ARGUMENTS:
if len(sys.argv) <= 1:
    print('This script will prepare a random phase state with a size matching the dimension of the system. It requires the following command line arguments:')
    print('Address of the .HAM file.')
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

def read_dim_from_sparse(filename):
    """
    function to read the dimension (nb of orbitals) in an LSQUANT Hamiltonian
    """
        
    arr=np.loadtxt(filename, max_rows=1)
    ham_dim=int(arr[0])

    return ham_dim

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

#Read the dimension of the Hamiltonian
address_ham=arg_nameham
ham_dim=read_dim_from_sparse(address_ham)


#Generating and saving the random phase states
#address where the random phase state will be saved:
save_adr=arg_savefold
save_adr+='/'


#system dimension
N_orbitals=ham_dim

#set up the rng
if user_passed_seed:
    seed=int(arg_seed)  #if the user passed a seed, we use it to set the rng
    print(f'Using seed: {seed} .')
else:
    seed=None
    print(f'No seed was passed, defaulting to numpy randomness.')

rng=np.random.default_rng(seed=seed)


State=RandomPhaseState(N_orbitals, rng=rng)  #create the state over the full system

if user_passed_seed:
    WriteState(save_adr+'state_'+str(seed), State, Verbose=True)
else:
    WriteState(save_adr+'state_noseed', State, Verbose=True)

