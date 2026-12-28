#Computes Hamiltonian and velocity operators for a polycristalline graphene structure using the topological TB model from Nano Lett. 2019, 19, 10, 7418–7426 (with the difference that SOC is neglected and the 2nns are found by cutoff + topology check instead of topology only).
#Some components of the script (e.g. the adjacency inb aGrOnsites2) may fail for very small structures (if atom self-interaction through periodic copies occurs).


from math import exp

import numpy as np
from numpy.linalg import norm

import matplotlib.pyplot as plt


from scipy.spatial import cKDTree
from scipy.sparse import coo_array


import aGrOnsites2 as aGrOnsites  #computation of the onsites and adjacency and ring handling


import os

import sys #we will use sys.argv to directly provide the directions to the files from command line



I=complex(0,1)  #imaginary unit, for convenience


# MODEL SWITCHES
# True  = include the correction
# False = disable the correction
USE_LENGTH_CORRECTION = True
USE_RING_CORRECTION = True

def _ParseSwitch(value, default):
	'''Interpret a command line correction switch written as true or false.'''
	if value is None:
		return default
	text = value.strip().lower()
	if text in ('true', '1', 'yes'):
		return True
	if text in ('false', '0', 'no'):
		return False
	raise ValueError('Correction switch must be true or false, received ' + value)
	
#MESSAGE IF NO CL ARGUMENTS:
if len(sys.argv) <= 1:
    print('This script will compute operators. It requires the following command line arguments:')
    print('LAMMPS file of the structure.')
    print('Folder where the results should be saved (the script will not create it).')
    print('Number of duplications of the structure along A1')
    print('Number of duplications of the structure along A2')
    print('Number of duplications of the structure along A3')
    print('It will also accept the optional command line arguments:')
    print('Bond-length correction switch, true or false.')
    print('Ring correction switch, true or false.')
    exit(1)

#COMMAND LINE ARGUMENTS
arg_namefold=sys.argv[1]     #Input structure address

arg_savefold=sys.argv[2]     #Folder where the results should be saved (the script will not create it)

arg_dup_1=sys.argv[3]        #number of duplications of the structure along A1
arg_dup_2=sys.argv[4]        #number of duplications of the structure along A2
arg_dup_3=sys.argv[5]        #number of duplications of the structure along A3

USE_LENGTH_CORRECTION=_ParseSwitch(sys.argv[6] if len(sys.argv) > 6 else None, USE_LENGTH_CORRECTION)
USE_RING_CORRECTION=_ParseSwitch(sys.argv[7] if len(sys.argv) > 7 else None, USE_RING_CORRECTION)

#STRUCTURE HANDLING


class Structure():
    def __init__(self, N_atoms,types,coords,A_lat):
        self.N_atoms=N_atoms   #number of atoms in the structure (int)
        self.types=types       #atomic type of each atom (array of ints)
        self.coords=coords     #atomic coordinates (array of floats, one row per atom)
        self.A_lat=A_lat       #lattice vectors (array of floats, one row per vector)
        
    def unpack(self):
        return self.N_atoms,self.types,self.coords,self.A_lat


def ReadBatch1Geom(adresseRoot, i, Verbose=True):
    adresseXYZ=adresseRoot+'/'+f'amGr{i}.xyz'
    if Verbose: print('Reading structure from '+adresseXYZ)
    adresseUnitCells=adresseRoot+'/'+'UnitCells'
    data=np.loadtxt(adresseXYZ,skiprows=2)
    types=data[:,0].astype(int)
    coords=data[:,1:4]
    
    N_atoms=types.size
    
    A_x,A_y,A_z=np.loadtxt(adresseUnitCells)[i-1, 1:4]
    if Verbose: print(f'Unit cell data is {A_x}, {A_y}, {A_z}.')
    A1=np.array([A_x,0,0])
    A2=np.array([0,A_y,0])
    A3=np.array([0,0,A_z])

    A_lat=np.vstack((A1,A2,A3))
    
    return Structure(N_atoms,types,coords,A_lat)


STYLE_COLUMNS = {'atomic': (1, 2), 'charge': (1, 3), 'molecular': (2, 3), 'full': (3, 4)}


def ReadLAMMPSGeom2(coords_data_adress, lineskipToCoords=15, verbose=True):
	'''
	Read LAMMPS data file at the given adress, return N_atoms, types, coords and lattice vectors. Assumes the system is orthorhombic.
	The header is located by keyword, the coordinate columns are taken from the style word on the Atoms line and the cell from the box block.
	Box lines are accepted as two numbers followed by lo/hi tags, or as a cell vector row followed by an lo/hi or avec/bvec/cvec tag.
	lineskipToCoords is retained for call compatibility and is not used.
	'''

	with open(coords_data_adress) as file_struct:
		lines = file_struct.readlines()

	N_atoms = None
	N_types = 1
	box = {}
	atoms_line = None
	atoms_style = 'atomic'

	for n_line, raw_line in enumerate(lines):
		line = raw_line.split('#')[0].strip()
		if line == '':
			continue
		fields = line.split()
		if fields[0] == 'Atoms':
			comment = raw_line.split('#', 1)[1].split() if '#' in raw_line else []
			if comment:
				atoms_style = comment[0]
			atoms_line = n_line
			break
		if len(fields) == 2 and fields[1] == 'atoms':
			N_atoms = int(fields[0])
		elif len(fields) == 3 and fields[1] == 'atom' and fields[2] == 'types':
			N_types = int(fields[0])
		elif fields[-1] in ('xhi', 'yhi', 'zhi'):
			box['xyz'.index(fields[-1][0])] = [float(v) for v in fields[:-2]]
		elif fields[-1] in ('avec', 'bvec', 'cvec'):
			box['abc'.index(fields[-1][0])] = [float(v) for v in fields[:-1]]

	if N_atoms is None or atoms_line is None or sorted(box) != [0, 1, 2]:
		raise ValueError('Incomplete LAMMPS header in ' + coords_data_adress)
	if atoms_style not in STYLE_COLUMNS:
		raise ValueError('Unsupported atom style "' + atoms_style + '" in ' + coords_data_adress)

	A_cell = []
	for axis in (0, 1, 2):
		values = box[axis]
		if len(values) == 2:
			A_cell.append(abs(values[1] - values[0]))
		elif len(values) == 3:
			A_cell.append(abs(values[axis]))
		else:
			raise ValueError('Unreadable cell line in ' + coords_data_adress)

	A_x, A_y, A_z = A_cell

	A1 = np.array([A_x, 0, 0])
	A2 = np.array([0, A_y, 0])
	A3 = np.array([0, 0, A_z])

	A_lat = np.vstack((A1, A2, A3))

	first_atom = atoms_line + 1
	while lines[first_atom].split('#')[0].strip() == '':
		first_atom += 1

	coords_data = np.loadtxt(coords_data_adress, skiprows=first_atom, max_rows=N_atoms)

	col_type, col_x = STYLE_COLUMNS[atoms_style]
	types = coords_data[:, col_type].astype(int)   #atomic types, recorded as integers (for equality checks)
	coords = coords_data[:, col_x:col_x + 3]  #atomic coordinates
	if N_atoms != types.size: print('Loading error!')  #the number of atoms in the unit cell

	if verbose:
		print('Read ' + coords_data_adress + ': ' + str(N_atoms) + ' atoms, ' + str(N_types) + ' type(s), style ' + atoms_style)
		print('Cell lengths: ' + str(A_x) + ', ' + str(A_y) + ', ' + str(A_z))

	return Structure(N_atoms, types, coords, A_lat)

def Duplicate(struct,n1,n2,n3):
    '''Duplicates the passed structure n_i times along each A_i and returns the new structure. n1=n2=n3=1 results in no duplication.'''
    positions = np.copy(struct.coords)
    types_dup=np.copy(struct.types)
    A1,A2,A3=struct.A_lat

    for i in range(0,n1):  #we don't include -n, because we want to keep (simple) PBCs
        for j in range(0,n2):
            for k in range(0,n3):
                if (i,j,k)!=(0,0,0):  #we already initialized the positions, etc. with the unit cell values, so we don't add it again
                    translat=i*A1+j*A2+k*A3
                    positions=np.append(positions,struct.coords+translat,axis=0)
                    types_dup=np.append(types_dup,struct.types)
                    

    A1n,A2n,A3n=A1*n1,A2*n2,A3*n3  #new lattice vectors
    A_lat_dup=np.array([A1n,A2n,A3n])
    
    N_atoms_dup=types_dup.size

    return Structure(N_atoms_dup, types_dup, positions,A_lat_dup)  #return the duplicated coords, onsites and lattice vectors



#ELECTRONIC

def CheckTBbasisSelfInteract(indsH_i,indsH_j,Verbose=False):
    """
    This function can be called during the Hamiltonian generation to check if an element of H has received more than one "contribution".
    This typically happens when an orbital has a hopping with a periodic copy of itself.
    This is not problematic per se, but may be an issue for use with some ML model.
    Note: Calling this function is not useful for large cells with a small cutoff radius, and may lose time.
    Note: this cannot (usefully) be called once the Hamiltonian has been constructed, it has to be done before the finalization of the COO matrix.
    """
    N=len(indsH_i)
    list_pairs=[(indsH_i[k],indsH_j[k]) for k in range(0,N)]

    list_uniques=list(set(list_pairs))

    if len(list_uniques) != N:
        if Verbose: print('TB basis self-interaction detected.')
        res=True
    else:
        res=False

    return res


#hoppings and their topological corrections
def TopoProduct(L):
    '''Return the product of (1+l) for l in the list L (returns 1 if L is empty)'''
    res=1
    for l in L:
        res*=(1+l)
    return res


def t1_corr(n):
    '''Given a ring size n, returns the corresponding Delta_t1(n) for 1nn hoppings correction.'''
    
    delta_t1_6=0
    delta_t1_5=0.0005
    delta_t1_7=0.0414

    if n<6: return delta_t1_5
    if n==6: return delta_t1_6
    if n>6: return delta_t1_7


def t2_corr(n):
    '''Given a ring size n, returns the corresponding Delta_t2(n) for 2nn hoppings correction.'''
    
    delta_t2_6=0
    delta_t2_5=-0.04
    delta_t2_7=-0.4095

    if n<6: return delta_t2_5
    if n==6: return delta_t2_6
    if n>6: return delta_t2_7


def Check_Topo_nn(i, j, Adj):
    '''Using the topological method via the 1nn adjacency matrix, determines if a pair of sites i and j are 1nn (then returns 1), 2nn (then returns 2) or none of the above (then returns -1). For this purpose, a 2nn pair is defined as a pair of atoms which share exactly one 1nn.'''
    
    shell_n = -1
    
    if i in Adj.rows[j]:
        shell_n = 1
    else:
        nn_i=set(Adj.rows[i])
        nn_j=set(Adj.rows[j])
        
        if len(nn_i.intersection(nn_j))==1:
            shell_n=2
            
    return shell_n
    
    

def calc_hop_aGr(rij: np.ndarray, i, j, Rings_List, Adj) -> complex:
    
    """
    Computes the hoppings netween atomns i and j.
    r_ij is the vector betweeen atoms i and j (accounting for the current periodic copy).
    Rings_List: a list of lists containing, for each site, the list of rings it is a part of (as a list of their component sites, including the quieried site itself). Must respect the PBCs.
    Adj_Topo: NxN matrix, adjacency matrix for first nearest neighbors, respecting the PBCs.
    Parameters are defined insde the function, and are from Nano Lett. 2019, 19, 10, 7418–7426
    """
    
    r = norm(rij)   #pair distance

    r1 = 1.42  #reference distance for 1nn the hopping distance dependence, in AA
    r2 = r1*np.sqrt(3)  #reference distance for 1nn the hopping distance dependence, in AA
    
    #parameters (Cummings et al.)
    #1nn hopping params
    t1_0 = -2.414  #hopping value at r=r1 (in eV)
    beta1=1.847*r1     #hopping decay constant

    #2nn hopping params
    t2_0 = -0.168  #hopping value at r=r2 (in eV)
    beta2=3.077*r2     #hopping decay constant

    # the various cases
    shell_n = Check_Topo_nn(i, j, Adj) #nn number (1 for i,j 1nn, 2 for 2nn, -1 otherwise)
    
    if shell_n==1:
        # Start from the reference 1NN hopping.
        hop = t1_0

        # Bond-length correction. With this disabled, t1 remains t1_0.
        if USE_LENGTH_CORRECTION:
            hop *= np.exp(-beta1*(r/r1-1))

        # Ring/topological correction to the hopping.
        if USE_RING_CORRECTION:
            shared = aGrOnsites.SharedRings(Rings_List, i, j)
            hop *= TopoProduct([t1_corr(len(ring)) for ring in shared])

    elif shell_n==2:
        # Start from the reference 2NN hopping.
        hop = t2_0

        # Bond-length correction. With this disabled, t2 remains t2_0.
        if USE_LENGTH_CORRECTION:
            hop *= np.exp(-beta2*(r/r2-1))

        # Ring/topological correction to the hopping.
        if USE_RING_CORRECTION:
            shared = aGrOnsites.SharedRings(Rings_List, i, j)
            hop *= TopoProduct([t2_corr(len(ring)) for ring in shared])
    else:
        hop = 0

    res=hop


    return res
    


def constructHamiltonianAndP(k_wave,e, structure, r_cut, n_per=[1,1,1], Onsites=None, Verbose=False, checkSelfInt=False, Rings_List=None, Adj_topo=None):  #construct the adjacency matrix (with r_cut) and the spherical coordinates representations of the bonds. WILL FAIL FOR VERY SMALL SAMPLES
    """
    Construct hamiltonian and "momentum" matrices (directional derivative of H in k along e). Can "fail" without warning for very small samples if number of periods for PBC (n_per) too small.
    INPUTS:
    k_wave is the wavevector
    e is the incoming photon polarization / the direction with which the directional derivative will be taken (not important if only H is needed). MUST HAVE NORM 1.
    structure is the Structure, containing the number of atoms and the arrays of types, atomic positions and cell lattice vectors
    r_cut is the cutoff radius for the neighbor search
    n_per lists, for each lattice vector, the number of periodic translations which will be used in the nearest neighbor search. Setting a value to 0 results in no PBC in that direction.
    Onsites, if not None, will OVERWRITE the diagonal of the Hamiltonian with its values. Default Onsites are defined inside the function (hoppings are in function calc_hop)
    checkSelfInt, if True, will check if an element of H has received more than one "contribution". This is not an issue in general, but may be for some ML models (see function CheckTBbasisSelfInteract)
    Rings_List: a list of lists containing, for each site, the list of rings it is a part of (as a list of their component sites, including the quieried site itself). Must respect the PBCs.
    Adj_Topo: NxN matrix, adjacency matrix for first nearest neighbors, respecting the PBCs.
    OUTPUTS:
    H: the hamiltonian in CSR format
    gH: its directional derivative along pol
    OrbitalsKey: Nx2 array of type object with the orbital labels and the number of the atom they correspond to in the passed structure
    indsP_i,indsP_j: the indices of nonzero elements (resp. rows and columns) in the gH matrix, so here dirtily the ones that are connected by hoppings.
    """
    
    N_atoms,types,coords,A_lat=structure.unpack()
    
    A1,A2,A3=A_lat
    n_per_1,n_per_2,n_per_3=n_per

    # Orbital coordinates and atomic types
    orbital_coord=np.repeat(coords, 1, axis=0)  #1 orbital per coordinate (the model is pz only)
    orbital_types=np.repeat(types, 1)
    orbital_atom_inds=np.repeat(np.arange(0,N_atoms),1)  #the index of the atom corresponding to each orbital (used to construct the orbital-atom key later)

    # Orbital labels
    C_orbitals = ["C:pz"]
    orbital_label = []
    for typ in types:
        if typ==1:
            orbital_label+=C_orbitals
    
    N=np.shape(orbital_coord)[0]  #the number of orbitals

    # Orbital onsite energies
    # Parameters from Cummings et al. et al Nano Lett. 2019, 19, 10, 7418–7426
    Cp = 0
    orbital_energy = {"C:pz":Cp}

    #generating the sparse matrices H and e.P
    indsH_i=[]  #indices of the i,j pairs (adjacent atoms and diagonal)
    indsH_j=[]
    
    indsP_i=[]  #indices of the i,j pairs (adjacent atoms)
    indsP_j=[]

    dataH=[]    #data for the various matrices
    dataP=[]    

    positions = orbital_coord
    #generate the onsites
    for i, label in enumerate(orbital_label):
        if Onsites is None:  #if no onsites are given, we default to the parameterization
            H_el=orbital_energy[label]
        else:                #otherwise use the passed onsites
            H_el=Onsites[i]
                
        indsH_i.append(i)
        indsH_j.append(i)
        dataH.append(H_el)

    #generate the hoppings
    for i in range(-n_per_1,1+n_per_1):   #we will repeat a nearest neighbor search for all precrsibed periodic translations of the cell
        for j in range(-n_per_2,1+n_per_2):
            for k in range(-n_per_3,1+n_per_3):
                translat=i*A1+j*A2+k*A3
                positions2=positions+translat  #the cell, but shifted by i*A1+j*A2+k*A3 (to handle periodic boundary conditions)
                d_min = r_cut * 0.01  #minimum distance, to avoid sites seeing themselves as their own n.n.
                d_max = r_cut
                kdtree1 = cKDTree(positions)
                kdtree2 = cKDTree(positions2)
                coo = kdtree1.sparse_distance_matrix(kdtree2, d_max, output_type='coo_matrix')
                idx = coo.data > d_min   #elimination of atoms seeing themselves as their own n.n.
                row, col = coo.row[idx], coo.col[idx]
                rowcol=np.stack((row,col),axis=1)
                for rc in rowcol:
                    label_i = orbital_label[rc[0]]
                    label_j = orbital_label[rc[1]]
                    rho=positions2[rc[1]]-positions[rc[0]]
                    t_curr = calc_hop_aGr(rho, rc[0], rc[1], Rings_List, Adj_topo)  #call to the hopping calculator

                    if np.abs(t_curr)>10**(-15):   #we remove negligible values not to create spurious nns for O(N) later

                        H_el=t_curr*np.exp(-I*k_wave.dot(rho))
                        P_el=-I*e.dot(rho)*H_el
                    
                        indsH_i.append(rc[0])
                        indsH_j.append(rc[1])
                    
                        indsP_i.append(rc[0])
                        indsP_j.append(rc[1])
                    
                        dataH.append(H_el)
                        dataP.append(P_el)
 
    
    #Check if a TB basis function interacts with itself (optional but important to know for ML purposes: reject if there is such "self interaction")
    if checkSelfInt:
        CheckTBbasisSelfInteract(indsH_i,indsH_j, Verbose)  #maybe do not do this for large structures, may waste a lot of time

           
    #Constructing the coo matrices
    H=coo_array((dataH,(indsH_i,indsH_j)),shape=(N,N), dtype="complex")
    P=coo_array((dataP,(indsP_i,indsP_j)),shape=(N,N), dtype="complex")

    #Constructing a list of orbitals with the corresponding atoms
    OrbitalsAtomKey=np.zeros((N,2),dtype=object)
    OrbitalsAtomKey[:,0]=np.array(orbital_label)
    OrbitalsAtomKey[:,1]=orbital_atom_inds

    return H.tocsr(),P.tocsr(),OrbitalsAtomKey, indsP_i,indsP_j   #we return sparse csr matrices, which are useful to deal with large systems. We also save the indsP as a dirty way to recover connected indices.



#OUTPUT (Structure and LSQUANT inputs)

def Gershgorin(H):
    """For hermitian H, extracts bounds for min and max eigenvalues from Gershgorin's Circle theorem"""
    centers=H.diagonal()
    radii=np.sum(np.abs(H),axis=0)-np.abs(centers)
    vmin=np.amin(centers-radii)
    vmax=np.amax(centers+radii)

    return vmin,vmax


def writesparse(filename,data):
    """
    Saves the CSR matrix data to disk at address filename.
    Based on a script by P. Alcazar.
    Inputs:
    filename: string, address where the matrix will be saved
    data: CSR matrix, matrix to be saved in LSQUANT format (not just its data)
    """

    print("Writing...")
    hr=open(filename,'w')
    hr.write(str(data.shape[0])+' '+str(data.size)+'\n')
    np.savetxt(hr,data.data,fmt="%.18g %.18g",newline=' ')
    hr.write('\n')
    np.savetxt(hr,data.indices,fmt="%i", newline=' ')
    hr.write('\n')
    np.savetxt(hr,data.indptr,fmt="%i", newline=' ')
    hr.close()
    print("Writing done")


def writesparse_CSR2COO(filename,Mat_CSR):
    """
    Takes CSR matrix Mat and save it as COO data to disk at address filename.
    Inputs:
    filename: string, address where the matrix will be saved
    Mat_CSR: CSR matrix, matrix to be saved in COO format: nnzx4 array with columns (row col Re(Mij) Im(Mij))
    """
    Mat_COO=Mat_CSR.tocoo()
    
    #form the array of data to be saved
    ToSave=np.zeros((Mat_COO.nnz,4))
    ToSave[:,0]=Mat_COO.row
    ToSave[:,1]=Mat_COO.col
    ToSave[:,2]=np.real(Mat_COO.data)
    ToSave[:,3]=np.imag(Mat_COO.data)
    
    #np.savetxt(filename, ToSave, header='row | col | Re | Im', fmt='%i %i %.18f %.18f')  #save to disk
    np.savetxt(filename, ToSave, header=f'{Mat_COO.shape[0]} {Mat_COO.nnz}', fmt='%i %i %.18f %.18f', comments='')  #save to disk


def writestruct(filename,structure):
    """
    Writes the Structure structure to disk at address filename in a badly aligned XSF style format.
    """

    print("Writing structure...")
    hr=open(filename,'w')
    hr.write('CRYSTAL'+'\n')
    hr.write('PRIMVEC'+'\n')
    np.savetxt(hr, structure.A_lat,fmt='%1.12f')
    
    hr.write('PRIMCOORD'+'\n')
    np.savetxt(hr,np.array([[structure.N_atoms, 1]],dtype=int),fmt='%i %i')
    

    typesnames=np.zeros(structure.N_atoms, dtype=str)
    typesnames[structure.types==1]='C'
    
    txyz=np.zeros((structure.N_atoms,4),dtype=object)
    txyz[:,0]=typesnames
    txyz[:,1:4]=structure.coords

    np.savetxt(hr,txyz,fmt='%s %1.12f %1.12f %1.12f')
    hr.close()
    print("Writing structure done")



#USE

#Reading the command line parameters
SampleAddress=arg_namefold  #folder where the batch 1 structures are to be found
#SampleNum=arg_namestruct    #number of teh batch 1 structure to be considered
SavingAddress=arg_savefold  #folder where to save the outputs


#label of the calculation (for LSQUANT)
label='aGr'

#perdiodic conditions lookup (number ni of periodic translations which will be used in the nearest neighbor search along each lattice vector Ai. Setting a value to 0 results in no PBC in that direction.)
n_per_1=1
n_per_2=1
n_per_3=1

n_per=[n_per_1,n_per_2,n_per_3]

#number of duplications in each lattice vector direction (1,1,1 results in no duplication)
n_dup_1=int(arg_dup_1)
n_dup_2=int(arg_dup_2)
n_dup_3=int(arg_dup_3)

Gamma=np.zeros(3)   #the Gamma point
k_point=Gamma       #the k-point at which the calculation will be done
pol=np.array([0,1,0])  #photon polarization (MUST HAVE NORM 1)

r_cut=1.9*0+2.7    #cutoff radius (here in AA). This is model dependant, not really a free input.

r_cut_adj=1.9  #cutoff radius for adjacency (here in AA) for the adjacency and onsites calculations. This is also a model parameter, not a free input.


address_struct=SampleAddress   #where to read the xyz file from
#num_sample=int(SampleNum)     #the number of the Batch 1 sample
address_save=SavingAddress+'/'     #where to save things


struct_input=ReadLAMMPSGeom2(address_struct, lineskipToCoords=15, verbose=True)
#struct_input=ReadBatch1Geom(address_struct, num_sample)

struct_dup=Duplicate(struct_input, n_dup_1,n_dup_2,n_dup_3)   #duplicating the structure

#final structure
structure=struct_dup  #the structure on which calculations will be done

# Always construct adjacency/ring data. Adj_topo is required to classify 1NN and
# 2NN pairs even when the ring-dependent ENERGY corrections are disabled.
OnsitesRings, Rings_List, Adj_topo = aGrOnsites.calculateRings(
    structure, r_cut_adj, n_per
)

# Disable only the ring-dependent onsite energies, not the topology analysis.
if not USE_RING_CORRECTION:
    OnsitesRings = np.zeros_like(OnsitesRings)

# Anderson disorder
AndersonW=0.0025  #eV
OnsitesAnderson=AndersonW*2*(np.random.rand(OnsitesRings.size)-0.5)

Onsites=OnsitesRings+OnsitesAnderson

print(f'Bond-length correction: {USE_LENGTH_CORRECTION}')
print(f'Ring corrections: {USE_RING_CORRECTION}')

#actual call to Hamiltonian generation
H,gHx, OrbitalsAtomKey, indsP_i,indsP_j=constructHamiltonianAndP(k_point, np.array([1,0,0]), structure, r_cut, n_per=n_per, Onsites=Onsites, Verbose=True, Rings_List=Rings_List, Adj_topo=Adj_topo)  #computing the Hamiltonian and gHx
H,gHy, OrbitalsAtomKey, indsP_i,indsP_j=constructHamiltonianAndP(k_point, np.array([0,1,0]), structure, r_cut, n_per=n_per, Onsites=Onsites, Verbose=True, Rings_List=Rings_List, Adj_topo=Adj_topo)  #computing the Hamiltonian and gHy
H,gHz, OrbitalsAtomKey, indsP_i,indsP_j=constructHamiltonianAndP(k_point, np.array([0,0,1]), structure, r_cut, n_per=n_per, Onsites=Onsites, Verbose=True, Rings_List=Rings_List, Adj_topo=Adj_topo)  #computing the Hamiltonian and gHz


#Computation of safe bounds (for LSQUANT calculation)
boundsGer_raw=Gershgorin(H)
boundsGer=np.real(np.array(boundsGer_raw))

Bounds_safety_factor=0.025
BoundsRange=boundsGer[1]-boundsGer[0]
bounds_extra=BoundsRange*Bounds_safety_factor
boundsGer_safe=np.array([boundsGer[0]-bounds_extra, boundsGer[1]+bounds_extra])

#Computation of area (useful for conductivity calculations)
Area_uc=np.linalg.norm(np.cross(structure.A_lat[0],structure.A_lat[1]))

#Saving the outputs
SavingOutputs=True
if SavingOutputs:
    print('Writing to file...')
    print('File destination: '+SavingAddress)
    
    #if the destination folder does not already exist, create it
    if not os.path.exists(SavingAddress):
        os.mkdir(SavingAddress)
    
    #saving the structure
    address_save_structure=address_save+'structure'
    if not os.path.exists(address_save_structure):
        os.mkdir(address_save_structure)
    writestruct(address_save_structure+'/'+label+'_structure'+'_xsf',structure)
    
    #saving the orbital-atom key
    np.savetxt(address_save_structure+'/'+label+'_OrbitalsAtomKey',OrbitalsAtomKey, header='Atom type: orbital (in order of appearance in HAM)| Atom number in structure', fmt='%s %i')
    
    #saving the supercell lattice vectors and area
    np.savetxt(address_save_structure+'/'+label+'_supercell_uc',structure.A_lat, header='Supercell lattice vectors:')  #this if for convenience, the whole structure is already saved
    np.savetxt(address_save_structure+'/'+label+'_Area_uc',np.array([Area_uc]), header='Unit cell area in AA^2 (as ||A1xA2||)')
    
    #saving the bounds
    np.savetxt(address_save+'BOUNDS',boundsGer_safe)
    np.savetxt(address_save+'BOUNDS_Ger',boundsGer_safe)
    
    #saving the operators (this can take a long time)
    address_save_operators=address_save+'operators'
    if not os.path.exists(address_save_operators):
        os.mkdir(address_save_operators)
    writesparse(address_save_operators+'/'+label+'.HAM.CSR',H)  #Hamiltonian
    writesparse(address_save_operators+'/'+label+'.gHx.CSR',gHx)  #gHx
    writesparse(address_save_operators+'/'+label+'.gHy.CSR',gHy)  #gHy
    writesparse(address_save_operators+'/'+label+'.gHz.CSR',gHz)  #gHz
    

    #saving the indices
    #address_save_ML=address_save+'ML'
    #if not os.path.exists(address_save_ML):
    #    os.mkdir(address_save_ML)
    #Inds=np.c_[np.array(indsP_i),np.array(indsP_j)]
    #np.savetxt(address_save_ML+'/'+label+'_indsHop', Inds, header='Rows | Columns (Hamiltonian neighbor indices)', fmt='%i %i')
    
    print('Done.')
