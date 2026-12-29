import sys

import numpy as np

import aGrOnsites2 as aGrOnsites

if len(sys.argv) != 5:
	print('This script splits a random phase state according to the rings and the crystallites around each atom. It requires the following command line arguments:')
	print('LSQUANT calculation folder.')
	print('Number of duplications of the structure along A1.')
	print('Number of duplications of the structure along A2.')
	print('rng seed for the random phase state (int).')
	exit(1)

folder=sys.argv[1]+'/'
n_dup=np.array([int(sys.argv[2]), int(sys.argv[3]), 1])
seed=int(sys.argv[4])

address_struct=folder+'structure/aGr_structure_xsf'
r_cut_adj=1.9  #cutoff radius for adjacency (in AA), same value as in the Hamiltonian

def Crystallites(Rings_List):
	'''Returns the crystallites, each one as the list of its hexagons. A hexagon belongs to a crystallite if it meets two other hexagons at one atom. Crystallite hexagons with common atoms belong to the same crystallite.'''
	remaining={ring for rings in Rings_List if [len(ring) for ring in rings]==[6,6,6] for ring in rings}
	crystallites=[]
	while remaining:
		crystallite=[remaining.pop()]
		for hexagon in crystallite:  #the list grows during the loop until no neighbour is left
			neighbours={ring for atom in hexagon for ring in Rings_List[atom]} & remaining
			remaining-=neighbours
			crystallite.extend(neighbours)
		crystallites.append(crystallite)
	return crystallites

def GroupLabel(rings, crystallite_hexagons):
	'''Returns the ring sizes of one atom and its position with respect to the crystallites. 5 stands for any ring below 6 and 7 for any ring above 6, as in the Hamiltonian.'''
	ring_label=''.join(sorted(str(min(max(len(ring), 5), 7)) for ring in rings))
	n_inside=sum(ring in crystallite_hexagons for ring in rings)
	return ring_label+('_inside' if n_inside==3 else '_edge' if n_inside else '_network')

def WriteState(address, State):
	np.savetxt(address, np.c_[State.real, State.imag], fmt='%.18g', header=f'vector\n1\n{State.size}', comments='')

#the structure file lists the copies of the original cell one after the other, so the groups of the first copy are repeated
N_orbitals=int(np.loadtxt(address_struct, skiprows=6, max_rows=1)[0])
N_copies=int(n_dup.prod())
N_cell=N_orbitals//N_copies
A_lat=np.loadtxt(address_struct, skiprows=2, max_rows=3)/n_dup[:,None]
coords=np.loadtxt(address_struct, skiprows=7, max_rows=N_cell, usecols=(1,2,3))

structure=aGrOnsites.Structure(N_cell, np.ones(N_cell, dtype=int), coords, A_lat)
Rings_List=[[frozenset(ring) for ring in rings] for rings in aGrOnsites.calculateRings(structure, r_cut_adj, [1,1,1])[1]]

crystallites=Crystallites(Rings_List)
crystallite_hexagons={hexagon for crystallite in crystallites for hexagon in crystallite}
sizes, numbers=np.unique([len(crystallite) for crystallite in crystallites], return_counts=True)
np.savetxt(folder+'crystallites_info', np.c_[sizes, numbers], fmt='%i', header='Crystallite size (hexagons) | Number of crystallites in the original cell')

labels=np.array([GroupLabel(rings, crystallite_hexagons) for rings in Rings_List])

rng=np.random.default_rng(seed=seed)
State=np.exp(2j*np.pi*rng.random(N_orbitals))/np.sqrt(N_orbitals)

with open(folder+'env_info', 'w') as info:
	for label in np.unique(labels):
		mask=np.tile(labels==label, N_copies)
		WriteState(folder+'state_env_'+label, np.where(mask, State, 0))
		info.write(f'state_env_{label} {mask.sum()}\n')
