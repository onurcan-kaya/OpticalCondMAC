#Provides a function that takes a polycristalline graphene structure as an input, and returns the topological TB onsites due to ring disorder (Nano Lett. 2019, 19, 10, 7418–7426)

import numpy as np

from scipy.spatial import cKDTree
from scipy.sparse import coo_array




#Structure handling
class Structure():
    def __init__(self, N_atoms,types,coords,A_lat):
        self.N_atoms=N_atoms
        self.types=types
        self.coords=coords
        self.A_lat=A_lat

    def unpack(self):
        return self.N_atoms,self.types,self.coords,self.A_lat

    

#Extraction of adjacency matrix and angles

def constructAdjAndAngles(structure, r_cut_adj,n_per):  
    '''
    Construct the adjacency matrix (with r_cut_adj) and the matrix of angles (Angles[i,j] should be the in-plane angle of the vector ij with the horizontal).
    structure is the Structure, containing the number of atoms and the arrays of types, atomic positions and cell lattice vectors
    r_cut_adj is the cutoff radius for the neighbor / adjacency search
    n_per lists, for each lattice vector, the number of periodic translations which will be used in the nearest neighbor search. Setting a value to 0 results in no PBC in that direction.
    The construction will use sparse matrices and return results in lil format. In particular, only the angles for ij adjacent will be calculated.
    Note: it may be wasteful to do a nearest neighbor search here and for the construction of the Hamiltonian later. This could be optimized / cleaned.
    For very small samples or very large r_cut, it may be necessessary to use larger n_periods than 1.
    '''
    
    #structure unpacking
    N_atoms,types,coords,A_lat=structure.unpack()
    A1,A2,A3=A_lat
    
    N=N_atoms
    r_cut=r_cut_adj
    
    #PBC lookup unpacking
    n_period_1, n_period_2, n_period_3 = n_per

    #generating the lists for sparse matrices Adj and Angles (will be constructed in COO format)
    indsAdj_i=[]  #indices of the i,j pairs (adjacent atoms and diagonal)
    indsAdj_j=[]  #here Adj and Angles will share their indices (for consistency in later use, their indices structure must be consistent)
    
    dataAdj=[]    #data for the various matrices
    dataAngles=[]    


    #nearest neighbor search and angle calculation
    positions = coords
    for i in range(-n_period_1,1+n_period_1):  #we will now seek the nearest neighbors
        for j in range(-n_period_2,1+n_period_2):
            for k in range(-n_period_3,1+n_period_3):  #if system is only periodic in xy, we should not seek neighbors in repeated copies along A3
                translat=i*A1+j*A2+k*A3
                positions2=positions+translat
                d_min = r_cut * 0.01  #minimum distance, to avoid sites seeing themselves as their own n.n.
                d_max = r_cut
                kdtree1 = cKDTree(positions)
                kdtree2 = cKDTree(positions2)  #the cell, but shifted by i*A1+j*A2+k*A3 (to handle periodic boundary conditions)
                coo = kdtree1.sparse_distance_matrix(kdtree2, d_max, output_type='coo_matrix')   #nearest neighbor search between the positions in cell (0,0,0) and cell (i,j,k)
                idx = coo.data > d_min      #elimination of atoms seeing themselves as their own n.n.
                row, col = coo.row[idx], coo.col[idx]
                rowcol=np.stack((row,col),axis=1)
                for rc in rowcol:
                    #calculation of the angle
                    vect_edge=positions2[rc[1]]-positions[rc[0]]
                    vect_edge=vect_edge[0:2]
                    vect_edge=vect_edge/np.linalg.norm(vect_edge)  #making the edge direction unitary
                    angle=np.arctan2(vect_edge[1],vect_edge[0])   #compute the angle with the horizontal direction (e_x)
                    #update the matrices lists
                    indsAdj_i.append(rc[0])
                    indsAdj_j.append(rc[1])

                    dataAdj.append(1)
                    dataAngles.append(angle)

    #Constructing the coo matrices
    Adj=coo_array((dataAdj,(indsAdj_i,indsAdj_j)),shape=(N,N), dtype="int")
    Angles=coo_array((dataAngles,(indsAdj_i,indsAdj_j)),shape=(N,N))

    return Adj.tolil(),Angles.tolil()   #we convert to lil since this is an efficient format for our later calculations (we will need lists of neighbors)

    #return Adj, Angles
    

#Obtaining the rings

def SortedEdgesList(N_atoms, Adj, Angles):
    '''
    Construct a list which contains, for each site, the list (actually an np array) of its edges in rotating order.
    For a given site i, edges are labeled by the site index to which they connect.
    '''
    
    EdgeList_sorted=[]

    for site_nb in range(0,N_atoms):  #we get a list of, for each site, its edges sorted in rotating order (labeled by the site to which they are connected)
        edges=np.array(Adj.rows[site_nb])
        edges_sorted=edges[np.argsort(Angles.data[site_nb])]
        EdgeList_sorted.append(edges_sorted)

    return EdgeList_sorted

def RingsList(N_atoms, EdgeList_sorted):  
    '''For each site get a list which contains all the rings it is a part of, represented as lists of sites (in order) excluding the initial site.'''
    Rings_List=[]   #this will be a list of lists of lists. Its elements are the list of rings for each site (and the rings are represented as lists of sites).
    for site_start in range(0,N_atoms):
        L_site=[]   #this will be the list of rings for the current site
        for edge in EdgeList_sorted[site_start]:
            L_c=[]  #this will be a single ring (at this level we loop over rings)
            site_prev=site_start
            site_c=edge
            while site_c!=site_start:
                L_c.append(site_c)
                edge_num_for_c=np.argwhere(EdgeList_sorted[site_c]==site_prev)[0][0]  #the number of the edge we just traversed from the pov of site_c
                if edge_num_for_c==EdgeList_sorted[site_c].size-1:  #we want to go to the next edge of site_c (in rotational order): if we are at the end its list of edges, loop back to the start
                    next_edge_num=0
                else:                                               #otherwise just advance by one in the list
                    next_edge_num=edge_num_for_c+1
                site_prev=site_c
                site_c=EdgeList_sorted[site_c][next_edge_num]
            L_site.append(L_c)
        Rings_List.append(L_site)

    return Rings_List

def RingsSizes(N_atoms, Rings_List):  
    '''For each site, get a list of the sizes (number of sides) of the rings its is part of.'''
    Rings_Sizes=[]
    for site in range(0,N_atoms):
        site_rings_sizes=[]
        rings=Rings_List[site]
        for ring in rings:
            sides=len(ring)+1
            site_rings_sizes.append(sides)
        Rings_Sizes.append(site_rings_sizes)

    return Rings_Sizes


#Onsites calculation

def OnsitesInfSup(N_atoms, ring_sizes):
    '''Compute onsites with ring effects, treating rings with <5 or >7 rings the same as 5 or 7 rings.'''
    Onsites=np.zeros(N_atoms)
    for k in range(0,N_atoms):
        for size in ring_sizes[k]:
            if size>6:
                Onsites[k]+=-0.497
            if size<6:
                Onsites[k]+=0.4988
    return Onsites

def OnsitesMultiply(N_atoms, ring_sizes):  
    '''Compute onsites with ring effects (rounded), adding an extra correction for <5 or >7 rings (add a rounded correction 5/7 again for each missing / extra side).'''
    Onsites=np.zeros(N_atoms)
    for k in range(0,N_atoms):
        for size in ring_sizes[k]:
            Onsites[k]+=-0.5*(size-6)
    return Onsites



#Convenience function
def calculateRingOnsites(structure, r_cut_adj, n_per):
    '''
    A convenience function which does all the structure and ring calculations and returns (only) the corresponding ring onsites.
    structure is the structure for which the calculation is to be done.
    r_cut_adj is the cutoff radius which will be used to do the nearest neighbors search (which will be used to define the bonds).
    n_per lists, for each lattice vector, the number of periodic translations which will be used in the nearest neighbor search. Setting a value to 0 results in no PBC in that direction.
    '''
    
    N_atoms=structure.N_atoms

    #Compute the adjacency matrix and angles
    Adj, Angles=constructAdjAndAngles(structure, r_cut_adj, n_per)

    #Compute the rings and their sizes
    EdgeList_sorted=SortedEdgesList(N_atoms, Adj, Angles)
    Rings_List=RingsList(N_atoms, EdgeList_sorted)
    Rings_Sizes=RingsSizes(N_atoms, Rings_List)

    #Compute the resulting onsite corrections
    OnsitesRings=OnsitesInfSup(N_atoms, Rings_Sizes)   #treat rings with <5 or >7 rings the same as 5 or 7 rings for onsites calculation
    #OnsitesRings=OnsitesMultiply(N_atoms, Rings_Sizes)   #add an extra correction for <5 or >7 rings (add the correction again for each missing / extra side)
    
    return OnsitesRings
    
    
#Convenience function
def calculateRings(structure, r_cut_adj, n_per):
    '''
    A convenience function which does all the structure and ring calculations and returns the corresponding ring onsites and a version of the Rings list where the rings include the atoms themselves and the 1nn Adjacency matrix.
    structure is the structure for which the calculation is to be done.
    r_cut_adj is the cutoff radius which will be used to do the nearest neighbors search (which will be used to define the bonds).
    n_per lists, for each lattice vector, the number of periodic translations which will be used in the nearest neighbor search. Setting a value to 0 results in no PBC in that direction.
    '''
    
    N_atoms=structure.N_atoms

    #Compute the adjacency matrix and angles
    Adj, Angles=constructAdjAndAngles(structure, r_cut_adj, n_per)

    #Compute the rings and their sizes
    EdgeList_sorted=SortedEdgesList(N_atoms, Adj, Angles)
    Rings_List=RingsList(N_atoms, EdgeList_sorted)
    Rings_Sizes=RingsSizes(N_atoms, Rings_List)

    #Compute the resulting onsite corrections
    OnsitesRings=OnsitesInfSup(N_atoms, Rings_Sizes)   #treat rings with <5 or >7 rings the same as 5 or 7 rings for onsites calculation
    #OnsitesRings=OnsitesMultiply(N_atoms, Rings_Sizes)   #add an extra correction for <5 or >7 rings (add the correction again for each missing / extra side)
    
    #Edit the ring list so that it atoms include themselves in their own rings
    Rings_List_self=[[[i]+ring for ring in Rings_List[i]] for i in range(0, len(Rings_List))]
    
    
    return OnsitesRings, Rings_List_self, Adj
    
    
    
#Helper functiosn for hopping calculations
def SharedRings(Rings_List, atom1, atom2):
    '''
    Using a 5ring list Ring_List where the atoms include themselves (e.g. from calculateRings), returns, for two atom indices at1 and at2, the list of rings they both belong to.
    '''
    
    shared_rings=[]
    
    rings1=Rings_List[atom1]
    rings2=Rings_List[atom2]

    for r1 in rings1:
        for r2 in rings2:
            if set(r1)==set(r2):
                shared_rings.append(r1)
                
    return shared_rings
