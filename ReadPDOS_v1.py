import numpy as np
import matplotlib.pyplot as plt

import sys


#MESSAGE IF NO CL ARGUMENTS:
if len(sys.argv) <= 1:
    print('This script will read teh output of a pdos calculation. It requires the following command line arguments:')
    print('LSQUANT calculation folder address.')
    print('Number of moments used for teh calculation (to obtain the file pdos dos names).')
    print('Folder where the results should be saved (the script will not create it).')
    exit(1)

#COMMAND LINE ARGUMENTS
arg_lsqt_folder=sys.argv[1]   #LSQUANT folder address
arg_num_moments=sys.argv[2]   #number of moments used in teh calculation of the pdos (used to find the address of the pdos dos files)
arg_adr_output=sys.argv[3]    #address of the output folder


def DecodeName(name):
    indicator=name.split('_')[-1]
    if indicator[0]=='m':
        res=-0.5*int(indicator[1])
    elif indicator[0]=='p':
        res=0.5*int(indicator[1])
    elif indicator[0]=='0':
        res=0

    return res


#USE

lsqt_folder=arg_lsqt_folder+'/'
num_moments=int(arg_num_moments)
address_save=arg_adr_output

#read the data

state_names=['state_all', 'state_m3', 'state_m2', 'state_m1', 'state_0', 'state_p1', 'state_p2', 'state_p3']
address_data=[lsqt_folder+'meanSpectralOp1aGrKPM_M'+str(num_moments)+'_state'+name+'JACKSON.dat' for name in state_names]

data=[np.loadtxt(adr) for adr in address_data]


#save the raw data

ToSave=np.c_[[data[0][:,0]]+[dat[:,1] for dat in data]].T

np.savetxt(address_save+'/'+'PDOS_data', ToSave, header='Energies (eV) | Total DOS (states/eV) | PDOS for sites with onsites approx. (eV): -1.5 | -1 | -0.5 | 0 | 0.5 | 1 | 1.5 (states/eV)')


#plot the data

plt.figure(dpi=200)
for i, dat in enumerate(data):
    name=state_names[i]
    if name=='state_all':
        plt.plot(dat[:,0], dat[:,1], label='All sites')
    else:
        plt.plot(dat[:,0], dat[:,1], label=rf'$Onsite \approx {DecodeName(name)}$ eV')

plt.xlabel(r'Energy $E$ (eV)')
plt.ylabel(r'PDOS($E$) (states.eV${}^{-1}$)')

plt.legend(ncols=2)
plt.xlim((-10,10))
plt.ylim((0,None))
plt.savefig(address_save+'/'+'PDOS_plot.pdf', bbox_inches='tight')
#plt.show()
plt.close()
