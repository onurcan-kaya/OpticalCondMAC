#Simple utility to write a symmetric Bounds file

import sys


#MESSAGE IF NO CL ARGUMENTS:
if len(sys.argv) <= 1:
    print('This script will write a symmetric BOUNDS file to the active directory with bounds [-B, B] (an existing BOUND file will be overwritten). It requires the following command line argument:')
    print('Value of B.')
    exit(1)
    
#WRING THE FILE
Bound_str=sys.argv[1]

with open("BOUNDS", "w") as boundsfile:
    boundsfile.write('-'+Bound_str+'\n'+Bound_str)

