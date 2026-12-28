import numpy as np
import matplotlib.pyplot as plt

import sys

data_files=sys.argv[1:]

data_list=[np.loadtxt(data_file) for data_file in data_files]

plt.figure(dpi=150)
for i,data in enumerate(data_list):
    plt.plot(data[:,0],data[:,1], label=data_files[i])
plt.legend()
plt.show()
