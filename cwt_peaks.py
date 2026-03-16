import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks_cwt



# Load example data
data = np.loadtxt('test_spectra/Hg+Cl+NO3.tsv', delimiter='\t')

mz = data[:, 0]
signal = data[:, 1]

width = 2.0
max_distance = width * 0.5

peaks = find_peaks_cwt(signal, widths=width, gap_thresh=width*10.0, min_snr=1.0)

mz_cent = mz[peaks]
signal_cent = signal[peaks]

plt.plot(mz, signal)
plt.vlines(mz_cent, [0], signal_cent)
plt.show()

