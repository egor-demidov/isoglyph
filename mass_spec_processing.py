import IsoSpecPy
import matplotlib.pyplot as plt
import numpy as np

#### Set up the multiplot for theoretical and experimental spectra ####

fig, (ax_top, ax_bot) = plt.subplots(2, 1, sharex=True, sharey=False, figsize=(6, 8))

#### This section generates and plots a theoretical spectrum ####

sp = IsoSpecPy.IsoTotalProb(formula='HgI3', prob_to_cover=1.0)

masses = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.masses), dtype=np.float64)
probs = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.probs), dtype=np.float64)

theoretical_bounds = np.array([np.min(masses), np.max(masses)])

probs /= np.max(probs)

order = np.argsort(masses)
masses = masses[order]
probs = probs[order]

for i in range(len(masses)):
    print(masses[i], probs[i] * 100.0)

ax_top.vlines(masses, [0], probs, colors="red")

#### This section loads and plots the experimental spectrum ####

experimental_data = np.loadtxt('experimental_spectrum.csv', delimiter=',', skiprows=1)

experimental_idx = np.argwhere((experimental_data[:, 0] >= theoretical_bounds[0]) & (experimental_data[:, 0] <= theoretical_bounds[1]))

experimental_masses = experimental_data[experimental_idx, 0]
experimental_probs = experimental_data[experimental_idx, 1]

experimental_probs *= 3.0 / np.max(experimental_probs)

ax_bot.vlines(experimental_masses, [0], experimental_probs)
ax_bot.set_ylim((0, 1))

plt.tight_layout()
plt.show()
