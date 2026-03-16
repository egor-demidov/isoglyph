import pyopenms as oms
import matplotlib.pyplot as plt
import numpy as np


# Load example data
data = np.loadtxt('test_spectra/Hg+Cl+NO3.tsv', delimiter='\t')

mz = data[:, 0]
signal = data[:, 1]


spec = oms.MSSpectrum()
spec.set_peaks((mz, signal))
centroided_spec = oms.MSSpectrum()


gf = oms.GaussFilter()
gf_par = gf.getParameters()
for k in gf_par.keys():
    print(k, gf_par.getValue(k), gf_par.getDescription(k))
gf_par.setValue("gaussian_width", 0.2)
gf.setParameters(gf_par)

smoothed_spec = oms.MSSpectrum(spec)

gf.filter(smoothed_spec)


pp = oms.PeakPickerIterative()

# Set the parameters
params = pp.getParameters()
params.setValue("signal_to_noise_", 0.1)

params.setValue("peak_width", 0.5)
params.setValue("spacing_difference", 4.0)
# params.setValue("sn_bin_count_", 30)
# params.setValue("sn_win_len_", 20.0)
params.setValue("check_width_internally", "true")
# params.setValue("ms_levels", [1])  # pick only MS1 (optional)
# params.setValue("spacing_difference", 10000.0)

pp.setParameters(params)

pp.pick(smoothed_spec, centroided_spec)

print(spec.get_peaks())

scaling_factor = np.max(centroided_spec.get_peaks()[1]) / np.max(signal)

plt.plot(mz, signal * scaling_factor)
# plt.plot(smoothed_spec.get_peaks()[0], smoothed_spec.get_peaks()[1] * scaling_factor)
plt.stem(centroided_spec.get_peaks()[0], centroided_spec.get_peaks()[1], linefmt='r-', markerfmt='ro', basefmt='r')
plt.xlim((280, 300))
print(spec.get_peaks()[0])
plt.show()

print((len(mz)) / (mz[-1] - mz[0]))

