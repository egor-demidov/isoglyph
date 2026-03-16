import pyopenms as oms
import matplotlib.pyplot as plt
import numpy as np


# def centroid_spectrum(mz, signal, sn_ratio, frame_length, poly_order, min_sep):
#
#     spec = oms.MSSpectrum()
#     spec.set_peaks((mz, signal))
#
#     # Filter the spectrum
#     sg = oms.SavitzkyGolayFilter()
#     sg_par = sg.getParameters()
#     sg_par.setValue("frame_length", frame_length)
#     sg_par.setValue("polynomial_order", poly_order)
#     sg.setParameters(sg_par)
#
#     smoothed_spec = oms.MSSpectrum(spec)
#
#     sg.filter(smoothed_spec)
#
#     centroid_spec = oms.MSSpectrum()
#
#     pp = oms.PeakPickerHiRes()
#
#     # Set the parameters
#     params = pp.getParameters()
#     params.setValue("signal_to_noise", sn_ratio)
#     # params.setValue("ms_levels", [1])  # pick only MS1 (optional)
#     # params.setValue("spacing_difference", 10000.0)
#
#     pp.setParameters(params)
#
#     pp.pick(smoothed_spec, centroid_spec)
#
#     mz, inten = centroid_spec.get_peaks()
#
#     keep = []
#     for i in range(len(mz)):
#         if not keep or mz[i] - mz[keep[-1]] >= min_sep:
#             keep.append(i)
#         elif inten[i] > inten[keep[-1]]:
#             keep[-1] = i
#
#     return mz[keep], inten[keep]
#
#     # centroid_spec.set_peaks((mz[keep], inten[keep]))
#
#     # return centroid_spec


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

