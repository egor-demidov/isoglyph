import pyopenms as oms
import matplotlib.pyplot as plt
import numpy as np


if __name__ == '__main__':
    profile_spectra = oms.MSExperiment()
    spec = oms.MSSpectrum()

    # Load example data
    data = np.loadtxt('test_spectra/profile_HgCl2F.tsv', delimiter='\t')

    mz = data[:, 0]
    signal = data[:, 1]

    spec.set_peaks((mz, signal))

    # Filter the spectrum
    sg = oms.SavitzkyGolayFilter()
    sg_par = sg.getParameters()
    sg_par.setValue("frame_length", 501)
    sg_par.setValue("polynomial_order", 7)
    sg.setParameters(sg_par)

    smoothed_spec = oms.MSSpectrum(spec)

    sg.filter(smoothed_spec)

    centroid_spec = oms.MSSpectrum()

    pp = oms.PeakPickerHiRes()

    # Set the parameters
    params = pp.getParameters()
    params.setValue("signal_to_noise", 1.0)
    # params.setValue("ms_levels", [1])  # pick only MS1 (optional)
    params.setValue("spacing_difference", 10000.0)

    for key in params.keys():
        value = params.getValue(key)
        desc = params.getDescription(key)
        print(f"{key}\n  default: {value}\n  description: {desc}\n")

    pp.setParameters(params)

    pp.pick(smoothed_spec, centroid_spec)

    plt.plot(spec.get_peaks()[0], spec.get_peaks()[1])
    # plt.plot(smoothed_spec.get_peaks()[0], smoothed_spec.get_peaks()[1])
    plt.stem(centroid_spec.get_peaks()[0], centroid_spec.get_peaks()[1], linefmt='r-', markerfmt='ro', basefmt='r')
    print(centroid_spec.get_peaks()[0])
    plt.show()

